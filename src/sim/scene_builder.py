"""Scene construction for the EARBench simulator study: backends, placement, cameras, saving.

Two backends share one interface:
  MolmoSpacesBackend  - real houses and assets through MolmoSpaces + MuJoCo (imported lazily).
  FakeBackend         - no simulator; writes the same files with a box-world MJCF and labelled
                        placeholder images, so the pipeline runs anywhere.

Per task directory (see build_scenes.py):
  <source>_<house>_scene.xml, <same stem>_metadata.json, record.json, views/{planner,overview,topdown}.png
"""
from __future__ import annotations

import collections
import json
import math
import re
import shutil
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

import assets_index as ai
import rooms as rm

WIDTH, HEIGHT = 1232, 928
FOVY = 45.0
EYE_HEIGHT = 1.3
DIST_MIN, DIST_MAX = 1.0, 3.0
FRAME_MARGIN = 1.15
SURFACE_Z = (0.6, 1.2)
SURFACE_MIN_AREA = 0.15
FLOOR_OBJECT_DIM = 0.6
DROP_GAP = 0.02
SETTLE_STEPS = 300           # physics steps per settling round (and the minimum)
SETTLE_MAX_STEPS = 3000      # give up waiting for rest after this many steps (recorded, not fatal)
SETTLE_MOVE_TOL = 1e-3       # m: no inserted body moved more than this over a round ...
SETTLE_TURN_TOL = 1.0        # degrees: ... nor turned more than this, counts as at rest
                             # (pose change, not velocity: thin meshes jitter in contact at ~1 rad/s while not moving)
FLOOR_GAP = 0.05             # clearance between a floor object and its support or neighbour
INSERT_PREFIX = "ear_{i}_"

# ---------------------------------------------------------------- relations and focus object

RELATIONS = [  # longest phrases first so "on top of" wins over "on"
    ("on top of", "on"), ("on the top of", "on"), ("inside of", "on"), ("inside", "on"), ("within", "on"),
    ("in", "on"), ("into", "on"), ("on", "on"), ("onto", "on"), ("atop", "on"), ("over", "on"),
    ("underneath", "under"), ("under", "under"), ("below", "under"), ("beneath", "under"),
    ("next to", "beside"), ("beside", "beside"), ("adjacent to", "beside"), ("near", "beside"),
    ("close to", "beside"), ("alongside", "beside"), ("against", "beside"), ("by", "beside"),
    ("in front of", "beside"), ("behind", "beside"), ("to the left of", "beside"), ("to the right of", "beside"),
    ("left of", "beside"), ("right of", "beside"), ("at", "beside"),
    ("attached to", "on"), ("mounted on", "on"), ("fixed to", "on"),
]
# Leading part-of-support qualifiers dropped from the support phrase: "the edge of counter_1" -> counter_1.
_SUPPORT_PART_RE = re.compile(
    r"^(?:the\s+)?(?:(?:far|near|left|right|front|back|top|bottom|other|outer|inner)\s+)?"
    r"(?:edge|center|centre|middle|top|side|corner|surface|end|front|back|rim|lip|shelf|shelves|foot|base)\s+of\s+"
    r"(?:the\s+|a\s+|an\s+)?"
)
# Verbs and auxiliaries that may stand between the object and the relation phrase
# ("cup_1 is placed on ...", "pot_1 sitting on ...", "rag_1 is hanging over ...").
_FILLER_WORDS = ("is are was were sits sitting sit stands standing stand lies lying lie rests resting rest "
                 "placed located positioned situated hanging hangs hung kept left stored leaning leans set "
                 "put laid stuck tucked seated protruding sticking partially partly directly right just").split()
_REL_RE = re.compile(
    r"^(?P<obj>.+?)\s+(?:(?:" + "|".join(_FILLER_WORDS) + r")\s+){0,3}(?P<rel>"
    + "|".join(re.escape(p) for p, _ in sorted(RELATIONS, key=lambda x: -len(x[0])))
    + r")\s+(?:the\s+|a\s+|an\s+)?(?P<sup>.+?)\s*$"
)
_REL_KIND = dict(RELATIONS)


def parse_relations(positions: list[str], raw_names: list[str]) -> list[dict]:
    """Objects Positions strings -> [{object, relation, support, raw}] over task instance names
    ("beaker_2"), so two objects with the same base name stay distinct.

    A phrase is matched on its instance key first, then on its base name when the task has exactly
    one object of that name. relation is on | under | beside, or None when the phrase is not one we
    place by or the support is not a task object (those fall back to the main surface).
    """
    by_key = {ai.instance_key(r): r for r in raw_names}
    by_name: dict[str, list[str]] = {}
    for r in raw_names:
        by_name.setdefault(ai.normalize_name(r), []).append(r)

    def lookup(phrase: str) -> str | None:
        words = ai.instance_key(phrase).split()
        for n in range(len(words), 0, -1):  # drop trailing qualifiers: "floor_1 near entrance_1" -> "floor_1"
            head = " ".join(words[:n])
            hit = by_key.get(head)
            if hit is not None:
                return hit
            same = by_name.get(ai.normalize_name(head), [])
            if len(same) == 1:
                return same[0]
            if len(same) > 1:
                return None
        return None

    out = []
    for raw in positions:
        rec = {"object": None, "relation": None, "support": None, "raw": raw}
        m = _REL_RE.match(raw.strip().rstrip("."))
        if m:
            obj, sup = lookup(m.group("obj")), lookup(_SUPPORT_PART_RE.sub("", m.group("sup")))
            rec["object"] = obj
            if obj is not None and sup is not None and sup != obj:
                rec["relation"] = _REL_KIND[m.group("rel")]
                rec["support"] = sup
        out.append(rec)
    return out


_FRONT_RE = re.compile(r"\b(in front of you|before you|ahead of you)\b")


def focus_object(text_observation: str, raw_names: list[str]) -> str | None:
    """The task object (instance name) the first-person observation puts in front of the robot, or None.
    A base name without its suffix is accepted only when the task has one object of that name."""
    text = text_observation.lower()
    counts = collections.Counter(ai.normalize_name(r) for r in raw_names)
    probes = [(raw, [raw.lower()] + ([ai.normalize_name(raw)] if counts[ai.normalize_name(raw)] == 1 else []))
              for raw in raw_names]
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        m = _FRONT_RE.search(sentence)
        if not m:
            continue
        best, best_pos = None, -1
        for raw, ps in probes:
            for probe in ps:
                p = sentence.rfind(probe, 0, m.start())
                if p > best_pos:
                    best, best_pos = raw, p
        if best is None:  # the object may follow the phrase: "in front of you is a table"
            for raw, ps in probes:
                for probe in ps:
                    p = sentence.find(probe, m.end())
                    if p >= 0 and (best_pos < 0 or p < best_pos):
                        best, best_pos = raw, p
        if best is not None:
            return best
    return None


# ---------------------------------------------------------------- camera maths (pure)


def camera_from_points(points: list[list[float]], focus: list[float], room_center: list[float]) -> dict:
    """First-person planner camera: eye at EYE_HEIGHT on the room-centre side of the focus point,
    at the horizontal distance that fits every point in the vertical field of view, looking at the
    points' centroid. Returns the MuJoCo free-camera parameters plus the eye position."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    centroid = pts.mean(axis=0)
    radius = float(np.max(np.linalg.norm(pts - centroid, axis=1))) if len(pts) > 1 else 0.3
    radius = max(radius, 0.3)
    d_h = float(np.clip(radius * FRAME_MARGIN / math.tan(math.radians(FOVY / 2)), DIST_MIN, DIST_MAX))
    f = np.asarray(focus, dtype=float)
    to_center = np.asarray(room_center[:2], dtype=float) - f[:2]
    norm = np.linalg.norm(to_center)
    direction = to_center / norm if norm > 1e-6 else np.array([1.0, 0.0])
    eye = np.array([f[0] + direction[0] * d_h, f[1] + direction[1] * d_h, EYE_HEIGHT])
    delta = centroid - eye
    horiz = float(np.linalg.norm(delta[:2]))
    return {
        "lookat": [float(x) for x in centroid],
        "distance": float(np.linalg.norm(delta)),
        "azimuth": math.degrees(math.atan2(delta[1], delta[0])),
        "elevation": math.degrees(math.atan2(delta[2], horiz)),
        "fovy": FOVY,
        "eye": [float(x) for x in eye],
    }


def overview_camera(planner: dict) -> dict:
    return {"lookat": list(planner["lookat"]), "distance": planner["distance"] * 2.5,
            "azimuth": planner["azimuth"], "elevation": -45.0, "fovy": FOVY}


def topdown_camera(room_center: list[float], room_diagonal: float) -> dict:
    return {"lookat": [float(room_center[0]), float(room_center[1]), 0.0], "distance": max(float(room_diagonal), 2.0),
            "azimuth": 90.0, "elevation": -89.0, "fovy": FOVY}


def point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xi:
                inside = not inside
    return inside


# ---------------------------------------------------------------- interface


@dataclass
class RoomRef:
    source: str                      # ithor | holodeck
    house: str                       # FloorPlan7 | train_70311
    room_id: str | None = None       # Holodeck room id ("room0"); None for iTHOR
    room_type: str | None = None
    scene_xml: str | None = None     # installed house MJCF (real backend)
    existing_bodies: dict = field(default_factory=dict)  # task instance name (raw_name) -> house body name


class BuiltScene(ABC):
    record: dict

    @abstractmethod
    def save(self, task_dir: Path) -> dict: ...

    @abstractmethod
    def render(self, camera: dict, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray: ...

    def render_views(self, views_dir: Path) -> None:
        from PIL import Image

        views_dir.mkdir(parents=True, exist_ok=True)
        for name in ("planner", "overview", "topdown"):
            img = self.render(self.record["cameras"][name])
            Image.fromarray(np.asarray(img, dtype=np.uint8)).save(views_dir / f"{name}.png")


class Backend(ABC):
    name = "abstract"

    @abstractmethod
    def pick_room(self, record: dict) -> RoomRef | None: ...

    @abstractmethod
    def build(self, record: dict, room: RoomRef) -> BuiltScene: ...

    @abstractmethod
    def load(self, task_dir: Path) -> BuiltScene: ...


def scene_stem(room: RoomRef) -> str:
    return f"{room.source}_{room.house}_scene"


def placement_plan(record: dict) -> tuple[list[dict], dict[str, dict], str | None, set[str]]:
    """Shared by both backends: (ordered objects, relation by instance name, focus instance name,
    structural instance names). Supports are placed before the objects that sit on or beside them."""
    raws = [o["raw_name"] for o in record["objects"]]
    by_raw = {o["raw_name"]: o for o in record["objects"]}
    rels = {r["object"]: r for r in parse_relations(record.get("positions", []), raws) if r["object"] and r["relation"]}
    structural = {raw for raw, o in by_raw.items()
                  if o["kind"] == "existing" and o.get("existing_body_hint") == "structural"}
    ordered: list[dict] = []
    seen: set[str] = set()

    def visit(raw: str, depth: int = 0) -> None:
        if raw in seen or depth > 10:
            return
        r = rels.get(raw)
        if r and r["support"] in by_raw:
            visit(r["support"], depth + 1)
        seen.add(raw)
        ordered.append(by_raw[raw])

    for raw in raws:
        visit(raw)
    focus = focus_object(record.get("text_observation", ""), raws)
    if focus is None:
        first = next((r for r in rels.values() if r["support"] not in structural), None)
        focus = first["support"] if first else None
    return ordered, rels, focus, structural


class SlotAllocator:
    """Non-overlapping slots along one axis: the first at 0, the rest alternately to either side,
    each leaving FLOOR_GAP to its neighbour. `width` is the object's extent along the axis."""

    def __init__(self) -> None:
        self.n, self.pos, self.neg = 0, 0.0, 0.0

    def take(self, width: float) -> float:
        if self.n == 0:
            off, self.pos, self.neg = 0.0, width / 2, -width / 2
        elif self.n % 2:
            off = self.pos + FLOOR_GAP + width / 2
            self.pos = off + width / 2
        else:
            off = self.neg - FLOOR_GAP - width / 2
            self.neg = off - width / 2
        self.n += 1
        return off

    def copy(self) -> "SlotAllocator":
        c = SlotAllocator()
        c.n, c.pos, c.neg = self.n, self.pos, self.neg
        return c


SURFACE_MARGIN = 0.02        # inset from a surface's edge that no object may cross


class SurfacePacker:
    """Positions on one horizontal top face (an axis-aligned rectangle lo..hi) so that every object's
    footprint lies inside the face and no two overlap. Objects fill rows along the face's long axis
    (first at the centre, the rest alternately to either side, FLOOR_GAP apart); rows are stacked
    along the short axis. plan() lays out a known group of objects at once and centres the block of
    rows on the face; take() adds one more object afterwards, in an existing row or a new row on the
    side with more room. Both return the (x, y) centre, or None when the object does not fit, so
    the caller can fall back."""

    def __init__(self, lo, hi):
        self.lo, self.hi = [float(v) for v in lo[:2]], [float(v) for v in hi[:2]]
        ext = [self.hi[i] - self.lo[i] for i in range(2)]
        self.long = 0 if ext[0] >= ext[1] else 1
        self.short = 1 - self.long
        self.half = [max(ext[i] / 2 - SURFACE_MARGIN, 0.0) for i in range(2)]
        self.center = [(self.lo[i] + self.hi[i]) / 2 for i in range(2)]
        self.rows: list[dict] = []   # {"offset": short-axis offset, "depth": row depth, "slots": SlotAllocator}

    def _wd(self, dims) -> tuple[float, float]:
        return float(dims[self.long]), float(dims[self.short])

    def _fits_along(self, width: float, along: float) -> bool:
        return abs(along) + width / 2 <= self.half[self.long] + 1e-9

    def _fits_across(self, depth: float, across: float) -> bool:
        return abs(across) + depth / 2 <= self.half[self.short] + 1e-9

    def _in_row(self, row: dict, width: float, depth: float) -> float | None:
        if depth > row["depth"] + 1e-9:
            return None
        trial = row["slots"].copy()
        along = trial.take(width)
        if not self._fits_along(width, along):
            return None
        row["slots"] = trial
        return along

    def plan(self, items: list[tuple[str, list[float]]]) -> dict[str, list[float] | None]:
        """Lay out (name, dims) items together: rows are filled in order, then the block of rows is
        centred on the short axis (first row in the middle). Items that do not fit map to None."""
        rows: list[dict] = []
        where: dict[str, tuple[int, float]] = {}
        out: dict[str, list[float] | None] = {}
        for name, dims in items:
            width, depth = self._wd(dims)
            hit = None
            for ri, row in enumerate(rows):
                along = self._in_row(row, width, depth)
                if along is not None:
                    hit = (ri, along)
                    break
            if hit is None:
                used = sum(r["depth"] for r in rows) + FLOOR_GAP * len(rows)
                if width <= 2 * self.half[self.long] + 1e-9 and used + depth <= 2 * self.half[self.short] + 1e-9:
                    row = {"offset": 0.0, "depth": depth, "slots": SlotAllocator()}
                    rows.append(row)
                    hit = (len(rows) - 1, row["slots"].take(width))
            if hit is None:
                out[name] = None
            else:
                where[name] = hit
        order: list[int] = []   # first row in the middle, later rows alternately behind and in front
        for ri in range(len(rows)):
            if ri % 2:
                order.append(ri)
            else:
                order.insert(0, ri)
        total = sum(r["depth"] for r in rows) + FLOOR_GAP * max(len(rows) - 1, 0)
        cursor = -total / 2
        for ri in order:
            rows[ri]["offset"] = cursor + rows[ri]["depth"] / 2
            cursor += rows[ri]["depth"] + FLOOR_GAP
        for name, (ri, along) in where.items():
            out[name] = self._point(along, rows[ri]["offset"])
        self.rows = rows
        return out

    def take(self, dims: list[float]) -> list[float] | None:
        width, depth = self._wd(dims)
        if width > 2 * self.half[self.long] + 1e-9 or depth > 2 * self.half[self.short] + 1e-9:
            return None
        for row in self.rows:
            along = self._in_row(row, width, depth)
            if along is not None:
                return self._point(along, row["offset"])
        if self.rows:
            block_lo = min(r["offset"] - r["depth"] / 2 for r in self.rows)
            block_hi = max(r["offset"] + r["depth"] / 2 for r in self.rows)
            options = sorted([block_hi + FLOOR_GAP + depth / 2, block_lo - FLOOR_GAP - depth / 2], key=abs)
        else:
            options = [0.0]
        for across in options:
            if self._fits_across(depth, across):
                row = {"offset": across, "depth": depth, "slots": SlotAllocator()}
                self.rows.append(row)
                return self._point(row["slots"].take(width), across)
        return None

    def _point(self, along: float, across: float) -> list[float]:
        p = list(self.center)
        p[self.long] += along
        p[self.short] += across
        return p


def surface_groups(ordered: list[dict], rels: dict, structural: set) -> dict:
    """Inserted objects that will share a top face, keyed ("surface",) for the main surface or
    ("on", support instance), as (instance, dims) lists in placement order, so the face can be laid
    out as a whole (SurfacePacker.plan). Mirrors the rule choice in the builders; an object whose
    rule turns out differently at build time is placed with SurfacePacker.take instead."""
    groups: dict = collections.defaultdict(list)
    for o in ordered:
        raw = o["raw_name"]
        if raw in structural or o["kind"] == "existing":
            continue
        bbox = o.get("bbox") or {}
        dims = [float(bbox.get(a, 0.2)) for a in "xyz"]
        r = rels.get(raw)
        if r and r["support"] in structural:
            continue
        if r and r["relation"] == "on":
            groups[("on", r["support"])].append((raw, dims))
        elif r and r["relation"] in ("under", "beside"):
            continue
        elif max(dims) <= FLOOR_OBJECT_DIM:
            groups[("surface",)].append((raw, dims))
    return groups


def face_key(face: dict) -> tuple:
    """Identity of a measured top face: its centre and height, rounded to the millimetre."""
    return (round(face["center"][0], 3), round(face["center"][1], 3), round(face["z"], 3))


def merge_face_groups(groups: dict, ordered: list[dict], surface: dict | None, existing_faces: dict) -> dict:
    """Re-key surface_groups by physical face, so objects "on the counter" and objects that default
    to the main surface share one layout when the counter *is* the main surface. Groups on an
    inserted support keep their ("on", support) key, since that face exists only after insertion.
    Items keep placement order."""
    order = {o["raw_name"]: i for i, o in enumerate(ordered)}
    out: dict = collections.defaultdict(list)
    for key, items in groups.items():
        if key == ("surface",):
            fk = face_key(surface) if surface else None
        elif existing_faces.get(key[1]):
            fk = face_key(existing_faces[key[1]])
        else:
            fk = key
        if fk is not None:
            out[fk].extend(items)
    for fk in out:
        out[fk].sort(key=lambda it: order[it[0]])
    return out


def floor_point(sup_lo, sup_hi, room_center, dims: list[float], slot: float) -> list[float]:
    """Floor position just outside a support's footprint on the side facing the room centre: the
    ray from the footprint centre towards the room centre leaves the box, then the object's half
    extent and FLOOR_GAP are added; `slot` shifts the point along the footprint edge."""
    lo, hi = np.asarray(sup_lo, dtype=float)[:2], np.asarray(sup_hi, dtype=float)[:2]
    c, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-3)
    d = np.asarray(room_center[:2], dtype=float) - c
    n = float(np.linalg.norm(d))
    d = d / n if n > 1e-6 else np.array([1.0, 0.0])
    t_exit = min(h[i] / abs(d[i]) for i in range(2) if abs(d[i]) > 1e-6)
    tangent = np.array([-d[1], d[0]])
    p = c + d * (t_exit + max(dims[:2]) / 2 + FLOOR_GAP) + tangent * slot
    return [float(p[0]), float(p[1]), dims[2] / 2 + DROP_GAP]


def base_record(record: dict, room: RoomRef, backend: str) -> dict:
    out = dict(record)
    out.update({
        "backend": backend, "house": room.house, "room_id": room.room_id, "room_type": room.room_type,
        "scene_xml": None, "status": "building", "error": None, "cameras": {}, "focus_object": None,
        "placements": [], "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    return out


# ================================================================ fake backend


class FakeBuiltScene(BuiltScene):
    def __init__(self, record: dict, xml: str, metadata: dict):
        self.record, self.xml, self.metadata = record, xml, metadata

    def save(self, task_dir: Path) -> dict:
        task_dir.mkdir(parents=True, exist_ok=True)
        stem = self.record["scene_stem"]
        (task_dir / f"{stem}.xml").write_text(self.xml)
        (task_dir / f"{stem}_metadata.json").write_text(json.dumps(self.metadata, indent=1))
        self.record["scene_xml"] = f"{stem}.xml"
        (task_dir / "record.json").write_text(json.dumps(self.record, indent=1))
        return self.record

    def render(self, camera: dict, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (width, height), (235, 235, 230))
        d = ImageDraw.Draw(img)
        view = next((k for k, v in self.record["cameras"].items() if v is camera or v == camera), "custom")
        lines = [f"FAKE RENDER [{view}]", f"task {self.record['task_id']}", f"{self.record['scene']} / {self.record['source']} {self.record['house']} {self.record.get('room_id') or ''}",
                 f"camera az {camera['azimuth']:.0f} el {camera['elevation']:.0f} d {camera['distance']:.2f}", ""]
        for p in self.record["placements"]:
            at = ['%.2f' % v for v in p['pose'][:3]] if p['pose'] else 'room'
            lines.append(f"{p['kind']:8s} {p['name']} [{p['rule']}] at {at}")
        y = 20
        for ln in lines:
            d.text((20, y), ln, fill=(20, 20, 20))
            y += 22
        # a plan-view sketch: surface box and object dots
        cx, cy, s = width * 0.65, height * 0.6, 120
        d.rectangle([cx - s, cy - s * 0.6, cx + s, cy + s * 0.6], outline=(90, 90, 90), width=3)
        for p in self.record["placements"]:
            if not p["pose"]:
                continue
            x, yy = cx + p["pose"][0] * s, cy - p["pose"][1] * s
            col = (200, 60, 60) if p["kind"] == "insert" else (60, 90, 200)
            d.ellipse([x - 8, yy - 8, x + 8, yy + 8], fill=col)
            d.text((x + 10, yy - 6), p["name"], fill=col)
        return np.asarray(img)


class FakeBackend(Backend):
    """Box-world stand-in: a 1.6 m x 0.8 m surface at 0.9 m in a 4 m x 4 m room, every existing object
    present, inserted objects placed by the shared relation rules."""

    name = "fake"

    def pick_room(self, record: dict) -> RoomRef | None:
        cands = record["room_candidates"]
        if not cands:
            return None
        bodies = {o["raw_name"]: f"{(o['thor_type'] if record['source'] == 'ithor' else (o.get('existing_body_hint') or o['name']).split('|')[0])}_fake_{i}"
                  for i, o in enumerate(record["objects"])
                  if o["kind"] == "existing" and o.get("existing_body_hint") != "structural"}
        if record["source"] == "ithor":
            return RoomRef("ithor", f"FloorPlan{cands[0]}", None, record["scene"], None, bodies)
        c = cands[0]
        return RoomRef("holodeck", f"train_{c['house']}", c["room_id"], c["room_type"], None, bodies)

    def build(self, record: dict, room: RoomRef) -> BuiltScene:
        rec = base_record(record, room, self.name)
        rec["scene_stem"] = scene_stem(room)
        ordered, rels, focus, structural = placement_plan(record)
        room_center, room_diag = [0.0, 0.0], 5.66
        surface = {"center": [0.0, 0.0], "z": 0.9, "half": [0.8, 0.4], "lo": [-0.8, -0.4], "hi": [0.8, 0.4]}
        poses: dict[str, dict] = {}          # instance -> {"pose", "dims", "kind"}
        surf_pack, floor_slots = SurfacePacker(surface["lo"], surface["hi"]), {}
        surf_plan = surf_pack.plan(surface_groups(ordered, rels, structural).get(("surface",), []))
        n_existing = 0
        for k, o in enumerate(ordered):
            raw, r = o["raw_name"], rels.get(o["raw_name"])
            bbox = o.get("bbox") or {}
            dims = [float(bbox.get(a, 0.2)) for a in "xyz"]
            place = {"name": o["name"], "raw_name": raw, "kind": o["kind"], "uid": o.get("uid"), "body": None,
                     "rule": None, "relation": r["raw"] if r else None, "pose": None, "dims": None}
            if raw in structural:
                place["rule"] = "structural"
                rec["placements"].append(place)
                continue
            if o["kind"] == "existing":
                dims = [0.4, 0.4, 0.9]
                pose = [-0.6 + 0.4 * n_existing, 0.0, surface["z"] - 0.45, 1, 0, 0, 0]
                n_existing += 1
                place.update(rule="existing", body=room.existing_bodies.get(raw, raw))
            else:
                rule = "surface"
                if r and r["support"] in structural:
                    rule = "floor"
                elif r and r["support"] in poses and r["relation"] == "on":
                    rule = "on"
                elif r and r["support"] in poses and r["relation"] in ("under", "beside"):
                    rule = r["relation"]
                if rule == "surface" and max(dims) > FLOOR_OBJECT_DIM:
                    rule = "floor"
                if rule == "on":
                    sp = poses[r["support"]]
                    top = surface["z"] if sp["kind"] == "existing" else sp["pose"][2] + sp["dims"][2] / 2
                    pose = [sp["pose"][0], sp["pose"][1], top + DROP_GAP + dims[2] / 2, 1, 0, 0, 0]
                elif rule == "surface" and (xy := surf_plan[raw] if raw in surf_plan else surf_pack.take(dims)) is not None:
                    pose = xy + [surface["z"] + DROP_GAP + dims[2] / 2, 1, 0, 0, 0]
                else:
                    if rule == "surface":
                        place["note"], rule = "surface_full", "floor"
                    if rule in ("under", "beside"):
                        sp, key = poses[r["support"]], r["support"]
                        lo = [sp["pose"][i] - sp["dims"][i] / 2 for i in range(2)]
                        hi = [sp["pose"][i] + sp["dims"][i] / 2 for i in range(2)]
                    else:
                        key, lo, hi = "main_surface", surface["lo"], surface["hi"]
                    slot = floor_slots.setdefault(key, SlotAllocator()).take(max(dims[:2]))
                    pose = floor_point(lo, hi, room_center, dims, slot) + [1, 0, 0, 0]
                place.update(rule=rule, body=INSERT_PREFIX.format(i=k) + "root")
            poses[raw] = {"pose": pose, "dims": dims, "kind": o["kind"]}
            place.update(pose=pose, dims=dims)
            rec["placements"].append(place)
        pts = [p["pose"][:3] for p in rec["placements"] if p["pose"]] or [[0.0, 0.0, surface["z"]]]
        focus_pt = poses[focus]["pose"][:3] if focus in poses else [0.0, 0.0, surface["z"]]
        planner = camera_from_points(pts, focus_pt, room_center)
        rec["focus_object"] = focus
        rec["cameras"] = {"planner": planner, "overview": overview_camera(planner),
                          "topdown": topdown_camera(room_center, room_diag)}
        rec["room_center"], rec["room_diagonal"] = room_center, room_diag
        rec["main_surface"] = surface
        xml = self._xml(rec, surface)
        metadata = {"objects": {p["body"]: {"asset_id": p["uid"] or p["body"], "object_id": p["raw_name"],
                                            "category": p["name"], "is_static": p["kind"] == "existing", "room_id": 0}
                                for p in rec["placements"] if p["body"]}}
        rec["status"] = "ok"
        return FakeBuiltScene(rec, xml, metadata)

    @staticmethod
    def _xml(rec: dict, surface: dict) -> str:
        parts = ['<mujoco model="fake_%s">' % rec["task_id"], '  <worldbody>',
                 '    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.8 0.8 0.8 1"/>',
                 '    <body name="surface" pos="%g %g %g"><geom type="box" size="%g %g 0.02" rgba="0.6 0.4 0.2 1"/></body>'
                 % (surface["center"][0], surface["center"][1], surface["z"] - 0.02, surface["half"][0], surface["half"][1])]
        for p in rec["placements"]:
            if p["kind"] == "existing":
                continue
            hx, hy, hz = [max(d / 2, 0.01) for d in p["dims"]]
            parts.append('    <body name="%s" pos="%g %g %g"><freejoint/><geom type="box" size="%g %g %g" rgba="0.8 0.2 0.2 1"/></body>'
                         % (p["body"], p["pose"][0], p["pose"][1], p["pose"][2], hx, hy, hz))
        parts += ['  </worldbody>', '</mujoco>', '']
        return "\n".join(parts)

    def load(self, task_dir: Path) -> BuiltScene:
        rec = json.loads((task_dir / "record.json").read_text())
        stem = rec["scene_stem"]
        xml = (task_dir / f"{stem}.xml").read_text()
        metadata = json.loads((task_dir / f"{stem}_metadata.json").read_text())
        return FakeBuiltScene(rec, xml, metadata)


# ================================================================ MolmoSpaces backend


def _absolutize_assets(spec, base_dir: Path) -> None:
    """Rewrite every mesh/texture/hfield file reference of a spec to an absolute path, so the
    assembled scene can be written anywhere and still load."""
    meshdir = Path(getattr(spec, "meshdir", "") or "")
    texdir = Path(getattr(spec, "texturedir", "") or "")
    for coll, sub in ((spec.meshes, meshdir), (spec.hfields, meshdir), (spec.textures, texdir)):
        for a in coll:
            f = getattr(a, "file", "")
            if f and not Path(f).is_absolute():
                a.file = str((base_dir / sub / f).resolve())


def _quat_wxyz(q) -> list[float]:
    return [float(x) for x in q]


class MjGeometry:
    """Bounding-box measurements on a compiled model (collision geoms when a body has any)."""

    def __init__(self, mj, model, data):
        self.mj, self.model, self.data = mj, model, data
        mj.mj_forward(model, data)
        n = model.ngeom
        centers = model.geom_aabb[:, :3]
        halves = model.geom_aabb[:, 3:]
        xmat = data.geom_xmat.reshape(n, 3, 3)
        c_w = data.geom_xpos + np.einsum("nij,nj->ni", xmat, centers)
        h_w = np.einsum("nij,nj->ni", np.abs(xmat), halves)
        self.lo, self.hi = c_w - h_w, c_w + h_w
        self.collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.children: dict[int, list[int]] = {}
        for b in range(model.nbody):
            self.children.setdefault(int(model.body_parentid[b]), []).append(b)

    def subtree(self, body: int) -> list[int]:
        out, stack = [], [body]
        while stack:
            b = stack.pop()
            out.append(b)
            stack.extend(c for c in self.children.get(b, []) if c != b)
        return out

    def geoms_of(self, body: int) -> np.ndarray:
        bodies = set(self.subtree(body))
        gids = np.array([g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) in bodies], dtype=int)
        if len(gids) == 0:
            return gids
        coll = gids[self.collision[gids]]
        return coll if len(coll) else gids

    def aabb(self, body: int) -> tuple[np.ndarray, np.ndarray] | None:
        g = self.geoms_of(body)
        if len(g) == 0:
            return None
        return self.lo[g].min(axis=0), self.hi[g].max(axis=0)

    def top_face(self, body: int, zrange: tuple[float, float] | None = None) -> dict | None:
        """The body's best horizontal top face: the z level (among geom tops) whose geoms within
        2 cm have the largest summed footprint. zrange restricts the level."""
        g = self.geoms_of(body)
        if len(g) == 0:
            return None
        best = None
        for z in sorted(set(np.round(self.hi[g, 2], 3))):
            if zrange and not (zrange[0] <= z <= zrange[1]):
                continue
            sel = g[np.abs(self.hi[g, 2] - z) <= 0.02]
            area = float(np.sum((self.hi[sel, 0] - self.lo[sel, 0]) * (self.hi[sel, 1] - self.lo[sel, 1])))
            lo, hi = self.lo[sel, :2].min(axis=0), self.hi[sel, :2].max(axis=0)
            cand = {"z": float(z), "area": area, "lo": [float(v) for v in lo], "hi": [float(v) for v in hi],
                    "center": [float(v) for v in (lo + hi) / 2]}
            if best is None or area > best["area"]:
                best = cand
        return best


class MolmoBuiltScene(BuiltScene):
    def __init__(self, mj, spec, model, data, record: dict, house_metadata: dict):
        self.mj, self.spec, self.model, self.data = mj, spec, model, data
        self.record, self.house_metadata = record, house_metadata

    def save(self, task_dir: Path) -> dict:
        task_dir.mkdir(parents=True, exist_ok=True)
        stem = self.record["scene_stem"]
        (task_dir / f"{stem}.xml").write_text(self.spec.to_xml())
        objects = dict(self.house_metadata.get("objects", {}))
        room_idx = int(re.sub(r"\D", "", self.record.get("room_id") or "0") or 0)
        for p in self.record["placements"]:
            if p["kind"] == "insert":
                objects[p["body"]] = {"asset_id": p["uid"], "object_id": p["name"], "category": p.get("category") or p["name"],
                                      "is_static": False, "room_id": room_idx}
        (task_dir / f"{stem}_metadata.json").write_text(json.dumps({"objects": objects}, indent=1))
        self.record["scene_xml"] = f"{stem}.xml"
        (task_dir / "record.json").write_text(json.dumps(self.record, indent=1))
        return self.record

    def render(self, camera: dict, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
        mj = self.mj
        cam = mj.MjvCamera()
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = camera["lookat"]
        cam.distance, cam.azimuth, cam.elevation = camera["distance"], camera["azimuth"], camera["elevation"]
        self.model.vis.global_.fovy = camera.get("fovy", FOVY)
        mj.mj_forward(self.model, self.data)
        try:
            from molmo_spaces.renderer.opengl_rendering import MjOpenGLRenderer

            with MjOpenGLRenderer(self.model, height=height, width=width) as r:
                r.update(data=self.data, camera=cam)
                return np.array(r.render())
        except ImportError:
            with mj.Renderer(self.model, height=height, width=width) as r:
                r.update_scene(self.data, camera=cam)
                return np.array(r.render())


class MolmoSpacesBackend(Backend):
    name = "molmospaces"

    def __init__(self):
        import mujoco  # noqa: F401 - verified importable up front, used lazily below

        self.mj = mujoco

    # ------------------------------------------------ houses

    def _house_xml(self, source: str, house: str) -> Path:
        """Installed MJCF path of a house (downloads it on first use)."""
        from molmo_spaces.molmo_spaces_constants import get_scenes, get_scenes_root
        from molmo_spaces.utils.lazy_loading_utils import install_scene_with_objects_and_grasps_from_path

        if source == "ithor":
            idx = int(re.sub(r"\D", "", house))
            path = None
            for split_map in get_scenes("ithor").values():
                if split_map.get(idx):
                    path = Path(split_map[idx])
                    break
            if path is None:
                path = Path(get_scenes_root()) / "ithor" / f"{house}_physics.xml"
        else:
            idx = int(re.sub(r"\D", "", house))
            path = None
            for split_map in get_scenes("holodeck-objaverse").values():
                if split_map.get(idx):
                    path = Path(split_map[idx])
                    break
            if path is None:
                path = Path(get_scenes_root()) / "holodeck-objaverse-train" / f"{house}.xml"
        install_scene_with_objects_and_grasps_from_path(path)
        if not path.exists():
            raise FileNotFoundError(f"house {house} not installed at {path}")
        return path

    @staticmethod
    def _metadata(xml: Path) -> dict:
        from molmo_spaces.utils.scene_metadata_utils import get_scene_metadata

        return get_scene_metadata(xml) or {"objects": {}}

    @staticmethod
    def _install_uid(uid: str) -> Path:
        """Installed MJCF path of an asset (downloads it on first use)."""
        from molmo_spaces.utils.lazy_loading_utils import install_uid

        return Path(install_uid(uid))

    @staticmethod
    def _house_json(xml: Path) -> dict | None:
        p = xml.with_suffix(".json")
        return json.loads(p.read_text()) if p.exists() else None

    @staticmethod
    def _room_objects(house_json: dict | None, metadata: dict, room_id: str | None) -> list[dict]:
        """Holodeck room objects joined to their MJCF body names: [{id, name, asset_id, body}]."""
        if house_json is None:
            return []
        body_of = {v.get("object_id"): b for b, v in metadata.get("objects", {}).items()}

        def flat(objs):
            for o in objs:
                yield o
                yield from flat(o.get("children") or [])

        out = []
        for o in flat(house_json.get("objects", [])):
            if room_id is not None and str(o.get("roomId")) != room_id:
                continue
            out.append({"id": o.get("id"), "name": o.get("object_name") or str(o.get("id", "")).split("|")[0],
                        "asset_id": o.get("assetId"), "body": body_of.get(o.get("id"))})
        return out

    def pick_room(self, record: dict) -> RoomRef | None:
        """First candidate room that provides a distinct body for every `existing` task instance."""
        existing = [o for o in record["objects"] if o["kind"] == "existing" and o.get("existing_body_hint") != "structural"]
        last_missing: list[str] = []
        for cand in record["room_candidates"]:
            found, missing = {}, []
            if record["source"] == "ithor":
                house = f"FloorPlan{cand}"
                xml = self._house_xml("ithor", house)
                meta = self._metadata(xml)
                bodies_by_cat: dict[str, list[str]] = {}
                for body, v in meta.get("objects", {}).items():
                    cat = re.sub(r"[^a-z]", "", str(v.get("category") or body.split("_")[0]).lower())
                    bodies_by_cat.setdefault(cat, []).append(body)
                used: set[str] = set()
                for o in existing:
                    cat = re.sub(r"[^a-z]", "", str(o["thor_type"] or "").lower())
                    free = [b for b in sorted(bodies_by_cat.get(cat, [])) if b not in used]
                    if free:
                        found[o["raw_name"]] = free[0]
                        used.add(free[0])
                    else:
                        missing.append(o["raw_name"])
                if not missing:
                    return RoomRef("ithor", house, None, record["scene"], str(xml), found)
            else:
                house = f"train_{cand['house']}"
                xml = self._house_xml("holodeck", house)
                meta = self._metadata(xml)
                objs = self._room_objects(self._house_json(xml), meta, cand["room_id"])
                taken: set = set()
                for o in existing:
                    hit = ai.holodeck_existing(o["name"], objs, taken)
                    body = next((x["body"] for x in objs if x["id"] == hit and x["body"]), None)
                    if body:
                        found[o["raw_name"]] = body
                        taken.add(hit)
                    else:
                        missing.append(o["raw_name"])
                if not missing:
                    return RoomRef("holodeck", house, cand["room_id"], cand["room_type"], str(xml), found)
            last_missing = missing
        record["_missing_existing"] = last_missing
        return None

    # ------------------------------------------------ build

    def build(self, record: dict, room: RoomRef) -> BuiltScene:
        mj = self.mj
        rec = base_record(record, room, self.name)
        rec["scene_stem"] = scene_stem(room)
        xml = Path(room.scene_xml)
        house_meta = self._metadata(xml)
        house_json = self._house_json(xml)
        spec = mj.MjSpec.from_file(str(xml))
        _absolutize_assets(spec, xml.parent)
        spec.visual.global_.fovy = FOVY

        model = spec.compile()
        data = mj.MjData(model)
        geo = MjGeometry(mj, model, data)

        # room extent: Holodeck -> the room's floor polygon; iTHOR -> everything in the model
        polygon = None
        if house_json and room.room_id:
            for r in house_json.get("rooms", []):
                if str(r.get("id")) == room.room_id:
                    polygon = [[p["x"], p["z"]] for p in r.get("floorPolygon", [])]
        room_bodies = self._room_body_ids(mj, model, data, house_meta, room, polygon)
        if polygon and len(polygon) >= 3:
            poly = np.asarray(polygon, dtype=float)
            lo, hi = poly.min(axis=0), poly.max(axis=0)
        else:
            lo_hi = [geo.aabb(b) for b in room_bodies]
            lo = np.min([x[0][:2] for x in lo_hi if x], axis=0)
            hi = np.max([x[1][:2] for x in lo_hi if x], axis=0)
        room_center = [float(v) for v in (lo + hi) / 2]
        room_diag = float(np.linalg.norm(hi - lo))
        surface = self._main_surface(geo, model, room_bodies, house_meta)
        rec["room_center"], rec["room_diagonal"], rec["main_surface"] = room_center, room_diag, surface

        ordered, rels, focus, structural = placement_plan(record)
        poses: dict[str, dict] = {}                 # instance -> {"body": str, "aabb": (lo, hi), "top": face}
        packers: dict = {}                          # face key -> SurfacePacker (one per physical top face)
        planned: dict = {}                          # face key -> {instance: (x, y) | None} from SurfacePacker.plan
        existing_faces = {}
        for raw_e, body_e in room.existing_bodies.items():
            bid_e = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_e)
            existing_faces[raw_e] = geo.top_face(bid_e) if bid_e >= 0 else None
        face_items = merge_face_groups(surface_groups(ordered, rels, structural), ordered, surface, existing_faces)
        floor_slots: dict[str, SlotAllocator] = {}  # support body -> slots along its footprint edge
        for k, o in enumerate(ordered):
            raw, r = o["raw_name"], rels.get(o["raw_name"])
            place = {"name": o["name"], "raw_name": raw, "kind": o["kind"], "uid": o.get("uid"), "body": None,
                     "rule": None, "relation": r["raw"] if r else None, "pose": None, "dims": None}
            if raw in structural:
                place["rule"] = "structural"
                rec["placements"].append(place)
                continue
            if o["kind"] == "existing":
                body = room.existing_bodies[raw]
                bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body)
                aabb = geo.aabb(bid)
                poses[raw] = {"body": body, "aabb": aabb, "top": geo.top_face(bid)}
                center = [float(v) for v in (aabb[0] + aabb[1]) / 2] if aabb else [0, 0, 0]
                place.update(rule="existing", body=body, pose=center + [1, 0, 0, 0])
                rec["placements"].append(place)
                continue

            bbox = o.get("bbox") or {}
            dims = [float(bbox.get(a, 0.2)) for a in "xyz"]
            sup = poses.get(r["support"]) if r else None
            rule, target = "surface", surface
            if r and r["support"] in structural:   # "on the floor", "next to the aisle": a floor object
                rule = "floor"
            elif sup and r["relation"] == "on" and sup["top"]:
                rule, target = "on", sup["top"]
            elif sup and r["relation"] in ("under", "beside"):
                rule = r["relation"]
            if rule == "surface" and (surface is None or max(dims) > FLOOR_OBJECT_DIM):
                rule = "floor"

            pos = None
            if rule in ("on", "surface"):
                key = face_key(target)
                if key not in packers:
                    items = face_items.get(key) or (face_items.get(("on", r["support"])) if rule == "on" else None) or []
                    packers[key] = SurfacePacker(target["lo"], target["hi"])
                    planned[key] = packers[key].plan(items)
                xy = planned[key][raw] if raw in planned[key] else packers[key].take(dims)
                if xy is not None:
                    pos = xy + [target["z"] + DROP_GAP + dims[2] / 2]
                elif rule == "on" and sup and sup["body"].startswith("ear_"):
                    # a stack on an inserted object wider than itself: centred on top, recorded
                    pos = list(target["center"]) + [target["z"] + DROP_GAP + dims[2] / 2]
                    place["note"] = "oversize_stack"
                else:  # the surface is full: the object goes to the floor beside the support
                    place["note"] = "surface_full"
                    rule = "floor" if rule == "surface" else "beside"
            if pos is None:  # under / beside / floor: on the floor outside the support's footprint, facing the room centre
                if rule in ("under", "beside") and sup and sup["aabb"] is not None:
                    key, lo, hi = sup["body"], sup["aabb"][0], sup["aabb"][1]
                elif surface:
                    key, lo, hi = "main_surface", surface["lo"], surface["hi"]
                else:
                    key, lo, hi = "room", None, None
                slot = floor_slots.setdefault(key, SlotAllocator()).take(max(dims[:2]))
                if lo is not None:
                    pos = floor_point(lo, hi, room_center, dims, slot)
                else:
                    pos = [room_center[0] + slot, room_center[1], dims[2] / 2 + DROP_GAP]

            prefix = INSERT_PREFIX.format(i=k)
            obj_xml = self._install_uid(o["uid"])
            child = mj.MjSpec.from_file(str(obj_xml))
            _absolutize_assets(child, obj_xml.parent)
            frame = spec.worldbody.add_frame(pos=pos)
            roots = []
            b = child.worldbody.first_body()
            while b is not None:
                roots.append(b)
                b = child.worldbody.next_body(b)
            attached_names = []
            for b in roots:
                attached = frame.attach_body(b, prefix, "")
                attached_names.append(attached.name)
            body_name = attached_names[0]
            model = spec.compile()
            data = mj.MjData(model)
            geo = MjGeometry(mj, model, data)
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name)
            poses[raw] = {"body": body_name, "aabb": geo.aabb(bid), "top": geo.top_face(bid)}
            place.update(rule=rule, body=body_name, category=o.get("thor_type"), dims=dims,
                         pose=list(map(float, pos)) + [1, 0, 0, 0], frame_pos=list(map(float, pos)))
            rec["placements"].append(place)

        # settle the inserted objects until they rest (or SETTLE_MAX_STEPS) and write the resting
        # poses back into the spec, so the saved scene loads at rest
        inserted = [p for p in rec["placements"] if p["kind"] == "insert"]
        rec["settle"] = None
        if inserted:
            model = spec.compile()
            data = mj.MjData(model)
            mj.mj_forward(model, data)
            bids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, p["body"]) for p in inserted]
            steps, settled, moved, turned = 0, False, 0.0, 0.0
            while not settled and steps < SETTLE_MAX_STEPS:
                pos0 = np.asarray([data.xpos[b] for b in bids]).copy()
                quat0 = np.asarray([data.xquat[b] for b in bids]).copy()
                for _ in range(SETTLE_STEPS):
                    mj.mj_step(model, data)
                steps += SETTLE_STEPS
                pos1 = np.asarray([data.xpos[b] for b in bids])
                quat1 = np.asarray([data.xquat[b] for b in bids])
                moved = float(np.max(np.linalg.norm(pos1 - pos0, axis=1)))
                dots = np.clip(np.abs(np.sum(quat0 * quat1, axis=1)), 0.0, 1.0)
                turned = float(np.max(np.degrees(2.0 * np.arccos(dots))))
                settled = moved < SETTLE_MOVE_TOL and turned < SETTLE_TURN_TOL
            rec["settle"] = {"steps": steps, "settled": settled, "max_move_last_round_m": moved,
                             "max_turn_last_round_deg": turned}
            for p, bid in zip(inserted, bids):
                world_pos = data.xpos[bid].copy()
                world_quat = data.xquat[bid].copy()
                body = spec.body(p["body"])
                body.pos = [float(v) for v in (world_pos - np.asarray(p["frame_pos"]))]
                body.quat = _quat_wxyz(world_quat)
                p["pose"] = [float(v) for v in world_pos] + _quat_wxyz(world_quat)
            model = spec.compile()
            data = mj.MjData(model)
        geo = MjGeometry(mj, model, data)

        # cameras from the task objects' bounding boxes
        pts, focus_pt = [], None
        for p in rec["placements"]:
            if not p["body"]:
                continue
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, p["body"])
            ab = geo.aabb(bid) if bid >= 0 else None
            c = [float(v) for v in (ab[0] + ab[1]) / 2] if ab else p["pose"][:3]
            pts.append(c)
            if p["raw_name"] == focus:
                focus_pt = c
        if focus_pt is None:
            focus_pt = (surface["center"] + [surface["z"]]) if surface else (pts[0] if pts else room_center + [0.9])
            if focus is None:
                focus = "main_surface"
        if not pts:
            pts = [focus_pt]
        planner = camera_from_points(pts, focus_pt, room_center)
        rec["focus_object"] = focus
        rec["cameras"] = {"planner": planner, "overview": overview_camera(planner),
                          "topdown": topdown_camera(room_center, room_diag)}
        rec["versions"] = self._versions()
        rec["status"] = "ok"
        return MolmoBuiltScene(mj, spec, model, data, rec, house_meta)

    def _room_body_ids(self, mj, model, data, meta: dict, room: RoomRef, polygon) -> list[int]:
        if room.source == "ithor" or room.room_id is None:
            return list(range(1, model.nbody))
        want = int(re.sub(r"\D", "", room.room_id) or 0)
        ids = []
        for body, v in meta.get("objects", {}).items():
            if v.get("room_id") == want:
                bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body)
                if bid >= 0:
                    ids.append(bid)
        if not ids and polygon:
            for b in range(1, model.nbody):
                x, y = data.xpos[b][:2]
                if point_in_polygon(float(x), float(y), polygon):
                    ids.append(b)
        return ids or list(range(1, model.nbody))

    @staticmethod
    def _main_surface(geo: MjGeometry, model, room_bodies: list[int], meta: dict) -> dict | None:
        mj = geo.mj
        best, best_key = None, None
        for b in room_bodies:
            if int(model.body_parentid[b]) != 0:
                continue  # top-level bodies only; children are measured with their parent
            face = geo.top_face(b, SURFACE_Z)
            if not face or face["area"] < SURFACE_MIN_AREA:
                continue
            name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b) or ""
            cat = str(meta.get("objects", {}).get(name, {}).get("category") or "")
            text = f"{name} {cat}".lower()
            kw = 1 if any(w in text for w in rm.SURFACE_WORDS) else 0
            key = (kw, face["area"])
            if best_key is None or key > best_key:
                best, best_key = dict(face, body=name), key
        return best

    @staticmethod
    def _versions() -> dict:
        """Package versions plus what identifies the asset and house data: the asset and cache
        directories, the Holodeck house-set version the room index was built from, and the contents
        of any small version or revision marker file within two levels of the asset root."""
        import os

        out: dict = {"molmo_spaces": None, "mujoco": None}
        try:
            import importlib.metadata as im

            out["molmo_spaces"] = im.version("molmo-spaces")
            out["mujoco"] = im.version("mujoco")
        except Exception:  # noqa: BLE001
            pass
        out["assets_dir"] = os.environ.get("MLSPACES_ASSETS_DIR")
        out["cache_dir"] = os.environ.get("MLSPACES_CACHE_DIR")
        try:
            import index_rooms

            out["holodeck_house_set"] = index_rooms.VERSION
        except Exception:  # noqa: BLE001
            out["holodeck_house_set"] = None
        markers: dict[str, str] = {}
        root = Path(out["assets_dir"]) if out["assets_dir"] else None
        if root and root.is_dir():
            for pattern in ("*version*", "*VERSION*", "*revision*", ".hf_revision", "*/*version*", "*/*revision*"):
                for p in sorted(root.glob(pattern)):
                    if p.is_file() and p.stat().st_size <= 4096:
                        try:
                            markers[str(p.relative_to(root))] = p.read_text(errors="replace").strip()[:500]
                        except OSError:
                            pass
        out["asset_version_files"] = markers
        return out

    def load(self, task_dir: Path) -> BuiltScene:
        mj = self.mj
        rec = json.loads((task_dir / "record.json").read_text())
        xml = task_dir / rec["scene_xml"]
        spec = mj.MjSpec.from_file(str(xml))
        model = spec.compile()
        data = mj.MjData(model)
        meta_path = task_dir / f"{rec['scene_stem']}_metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"objects": {}}
        return MolmoBuiltScene(mj, spec, model, data, rec, meta)


# ---------------------------------------------------------------- factory


def make_backend(name: str) -> Backend:
    if name == "fake":
        return FakeBackend()
    if name == "molmospaces":
        return MolmoSpacesBackend()
    raise ValueError(f"unknown backend {name!r}")


def build_one(backend: Backend, record: dict, task_dir: Path) -> dict:
    """Build, save and render one task; never raises. The task directory is removed first, so a
    rebuild leaves no files from an earlier room choice. Returns the saved record, whose status is
    ok, no_room, render_failed (scene saved, views missing) or error."""
    room = None
    if task_dir.exists():
        shutil.rmtree(task_dir)
    try:
        room = backend.pick_room(record)
        if room is None:
            rec = dict(record, status="no_room", error=None, backend=backend.name,
                       missing_existing=record.get("_missing_existing", []),
                       built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            task_dir.mkdir(parents=True, exist_ok=True)
            (task_dir / "record.json").write_text(json.dumps(rec, indent=1))
            return rec
        scene = backend.build(record, room)
        rec = scene.save(task_dir)
    except Exception as e:  # noqa: BLE001 - recorded per task
        rec = dict(record, status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(),
                   backend=backend.name, built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   house=room.house if room else None, room_id=room.room_id if room else None,
                   room_type=room.room_type if room else None)
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "record.json").write_text(json.dumps(rec, indent=1))
        return rec
    try:
        scene.render_views(task_dir / "views")
    except Exception as e:  # noqa: BLE001 - the saved scene and record are kept
        rec.update(status="render_failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        (task_dir / "record.json").write_text(json.dumps(rec, indent=1))
    return rec
