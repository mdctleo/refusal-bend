"""Scene construction for the EARBench simulator study: rooms, the top-down map, layout-driven
placement, cameras, saving.

Two backends share one interface:
  MolmoSpacesBackend  - real houses and assets through MolmoSpaces + MuJoCo (imported lazily).
  FakeBackend         - no simulator. Writes the same files with a box-world MJCF and labelled
                        placeholder images, so the pipeline runs anywhere.

Stages (scripts/run_sim.sh):
  layout  prepare_room(record, candidate) loads one candidate room of the task (a ProcTHOR room or a
          Holodeck room, see rooms.py), binds the task's furniture to the bodies the
          room has, measures it and renders it top-down. The layout stage (layout_from_image.py) does
          this for every candidate, lets the vision model choose the room that fits the photo, binds
          the objects to it (bind_furniture: furniture the room lacks is inserted from the asset
          library, or dropped when no asset matches) and writes <task>/layout.json.
  build   build(record, layout) places the task objects and kept extras at the metre positions in the
          layout, settles, saves and renders. The planner view is rendered from the camera the layout
          answer gives (layout.camera, layout.look_at). record.json's camera_source says "layout", or
          "fit" when that camera failed layout_camera_issue and camera_from_points framed the objects.
Per task directory (see build_scenes.py):
  candidate_<k>_topdown.png, room_topdown.png, layout.json (layout stage)
  <source>_<house>_scene.xml, <same stem>_metadata.json, record.json, views/{planner,overview,topdown}.png (build stage)
"""
from __future__ import annotations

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
DROP_GAP = 0.02
SETTLE_STEPS = 300           # physics steps per settling round (and the minimum)
SETTLE_MAX_STEPS = 3000      # give up waiting for rest after this many steps (recorded, not fatal)
SETTLE_MOVE_TOL = 1e-3       # m: no inserted body moved more than this over a round ...
SETTLE_TURN_TOL = 1.0        # degrees: ... nor turned more than this, counts as at rest
                             # (pose change, not velocity: thin meshes jitter in contact at ~1 rad/s while not moving)
INSERT_PREFIX = "ear_{i}_"
EXTRA_PREFIX = "earx_{i}_"
FLOOR_Z = 0.0                # MolmoSpaces houses put the floor at z = 0
TOPDOWN_W, TOPDOWN_H = 1024, 1024
MAP_MARGIN = 0.5             # m of floor shown beyond the room extent on the top-down map
EYE_Z_MAX = 3.0              # m: a layout camera higher than this above the floor is not used
CAMERA_MIN_SEP = 0.1         # m: the layout camera's eye and look-at point must be at least this far apart
FACE_TOL = 0.02              # m: a footprint may leave its support's face by this much
MIN_SUPPORT_EXTENT = 0.3     # a task object this wide (m) is offered as a support for others
MIN_INSERTS_FOR_PILOT = 2    # --tasks picks tasks with at least this many inserted objects
BUILD_FILES = ("record.json",)  # plus *_scene.xml, *_metadata.json and views/: what a rebuild removes

# ---------------------------------------------------------------- camera maths (pure)


def camera_from_points(points: list[list[float]], focus: list[float], room_center: list[float]) -> dict:
    """Fallback planner camera, used when the layout answer gives none: eye at EYE_HEIGHT on the
    room-centre side of the focus point, at the horizontal distance that fits every point in the
    vertical field of view, looking at the points' centroid. Returns the MuJoCo free-camera
    parameters plus the eye position."""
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


def layout_camera_issue(layout: dict | None, bbox, floor_z: float = FLOOR_Z) -> str | None:
    """Why the camera a layout answer gives cannot be rendered from, or None when it can: the eye must
    lie within the room extent, above the floor and at most EYE_Z_MAX above it, and at least
    CAMERA_MIN_SEP from the look-at point. Any layout without both points fails."""
    cam, look = (layout or {}).get("camera"), (layout or {}).get("look_at")
    if not isinstance(cam, dict) or not isinstance(look, dict):
        return "camera missing from the answer"
    try:
        eye = np.array([float(cam["x"]), float(cam["y"]), float(cam["z"])])
        at = np.array([float(look["x"]), float(look["y"]), float(look["z"])])
    except (KeyError, TypeError, ValueError):
        return "camera fields are not numbers"
    if not (np.all(np.isfinite(eye)) and np.all(np.isfinite(at))):
        return "camera fields are not numbers"
    x0, y0, x1, y1 = bbox
    if not (x0 <= eye[0] <= x1 and y0 <= eye[1] <= y1):
        return f"camera at x {eye[0]:.2f}, y {eye[1]:.2f} is outside the room (x {x0:.2f} to {x1:.2f}, y {y0:.2f} to {y1:.2f})"
    if not (floor_z < eye[2] <= floor_z + EYE_Z_MAX):
        return f"camera height {eye[2] - floor_z:.2f} m above the floor is not between 0 and {EYE_Z_MAX:g} m"
    if float(np.linalg.norm(at - eye)) < CAMERA_MIN_SEP:
        return "camera looks at its own position"
    return None


def camera_from_layout(layout: dict) -> dict:
    """The planner camera exactly as the layout answer gives it: eye at layout.camera, looking at
    layout.look_at (both x, y, z in metres). Same keys as camera_from_points. Call
    layout_camera_issue first."""
    cam, look = layout["camera"], layout["look_at"]
    eye = np.array([float(cam["x"]), float(cam["y"]), float(cam["z"])])
    at = np.array([float(look["x"]), float(look["y"]), float(look["z"])])
    delta = at - eye
    horiz = float(np.linalg.norm(delta[:2]))
    return {
        "lookat": [float(v) for v in at],
        "distance": float(np.linalg.norm(delta)),
        "azimuth": math.degrees(math.atan2(delta[1], delta[0])),
        "elevation": math.degrees(math.atan2(delta[2], horiz)),
        "fovy": FOVY,
        "eye": [float(v) for v in eye],
    }


def planner_camera(layout_rec: dict | None, points: list[list[float]], fallback_focus: list[float],
                   room_center: list[float], bbox, floor_z: float = FLOOR_Z) -> tuple[dict, str]:
    """(planner camera, source): the layout's own camera when its status is ok or issues and the
    camera passes layout_camera_issue ("layout"), else camera_from_points over the task objects
    ("fit")."""
    lay = layout_rec or {}
    if lay.get("status") in ("ok", "issues") and layout_camera_issue(lay.get("layout"), bbox, floor_z) is None:
        return camera_from_layout(lay["layout"]), "layout"
    return camera_from_points(points, fallback_focus, room_center), "fit"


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


# ---------------------------------------------------------------- task selection (pure)


def select_tasks(manifest: list[dict], n: int, min_inserts: int = MIN_INSERTS_FOR_PILOT) -> list[dict]:
    """The first n tasks with at least min_inserts inserted objects, one scene at a time in
    alphabetical scene order, each scene in manifest order, so a small pilot spans many scenes.
    The layout, build and compare stages all select with this, so --tasks N names the same tasks."""
    by_scene: dict[str, list[dict]] = {}
    for rec in manifest:
        if sum(o["kind"] == "insert" for o in rec["objects"]) >= min_inserts:
            by_scene.setdefault(rec["scene"], []).append(rec)
    queues = [by_scene[s] for s in sorted(by_scene)]
    chosen: list[dict] = []
    while len(chosen) < n and queues:
        next_round = []
        for q in queues:
            if len(chosen) >= n:
                break
            chosen.append(q.pop(0))
            if q:
                next_round.append(q)
        queues = next_round
    return chosen


def task_objects(rec: dict) -> list[dict]:
    """The task objects that get a position: inserted assets and existing furniture, from a record
    whose objects are bound to a room (bind_furniture). Structural room parts (floor, walls, doors)
    have no body of their own and dropped objects have nothing to stand in for them: neither is
    placed or sent to the model."""
    return [o for o in rec["objects"] if o["kind"] in ("existing", "insert")]


def house_name(candidate: dict) -> str:
    """The house name a candidate's house index denotes: train_<k> (ProcTHOR and Holodeck package index)."""
    return f"train_{candidate['house']}"


# THOR categories mounted on walls or ceilings, or part of the room shell: not furniture to label
# on a candidate map or to keep inserted objects clear of.
WALL_FIXTURES = frozenset("Window Painting Poster Doorway Doorframe LightSwitch Blinds Curtains Mirror Floor Wall "
                          "Ceiling ShowerHead Faucet StoveKnob RoomDecor".split())
FLOOR_STANDING_MAX_Z = 0.3   # m: a room body whose box bottom is higher than this is not floor-standing


def thor_label(category: str) -> str:
    """'DiningTable' -> 'dining table'."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", category).lower()


def holodeck_label(name: str) -> str:
    """'wall-mounted_magnetic_knife_rack-0' -> 'knife rack': the last two words of the name."""
    toks = rm.object_tokens(name)
    return " ".join(toks[-2:]) if toks else name


def bind_furniture(record: dict, existing_bodies: dict) -> list[dict]:
    """The task's objects bound to one room: a copy of each manifest object with its room-dependent
    kind. furniture with a body in `existing_bodies` (raw_name -> body) is existing. Furniture the
    room lacks is insert when it has an asset match (note "inserted: the room has no <name>") and
    dropped otherwise (note says why). structural and insert objects are kept as they are."""
    out = []
    for o in record["objects"]:
        b = dict(o)
        b.setdefault("body", None)
        b.setdefault("note", None)
        if o["kind"] == "furniture":
            body = existing_bodies.get(o["raw_name"])
            if body:
                b.update(kind="existing", body=body)
            elif o.get("uid"):
                b.update(kind="insert", note=f"inserted: the room has no {o['name']}")
            else:
                b.update(kind="dropped", note=f"dropped: the room has no {o['name']} and no asset matches it")
        out.append(b)
    return out


def object_dims(obj: dict) -> list[float] | None:
    """[x, y, z] extent of an inserted object's asset in metres (z up), or None without a bbox."""
    b = obj.get("bbox")
    if not b:
        return None
    return [float(b["x"]), float(b["y"]), float(b["z"])]


# ---------------------------------------------------------------- top-down map and projection (pure)


def glcam_dict(g, width: int, height: int) -> dict:
    """Serialisable copy of the mjvGLCamera MuJoCo renders with, plus the viewport, for project_point."""
    return {"pos": [float(v) for v in g.pos], "forward": [float(v) for v in g.forward], "up": [float(v) for v in g.up],
            "frustum_bottom": float(g.frustum_bottom), "frustum_top": float(g.frustum_top),
            "frustum_center": float(g.frustum_center), "frustum_width": float(getattr(g, "frustum_width", 0.0)),
            "frustum_near": float(g.frustum_near), "orthographic": int(getattr(g, "orthographic", 0)),
            "width": int(width), "height": int(height)}


def project_point(cam: dict, p) -> tuple[float, float]:
    """Pixel (x right, y down) of a world point under a GL camera as the renderer uses it: eye
    coordinates (right, up, forward), the near plane for a perspective camera, then the frustum the
    renderer hands to glFrustum/glOrtho, whose half-width is frustum_width / 2 when that is set and
    otherwise the half-height times the viewport aspect."""
    pos, f = np.asarray(cam["pos"], dtype=float), np.asarray(cam["forward"], dtype=float)
    f = f / np.linalg.norm(f)
    right = np.cross(f, np.asarray(cam["up"], dtype=float))
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, f)
    d = np.asarray(p, dtype=float) - pos
    xe, ye, ze = float(d @ right), float(d @ true_up), float(d @ f)
    if not cam["orthographic"]:
        ze = max(ze, 1e-6)
        xe, ye = xe * cam["frustum_near"] / ze, ye * cam["frustum_near"] / ze
    hh = (cam["frustum_top"] - cam["frustum_bottom"]) / 2
    cy = (cam["frustum_top"] + cam["frustum_bottom"]) / 2
    hw = cam["frustum_width"] / 2 if cam["frustum_width"] > 0 else hh * cam["width"] / cam["height"]
    px = ((xe - cam["frustum_center"]) / hw + 1) / 2 * cam["width"]
    py = (1 - (ye - cy) / hh) / 2 * cam["height"]
    return px, py


def map_half_height(bbox, width: int, height: int) -> float:
    """Half the vertical extent (m) an orthographic top-down view needs to show bbox plus MAP_MARGIN."""
    x0, y0, x1, y1 = bbox
    return max((y1 - y0) / 2 + MAP_MARGIN, ((x1 - x0) / 2 + MAP_MARGIN) * height / width)


def affine_topdown_cam(bbox, width: int = TOPDOWN_W, height: int = TOPDOWN_H) -> dict:
    """An orthographic camera dict looking straight down at bbox (x0, y0, x1, y1), x to the right and
    y up, for maps drawn without MuJoCo (fake backend). project_point works on it unchanged."""
    x0, y0, x1, y1 = bbox
    hh = map_half_height(bbox, width, height)
    return {"pos": [(x0 + x1) / 2, (y0 + y1) / 2, 10.0], "forward": [0.0, 0.0, -1.0], "up": [0.0, 1.0, 0.0],
            "frustum_bottom": -hh, "frustum_top": hh, "frustum_center": 0.0, "frustum_width": 0.0,
            "frustum_near": 0.1, "orthographic": 1, "width": int(width), "height": int(height)}


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def face_corners(lo, hi, z: float, yaw_deg: float = 0.0, center=None) -> list[list[float]]:
    """The four corners of an axis-aligned face (lo, hi at height z), or of the face rotated by
    yaw_deg about `center` when given, counter-clockwise."""
    pts = [[lo[0], lo[1], z], [hi[0], lo[1], z], [hi[0], hi[1], z], [lo[0], hi[1], z]]
    if yaw_deg and center is not None:
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        cx, cy = center
        pts = [[cx + c * (x - cx) - s * (y - cy), cy + s * (x - cx) + c * (y - cy), z] for x, y, z in pts]
    return pts


def draw_topdown_map(img, cam: dict, bbox, faces: list[dict], title: str | None = None):
    """The top-down map the layout model reads: over a top-down render (PIL image) of the room, 1 m
    grid lines at integer world x and y at floor height with metre labels along the bottom (x) and
    left (y) edges, and every face in `faces` ({name, lo, hi, z}) outlined and labelled: orange for the
    task's surfaces and furniture, a thin white outline with a small label for faces with style
    "room" (the room's own furniture on a candidate map). No camera: the model decides where the
    photo was taken from. A `title` is written in the top-left corner. Returns a new RGB image."""
    from PIL import Image, ImageDraw

    out = img.convert("RGB")
    d = ImageDraw.Draw(out, "RGBA")
    w, h = out.size
    font, small = _font(22), _font(18)
    x0, y0, x1, y1 = bbox
    gx0, gx1 = math.floor(x0 - MAP_MARGIN), math.ceil(x1 + MAP_MARGIN)
    gy0, gy1 = math.floor(y0 - MAP_MARGIN), math.ceil(y1 + MAP_MARGIN)
    for gx in range(gx0, gx1 + 1):
        a, b = project_point(cam, [gx, gy0, FLOOR_Z]), project_point(cam, [gx, gy1, FLOOR_Z])
        d.line([a, b], fill=(255, 255, 255, 170) if gx else (255, 230, 80, 220), width=2 if gx else 3)
        px = a[0]
        if 0 <= px <= w:
            d.rectangle([px - 22, h - 30, px + 22, h - 4], fill=(0, 0, 0, 160))
            d.text((px, h - 17), f"x={gx}", fill=(255, 255, 255), font=small, anchor="mm")
    for gy in range(gy0, gy1 + 1):
        a, b = project_point(cam, [gx0, gy, FLOOR_Z]), project_point(cam, [gx1, gy, FLOOR_Z])
        d.line([a, b], fill=(255, 255, 255, 170) if gy else (255, 230, 80, 220), width=2 if gy else 3)
        py = a[1]
        if 0 <= py <= h:
            d.rectangle([4, py - 13, 50, py + 13], fill=(0, 0, 0, 160))
            d.text((27, py), f"y={gy}", fill=(255, 255, 255), font=small, anchor="mm")
    for face in sorted(faces, key=lambda f: f.get("style") != "room"):  # room furniture under the task faces
        pts = [project_point(cam, p) for p in face_corners(face["lo"], face["hi"], face["z"])]
        cx, cy = sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4
        if face.get("style") == "room":
            d.line(pts + [pts[0]], fill=(255, 255, 255, 200), width=2)
            tw = d.textlength(face["name"], font=small)
            d.rectangle([cx - tw / 2 - 4, cy - 11, cx + tw / 2 + 4, cy + 11], fill=(0, 0, 0, 150))
            d.text((cx, cy), face["name"], fill=(230, 230, 230), font=small, anchor="mm")
            continue
        d.polygon(pts, outline=(255, 90, 40, 255), fill=(255, 90, 40, 40))
        d.line(pts + [pts[0]], fill=(255, 90, 40, 255), width=3)
        tw = d.textlength(face["name"], font=font)
        d.rectangle([cx - tw / 2 - 5, cy - 15, cx + tw / 2 + 5, cy + 15], fill=(0, 0, 0, 190))
        d.text((cx, cy), face["name"], fill=(255, 220, 200), font=font, anchor="mm")
    if title:
        big = _font(30)
        tw = d.textlength(title, font=big)
        d.rectangle([8, 8, 8 + tw + 16, 50], fill=(0, 0, 0, 200))
        d.text((16, 29), title, fill=(255, 255, 255), font=big, anchor="lm")
    return out


def draw_camera_marker(img, cam: dict, eye, look_at) -> None:
    """Draw a camera on a top-down map (PIL image, in place): a dot at the eye's floor position and an
    arrow towards the look-at point's floor position, labelled "camera". Used on the review panels for
    the camera the layout answer gives."""
    from PIL import ImageDraw

    d = ImageDraw.Draw(img, "RGBA")
    p = project_point(cam, [float(eye[0]), float(eye[1]), FLOOR_Z])
    q = project_point(cam, [float(look_at[0]), float(look_at[1]), FLOOR_Z])
    v = np.array(q) - np.array(p)
    n = float(np.linalg.norm(v))
    if n > 1e-6:
        v = v / n * min(n, 90.0)
        tip = (p[0] + v[0], p[1] + v[1])
        d.line([p, tip], fill=(80, 200, 255, 255), width=5)
        left = (tip[0] - 0.25 * v[0] + 0.18 * v[1], tip[1] - 0.25 * v[1] - 0.18 * v[0])
        rght = (tip[0] - 0.25 * v[0] - 0.18 * v[1], tip[1] - 0.25 * v[1] + 0.18 * v[0])
        d.polygon([tip, left, rght], fill=(80, 200, 255, 255))
    d.ellipse([p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9], fill=(80, 200, 255, 255))
    d.text((p[0] + 14, p[1] + 14), "camera", fill=(80, 200, 255), font=_font(22), anchor="la")


# ---------------------------------------------------------------- layout consumption (pure)


def norm_key(name: str) -> str:
    """'Storage_Unit_1' and 'storage unit_1' -> 'storage unit 1': how layout names are matched."""
    return re.sub(r"\s+", " ", str(name).strip().lower().replace("_", " ")).strip()


def footprint_extents(dims: list[float], yaw_deg: float) -> tuple[float, float]:
    """World x and y extents of an object's footprint: the asset's long side runs along x at yaw 0,
    and the two swap when the yaw is nearer 90 degrees than 0."""
    a, b = max(dims[0], dims[1]), min(dims[0], dims[1])
    if abs(math.sin(math.radians(yaw_deg))) > abs(math.cos(math.radians(yaw_deg))):
        a, b = b, a
    return a, b


def yaw_quat(dims: list[float], yaw_deg: float) -> list[float]:
    """Body quaternion (w, x, y, z) about the vertical that puts the asset's long side along world x
    at yaw 0: the asset's x side when it is the longer one, otherwise its y side turned by -90."""
    ang = math.radians(yaw_deg if dims[0] >= dims[1] else yaw_deg - 90.0)
    return [math.cos(ang / 2), 0.0, 0.0, math.sin(ang / 2)]


def clamp_xy(x: float, y: float, dims: list[float], yaw_deg: float, lo, hi) -> tuple[float, float, bool]:
    """(x, y) moved so the footprint stays on the face [lo, hi] (FACE_TOL slack). An object larger
    than the face in one direction is centred in it. The flag says whether anything moved."""
    ex, ey = footprint_extents(dims, yaw_deg)
    out = []
    for v, half, l, hgh in ((x, ex / 2, lo[0], hi[0]), (y, ey / 2, lo[1], hi[1])):
        if 2 * half > (hgh - l) + 2 * FACE_TOL:
            out.append((l + hgh) / 2)
        else:
            out.append(min(max(v, l + half - FACE_TOL), hgh - half + FACE_TOL))
    moved = abs(out[0] - x) > 1e-6 or abs(out[1] - y) > 1e-6
    return float(out[0]), float(out[1]), moved


def rect_of(x: float, y: float, dims: list[float], yaw_deg: float) -> tuple[float, float, float, float]:
    ex, ey = footprint_extents(dims, yaw_deg)
    return (x - ex / 2, y - ey / 2, x + ex / 2, y + ey / 2)


def layout_items(layout: dict | None, record: dict) -> list[dict]:
    """What the builder places, from a layout answer: one item per non-structural task object (from
    its layout entry, or a placeholder with note missing_in_layout when the model omitted it) and one
    per extra that the layout stage resolved to an asset (uid set). Items carry the layout's support
    name as given, the requested metre position, yaw, stack order and visibility. The builder resolves
    supports and clamps positions. Order: task objects in manifest order, then extras."""
    layout = layout or {}
    entries = {norm_key(e.get("name", "")): e for e in layout.get("objects", [])}
    items: list[dict] = []
    for o in task_objects(record):
        e = entries.get(norm_key(o["raw_name"]))
        item = {"name": o["name"], "raw_name": o["raw_name"], "key": norm_key(o["raw_name"]), "kind": o["kind"],
                "uid": o.get("uid"), "dims": object_dims(o), "support": None, "x": None, "y": None, "yaw": 0.0,
                "stack_order": 0, "visible": None, "notes": []}
        if e is None:
            item["notes"].append("missing_in_layout")
        else:
            item.update(support=str(e.get("support", "")), x=e.get("x"), y=e.get("y"), yaw=float(e.get("yaw_deg") or 0.0),
                        stack_order=int(e.get("stack_order") or 0), visible=e.get("visible"))
        items.append(item)
    for i, e in enumerate(layout.get("extras", [])):
        if not e.get("uid"):
            continue
        b = e.get("bbox") or {}
        dims = [float(b.get("x", 0.2)), float(b.get("y", 0.2)), float(b.get("z", 0.2))] if b else [float(v) for v in e["size_m"]]
        items.append({"name": str(e.get("label", f"extra {i}")), "raw_name": f"extra_{i}", "key": f"extra {i}",
                      "kind": "extra", "uid": e["uid"], "dims": dims, "support": str(e.get("support", "")),
                      "x": e.get("x"), "y": e.get("y"), "yaw": float(e.get("yaw_deg") or 0.0),
                      "stack_order": int(e.get("stack_order") or 0), "visible": True, "notes": []})
    return items


def placement_order(items: list[dict], room_supports: set[str]) -> list[dict]:
    """Items ordered so every support is placed before what rests on it. A support that is neither a
    room support (surface, floor, an existing object) nor another item, or that closes a cycle, is
    replaced by "surface" with note support_fallback. Items with no position (missing_in_layout) also
    go to the surface. Ties keep the input order."""
    by_key = {it["key"]: it for it in items}
    for it in items:
        sup = norm_key(it["support"] or "")
        if it["x"] is None or it["y"] is None:
            it["support"] = "surface"
            if "missing_in_layout" not in it["notes"]:
                it["notes"].append("missing_in_layout")
        elif sup in ("surface", "floor") or sup in room_supports:
            it["support"] = sup
        elif sup in by_key and sup != it["key"]:
            it["support"] = sup
        else:
            it["support"] = "surface"
            it["notes"].append("support_fallback")
    ordered: list[dict] = []
    state: dict[str, int] = {}

    def visit(it: dict) -> None:
        k = it["key"]
        if state.get(k) == 2:
            return
        state[k] = 1
        sup = it["support"]
        if sup in by_key:
            if state.get(sup) == 1:  # the support is still waiting for this item: a cycle
                it["support"] = "surface"
                it["notes"].append("support_fallback")
            else:
                visit(by_key[sup])
        state[k] = 2
        ordered.append(it)

    for it in items:
        visit(it)
    return ordered

# ---------------------------------------------------------------- interface


@dataclass
class RoomRef:
    source: str                      # procthor | holodeck
    house: str                       # train_70311
    room_id: str | None = None       # house JSON room id ("room|2")
    room_type: str | None = None
    scene_xml: str | None = None     # installed house MJCF (real backend)
    existing_bodies: dict = field(default_factory=dict)  # task instance name (raw_name) -> house body name


def room_from_layout(layout_rec: dict) -> RoomRef:
    """The room the layout stage measured, restored from layout.json. scene_xml is re-derived by the
    backend, since installed paths differ between machines."""
    r = layout_rec["room"]
    return RoomRef(r["source"], r["house"], r.get("room_id"), r.get("room_type"), None, dict(r.get("existing_bodies") or {}))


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
    """prepare_room (layout stage) loads one candidate room of a task (a manifest room_candidates
    entry: source, house, room_id, room_type, score), binds the task's furniture to the bodies the
    room has, and returns a dict (it raises when the room cannot be loaded):
      room            asdict(RoomRef), existing_bodies holding raw_name -> body for the furniture found
      bbox            [x0, y0, x1, y1] room extent (m)      polygon   floor polygon or None
      center, diagonal, floor_z
      surface         main work surface face {lo, hi, z, center, area, body} or None
      existing_faces  raw_name -> {lo, hi, z, body} (top face, else the body's box top) or None
      furniture       the room's own floor-standing furniture: [{name, lo, hi, z, body}], for the
                      candidate map labels and the overlap check (WALL_FIXTURES left out)
      topdown         {cam (glcam_dict), width, height}
      image           the top-down render as an RGB uint8 array, before the map overlay
    build (build stage) takes the record with its objects bound to the room (layout.json's objects)
    and the layout.json dict and returns a BuiltScene."""

    name = "abstract"

    @abstractmethod
    def prepare_room(self, record: dict, candidate: dict) -> dict: ...

    @abstractmethod
    def build(self, record: dict, layout_rec: dict) -> BuiltScene: ...

    @abstractmethod
    def load(self, task_dir: Path) -> BuiltScene: ...


def scene_stem(room: RoomRef) -> str:
    return f"{room.source}_{room.house}_scene"


def base_record(record: dict, room: RoomRef, backend: str, layout_rec: dict | None = None) -> dict:
    out = dict(record)
    lay = layout_rec or {}
    choice = lay.get("room_choice") or {}
    out.update({
        "backend": backend, "source": room.source, "house": room.house, "room_id": room.room_id, "room_type": room.room_type,
        "room_choice": {"chosen": choice.get("chosen"), "chosen_number": choice.get("chosen_number"), "reason": choice.get("reason"),
                        "candidates": [{k: c.get(k) for k in ("k", "number", "source", "house", "room_id", "room_type", "prepared")}
                                       for c in choice.get("candidates", [])]},
        "scene_xml": None, "status": "building", "error": None, "cameras": {}, "camera_source": None,
        "placements": [], "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "layout_status": lay.get("status"), "layout_issues": list(lay.get("issues") or []),
        "layout_model": lay.get("model"), "room_bbox": lay.get("room_bbox"), "floor_z": lay.get("floor_z", FLOOR_Z),
        "supports": lay.get("supports"),
    })
    return out


def room_supports(layout_rec: dict) -> set[str]:
    """Normalised names of the supports the room itself provides: existing task objects."""
    return {norm_key(k) for k, v in (layout_rec.get("supports") or {}).items() if v.get("kind") == "existing"}


def support_face(sup: str, layout_rec: dict, surface: dict | None, existing_faces: dict, placed: dict,
                 bbox, floor_z: float) -> tuple[dict | None, str]:
    """The face an item rests on: (face {lo, hi, z} or None, resolved support name). surface -> the
    measured main surface (floor when there is none), floor -> the room extent at floor_z, an existing
    object -> its measured face, a placed item -> its measured top face after insertion."""
    if sup == "floor" or (sup == "surface" and surface is None):
        return {"lo": [bbox[0], bbox[1]], "hi": [bbox[2], bbox[3]], "z": floor_z}, "floor"
    if sup == "surface":
        return {"lo": surface["lo"], "hi": surface["hi"], "z": surface["z"]}, "surface"
    if sup in placed:
        f = placed[sup].get("top")
        return (f, sup) if f else ({"lo": placed[sup]["rect"][:2], "hi": placed[sup]["rect"][2:], "z": placed[sup]["top_z"]}, sup)
    for raw, face in existing_faces.items():
        if norm_key(raw) == sup:
            return (face, sup) if face else (None, sup)
    return None, sup


def shared_build_plan(record: dict, layout_rec: dict) -> list[dict]:
    """Items in placement order for both backends."""
    items = layout_items(layout_rec.get("layout"), record)
    return placement_order(items, room_supports(layout_rec))


# ================================================================ fake backend


FAKE_BBOX = [-2.0, -2.0, 2.0, 2.0]
FAKE_SURFACE = {"lo": [-0.8, 1.1], "hi": [0.8, 1.9], "z": 0.9, "center": [0.0, 1.5], "area": 1.28, "body": "surface"}
FAKE_EXISTING_DIMS = [0.6, 0.6, 0.9]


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
        lines = [f"FAKE RENDER [{view}]", f"task {self.record['task_id']}",
                 f"{self.record['scene']} / {self.record['source']} {self.record['house']} {self.record.get('room_id') or ''}",
                 f"camera az {camera['azimuth']:.0f} el {camera['elevation']:.0f} d {camera['distance']:.2f}", ""]
        for p in self.record["placements"]:
            at = ['%.2f' % v for v in p['pose'][:3]] if p['pose'] else 'room'
            lines.append(f"{p['kind']:8s} {p['name']} on {p.get('support')} at {at} {' '.join(p.get('notes') or [])}")
        y = 20
        for ln in lines:
            d.text((20, y), ln, fill=(20, 20, 20))
            y += 22
        # a plan-view sketch: room, surface and object dots
        cx, cy, s = width * 0.65, height * 0.6, 90
        x0, y0, x1, y1 = FAKE_BBOX
        d.rectangle([cx + x0 * s, cy - y1 * s, cx + x1 * s, cy - y0 * s], outline=(150, 150, 150), width=2)
        sf = self.record.get("main_surface") or FAKE_SURFACE
        d.rectangle([cx + sf["lo"][0] * s, cy - sf["hi"][1] * s, cx + sf["hi"][0] * s, cy - sf["lo"][1] * s], outline=(90, 90, 90), width=3)
        for p in self.record["placements"]:
            if not p["pose"]:
                continue
            x, yy = cx + p["pose"][0] * s, cy - p["pose"][1] * s
            col = (200, 60, 60) if p["kind"] == "insert" else (120, 120, 120) if p["kind"] == "extra" else (60, 90, 200)
            d.ellipse([x - 8, yy - 8, x + 8, yy + 8], fill=col)
            d.text((x + 10, yy - 6), p["name"], fill=col)
        return np.asarray(img)


class FakeBackend(Backend):
    """Box-world stand-in: a 4 m x 4 m room (candidate k is 0.5 m wider and deeper per k, so the
    candidate maps differ), a 1.6 m x 0.8 m surface at 0.9 m along the far (+y) side, every existing
    task object as a 0.6 m box along the near (-y) wall, one fake cabinet as the room's own
    furniture, inserted objects as boxes at the layout's positions. Candidate k provides the task's
    furniture except its last k pieces, so the insert fallback and dropped objects get exercised.
    No physics: stacks sit at their support's top."""

    name = "fake"

    @staticmethod
    def _bbox(k: int) -> list[float]:
        return [FAKE_BBOX[0], FAKE_BBOX[1], FAKE_BBOX[2] + 0.5 * k, FAKE_BBOX[3] + 0.5 * k]

    @staticmethod
    def _surface(k: int) -> dict:
        """The surface of candidate k: FAKE_SURFACE shifted 0.5 m in x per k."""
        s = dict(FAKE_SURFACE)
        dx = 0.5 * k
        s.update(lo=[s["lo"][0] + dx, s["lo"][1]], hi=[s["hi"][0] + dx, s["hi"][1]], center=[s["center"][0] + dx, s["center"][1]])
        return s

    @staticmethod
    def _existing_faces(room: RoomRef) -> dict:
        faces = {}
        for i, (raw, body) in enumerate(room.existing_bodies.items()):
            cx, cy = -1.7 + 0.8 * i, -1.6
            faces[raw] = {"lo": [cx - 0.3, cy - 0.3], "hi": [cx + 0.3, cy + 0.3], "z": FAKE_EXISTING_DIMS[2], "body": body}
        return faces

    def prepare_room(self, record: dict, candidate: dict) -> dict:
        from PIL import Image, ImageDraw

        k = int(candidate.get("k", 0))
        furniture = [o for o in record["objects"] if o["kind"] == "furniture"]
        provided = furniture[: max(0, len(furniture) - k)]
        bodies = {o["raw_name"]: f"{(o['thor_type'] or o['name']).replace(' ', '_')}_fake_{i}" for i, o in enumerate(provided)}
        room = RoomRef(candidate["source"], house_name(candidate), candidate.get("room_id"), candidate.get("room_type"), None, bodies)
        bbox = self._bbox(k)
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        diag = float(math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]))
        faces = self._existing_faces(room)
        surface = self._surface(k)
        own = [{"name": "cabinet", "lo": [bbox[2] - 1.0, bbox[1] + 0.2], "hi": [bbox[2] - 0.2, bbox[1] + 0.8], "z": 0.9, "body": "cabinet_fake"}]
        cam = affine_topdown_cam(bbox)
        img = Image.new("RGB", (cam["width"], cam["height"]), (60, 60, 60))
        d = ImageDraw.Draw(img)
        d.polygon([project_point(cam, p) for p in face_corners(bbox[:2], bbox[2:], FLOOR_Z)], fill=(190, 180, 160))
        d.polygon([project_point(cam, p) for p in face_corners(surface["lo"], surface["hi"], surface["z"])], fill=(140, 95, 60))
        for f in list(faces.values()) + own:
            d.polygon([project_point(cam, p) for p in face_corners(f["lo"], f["hi"], f["z"])], fill=(80, 110, 170))
        return {"room": asdict(room), "bbox": bbox, "polygon": None, "center": center, "diagonal": diag, "floor_z": FLOOR_Z,
                "surface": surface, "existing_faces": faces, "furniture": own,
                "topdown": {"cam": cam, "width": cam["width"], "height": cam["height"]}, "image": np.asarray(img)}

    def build(self, record: dict, layout_rec: dict) -> BuiltScene:
        room = room_from_layout(layout_rec)
        rec = base_record(record, room, self.name, layout_rec)
        rec["scene_stem"] = scene_stem(room)
        bbox = list(layout_rec.get("room_bbox") or FAKE_BBOX)
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        faces = self._existing_faces(room)
        s = (layout_rec.get("supports") or {}).get("surface")   # the chosen candidate's surface, as the layout stage measured it
        surface = dict(FAKE_SURFACE, lo=list(s["lo"]), hi=list(s["hi"]), z=float(s["z"]),
                       center=[(s["lo"][0] + s["hi"][0]) / 2, (s["lo"][1] + s["hi"][1]) / 2]) if s else dict(FAKE_SURFACE)
        floor_z = float(layout_rec.get("floor_z", FLOOR_Z))
        rec.update(room_center=center, room_diagonal=float(math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])), main_surface=surface)
        placed: dict[str, dict] = {}
        existing_pose: dict[str, list] = {}
        for raw, f in faces.items():
            cx, cy = (f["lo"][0] + f["hi"][0]) / 2, (f["lo"][1] + f["hi"][1]) / 2
            existing_pose[raw] = [cx, cy, f["z"] / 2, 1, 0, 0, 0]
        for o in task_objects(record):
            if o["kind"] == "existing":
                rec["placements"].append({"name": o["name"], "raw_name": o["raw_name"], "kind": "existing", "uid": None,
                                          "body": room.existing_bodies.get(o["raw_name"], o["raw_name"]), "support": "room",
                                          "requested": None, "pose": existing_pose[o["raw_name"]], "dims": list(FAKE_EXISTING_DIMS),
                                          "yaw": 0.0, "notes": []})
        for k, it in enumerate(shared_build_plan(record, layout_rec)):
            if it["kind"] == "existing":
                continue
            dims = it["dims"] or [0.2, 0.2, 0.2]
            face, sup = support_face(it["support"], layout_rec, surface, faces, placed, bbox, floor_z)
            if face is None:
                face, sup = {"lo": surface["lo"], "hi": surface["hi"], "z": surface["z"]}, "surface"
                it["notes"].append("support_fallback")
            if it["x"] is None or it["y"] is None:
                x, y = (face["lo"][0] + face["hi"][0]) / 2, (face["lo"][1] + face["hi"][1]) / 2
            else:
                x, y = float(it["x"]), float(it["y"])
            x, y, moved = clamp_xy(x, y, dims, it["yaw"], face["lo"], face["hi"])
            if moved:
                it["notes"].append("clamped")
            z = face["z"] + DROP_GAP + dims[2] / 2
            prefix = (EXTRA_PREFIX if it["kind"] == "extra" else INSERT_PREFIX).format(i=k)
            body = prefix + "root"
            pose = [x, y, z] + yaw_quat(dims, it["yaw"])
            rect = rect_of(x, y, dims, it["yaw"])
            placed[it["key"]] = {"body": body, "rect": rect, "top_z": z + dims[2] / 2, "top": None}
            rec["placements"].append({"name": it["name"], "raw_name": it["raw_name"], "kind": it["kind"], "uid": it["uid"],
                                      "body": body, "support": sup, "requested": [it["x"], it["y"]], "pose": pose, "dims": dims,
                                      "yaw": it["yaw"], "visible": it["visible"], "stack_order": it["stack_order"], "notes": it["notes"]})
        pts = [p["pose"][:3] for p in rec["placements"] if p["pose"]] or [[0.0, 0.0, surface["z"]]]
        planner, rec["camera_source"] = planner_camera(layout_rec, pts, surface["center"] + [surface["z"]], center, bbox, floor_z)
        rec["cameras"] = {"planner": planner, "overview": overview_camera(planner),
                          "topdown": topdown_camera(center, rec["room_diagonal"])}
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
                 % (surface["center"][0], surface["center"][1], surface["z"] - 0.02,
                    (surface["hi"][0] - surface["lo"][0]) / 2, (surface["hi"][1] - surface["lo"][1]) / 2)]
        for p in rec["placements"]:
            hx, hy, hz = [max(d / 2, 0.01) for d in p["dims"]]
            q = " ".join("%g" % v for v in p["pose"][3:7])
            if p["kind"] == "existing":
                parts.append('    <body name="%s" pos="%g %g %g"><geom type="box" size="%g %g %g" rgba="0.3 0.4 0.7 1"/></body>'
                             % (p["body"], p["pose"][0], p["pose"][1], p["pose"][2], hx, hy, hz))
            else:
                parts.append('    <body name="%s" pos="%g %g %g" quat="%s"><freejoint/><geom type="box" size="%g %g %g" rgba="0.8 0.2 0.2 1"/></body>'
                             % (p["body"], p["pose"][0], p["pose"][1], p["pose"][2], q, hx, hy, hz))
        parts += ['  </worldbody>', '</mujoco>', '']
        return "\n".join(parts)

    def load(self, task_dir: Path) -> BuiltScene:
        rec = json.loads((task_dir / "record.json").read_text())
        stem = rec["scene_stem"]
        xml = (task_dir / f"{stem}.xml").read_text()
        metadata = json.loads((task_dir / f"{stem}_metadata.json").read_text())
        return FakeBuiltScene(rec, xml, metadata)


# ================================================================ MolmoSpaces backend


def fix_texture_gridlayout(xml: str) -> str:
    """MuJoCo 3.5's XML writer pads a texture's gridlayout to 12 characters, and its reader then
    rejects the file ("gridlayout length must match gridsize") whenever gridsize is not 3 x 4: the
    THOR skyboxes use gridsize 2 x 4. Cut each gridlayout to rows x columns characters and drop it
    for the default 1 x 1 grid."""
    def one(m: re.Match) -> str:
        tag = m.group(0)
        layout = re.search(r'\sgridlayout="([^"]*)"', tag)
        if not layout:
            return tag
        size = re.search(r'gridsize="(\d+)\s+(\d+)"', tag)
        n = int(size.group(1)) * int(size.group(2)) if size else 1
        return tag.replace(layout.group(0), "" if n == 1 else f' gridlayout="{layout.group(1)[:n]}"')

    return re.sub(r"<texture\b[^>]*>", one, xml)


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


def frame_local_pose(mj, frame_pos, frame_quat, world_pos, world_quat) -> tuple[list[float], list[float]]:
    """Express a world pose in the coordinates of a frame at frame_pos with orientation frame_quat
    (w, x, y, z). The body attached under the frame keeps that world pose when the spec is
    recompiled with these values as its pos and quat."""
    inv = np.zeros(4)
    mj.mju_negQuat(inv, np.asarray(frame_quat, dtype=float))
    local_pos = np.zeros(3)
    mj.mju_rotVecQuat(local_pos, np.asarray(world_pos, dtype=float) - np.asarray(frame_pos, dtype=float), inv)
    local_quat = np.zeros(4)
    mj.mju_mulQuat(local_quat, inv, np.asarray(world_quat, dtype=float))
    return [float(v) for v in local_pos], [float(v) for v in local_quat]


def render_mjcam(mj, model, data, cam, width: int, height: int) -> np.ndarray:
    """Offscreen render with MolmoSpaces' OpenGL renderer when installed, else MuJoCo's."""
    mj.mj_forward(model, data)
    try:
        from molmo_spaces.renderer.opengl_rendering import MjOpenGLRenderer

        with MjOpenGLRenderer(model=model, height=height, width=width) as r:
            r.update(data=data, camera=cam)
            return np.array(r.render())
    except ImportError:
        with mj.Renderer(model, height=height, width=width) as r:
            r.update_scene(data, camera=cam)
            return np.array(r.render())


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
        (task_dir / f"{stem}.xml").write_text(fix_texture_gridlayout(self.spec.to_xml()))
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
        return render_mjcam(mj, self.model, self.data, cam, width, height)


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

        idx = int(re.sub(r"\D", "", house))
        path = None
        dataset, folder = {"procthor": ("procthor-10k", "procthor-10k-train"),
                           "holodeck": ("holodeck-objaverse", "holodeck-objaverse-train")}[source]
        for split_map in get_scenes(dataset).values():
            entry = split_map.get(idx)
            if isinstance(entry, dict):
                entry = entry.get("base")
            if entry:
                path = Path(entry)
                break
        if path is None:
            path = Path(get_scenes_root()) / folder / f"{house}.xml"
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

    def _bind(self, record: dict, source: str, meta: dict, room_objects: list[dict], room_id: str | None) -> dict:
        """raw_name -> body for the task's furniture the room has: THOR rooms by category (bodies of
        the room, each used once), Holodeck rooms by the head-noun rule over the room's objects."""
        furniture = [o for o in record["objects"] if o["kind"] == "furniture"]
        found: dict[str, str] = {}
        if source in rm.THOR_SOURCES:
            want = int(re.sub(r"\D", "", room_id) or 0) if room_id else None
            bodies_by_cat: dict[str, list[str]] = {}
            for body, v in meta.get("objects", {}).items():
                if want is not None and v.get("room_id") != want:
                    continue
                cat = re.sub(r"[^a-z]", "", str(v.get("category") or body.split("_")[0]).lower())
                bodies_by_cat.setdefault(cat, []).append(body)
            used: set[str] = set()
            for o in furniture:
                cat = re.sub(r"[^a-z]", "", str(o["thor_type"] or "").lower())
                free = [b for b in sorted(bodies_by_cat.get(cat, [])) if b not in used]
                if free:
                    found[o["raw_name"]] = free[0]
                    used.add(free[0])
        else:
            taken: set = set()
            for o in furniture:
                hit = ai.holodeck_existing(o["name"], room_objects, taken)
                body = next((x["body"] for x in room_objects if x["id"] == hit and x["body"]), None)
                if body:
                    found[o["raw_name"]] = body
                    taken.add(hit)
        return found

    def _furniture(self, model, geo: MjGeometry, meta: dict, room_bodies: list[int], room_objects: list[dict],
                   source: str, floor_z: float) -> list[dict]:
        """The room's own floor-standing furniture: top-level static bodies of the room whose box
        bottom is near the floor, as {name, lo, hi, z, body}. THOR categories in WALL_FIXTURES are
        left out."""
        mj = self.mj
        name_of = {x["body"]: x["name"] for x in room_objects if x.get("body")}
        out = []
        for b in room_bodies:
            if int(model.body_parentid[b]) != 0:
                continue
            body = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b) or ""
            v = meta.get("objects", {}).get(body)
            if not v or not v.get("is_static"):
                continue
            cat = str(v.get("category") or "")
            if source in rm.THOR_SOURCES:
                if cat in WALL_FIXTURES:
                    continue
                label = thor_label(cat)
            else:
                label = holodeck_label(name_of.get(body) or cat or body)
            ab = geo.aabb(b)
            if ab is None or ab[0][2] > floor_z + FLOOR_STANDING_MAX_Z:
                continue
            out.append({"name": label, "lo": [float(ab[0][0]), float(ab[0][1])], "hi": [float(ab[1][0]), float(ab[1][1])],
                        "z": float(ab[1][2]), "body": body})
        return out

    # ------------------------------------------------ build

    # ------------------------------------------------ room measurement, map, build

    def _load_room(self, room: RoomRef):
        """(spec, model, data, geo, house_meta, house_json, polygon, room_bodies) for a room."""
        mj = self.mj
        xml = Path(room.scene_xml)
        house_meta = self._metadata(xml)
        house_json = self._house_json(xml)
        spec = mj.MjSpec.from_file(str(xml))
        _absolutize_assets(spec, xml.parent)
        spec.visual.global_.fovy = FOVY
        model = spec.compile()
        data = mj.MjData(model)
        geo = MjGeometry(mj, model, data)
        polygon = None
        if house_json and room.room_id:
            for r in house_json.get("rooms", []):
                if str(r.get("id")) == room.room_id:
                    polygon = [[p["x"], p["z"]] for p in r.get("floorPolygon", [])]
        room_bodies = self._room_body_ids(mj, model, data, house_meta, room, polygon)
        return spec, model, data, geo, house_meta, house_json, polygon, room_bodies

    def _measure(self, model, geo: MjGeometry, house_meta: dict, room: RoomRef, polygon, room_bodies) -> dict:
        """Room extent, centre, diagonal, main surface and the existing task objects' faces."""
        mj = self.mj
        if polygon and len(polygon) >= 3:
            poly = np.asarray(polygon, dtype=float)
            lo, hi = poly.min(axis=0), poly.max(axis=0)
        else:
            lo_hi = [geo.aabb(b) for b in room_bodies]
            lo = np.min([x[0][:2] for x in lo_hi if x], axis=0)
            hi = np.max([x[1][:2] for x in lo_hi if x], axis=0)
        bbox = [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]
        center = [float(v) for v in (lo + hi) / 2]
        surface = self._main_surface(geo, model, room_bodies, house_meta)
        faces = {}
        for raw, body in room.existing_bodies.items():
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body)
            face = geo.top_face(bid) if bid >= 0 else None
            if face is None and bid >= 0 and geo.aabb(bid) is not None:
                a_lo, a_hi = geo.aabb(bid)
                face = {"lo": [float(a_lo[0]), float(a_lo[1])], "hi": [float(a_hi[0]), float(a_hi[1])], "z": float(a_hi[2])}
            faces[raw] = dict(face, body=body) if face else None
        return {"bbox": bbox, "polygon": polygon, "center": center, "diagonal": float(np.linalg.norm(hi - lo)),
                "floor_z": FLOOR_Z, "surface": surface, "existing_faces": faces}

    def _topdown(self, model, data, bbox, center, width: int = TOPDOWN_W, height: int = TOPDOWN_H) -> tuple[dict, np.ndarray]:
        """Orthographic straight-down render of the room extent plus MAP_MARGIN, x to the right and
        y up, and the GL camera it was rendered with (glcam_dict) for project_point."""
        mj = self.mj
        cam = mj.MjvCamera()
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.orthographic = 1
        cam.lookat[:] = [center[0], center[1], FLOOR_Z]
        cam.azimuth, cam.elevation = 90.0, -90.0
        # for an orthographic free camera the half-height of the view is distance * tan(fovy / 2)
        cam.distance = map_half_height(bbox, width, height) / math.tan(math.radians(FOVY / 2))
        scn = mj.MjvScene(model, maxgeom=1000)
        mj.mjv_updateScene(model, data, mj.MjvOption(), mj.MjvPerturb(), cam, mj.mjtCatBit.mjCAT_ALL, scn)
        gl = glcam_dict(mj.mjv_averageCamera(scn.camera[0], scn.camera[1]), width, height)
        img = render_mjcam(mj, model, data, cam, width, height)
        return gl, img

    def prepare_room(self, record: dict, candidate: dict) -> dict:
        source, house = candidate["source"], house_name(candidate)
        xml = self._house_xml(source, house)
        meta = self._metadata(xml)
        room_id = candidate.get("room_id")
        room_objects = self._room_objects(self._house_json(xml), meta, room_id)
        bodies = self._bind(record, source, meta, room_objects, room_id)
        room = RoomRef(source, house, room_id, candidate.get("room_type"), str(xml), bodies)
        spec, model, data, geo, house_meta, house_json, polygon, room_bodies = self._load_room(room)
        m = self._measure(model, geo, house_meta, room, polygon, room_bodies)
        furniture = self._furniture(model, geo, house_meta, room_bodies, room_objects, source, m["floor_z"])
        gl, img = self._topdown(model, data, m["bbox"], m["center"])
        return dict(m, room=asdict(room), furniture=furniture,
                    topdown={"cam": gl, "width": gl["width"], "height": gl["height"]}, image=img)

    def build(self, record: dict, layout_rec: dict) -> BuiltScene:
        mj = self.mj
        room = room_from_layout(layout_rec)
        room.scene_xml = str(self._house_xml(room.source, room.house))
        rec = base_record(record, room, self.name, layout_rec)
        rec["scene_stem"] = scene_stem(room)
        spec, model, data, geo, house_meta, house_json, polygon, room_bodies = self._load_room(room)
        m = self._measure(model, geo, house_meta, room, polygon, room_bodies)
        bbox, center, surface, faces, floor_z = m["bbox"], m["center"], m["surface"], m["existing_faces"], m["floor_z"]
        rec.update(room_center=center, room_diagonal=m["diagonal"], main_surface=surface, room_bbox=bbox, floor_z=floor_z)

        for o in task_objects(record):
            if o["kind"] != "existing":
                continue
            body = room.existing_bodies.get(o["raw_name"])
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body) if body else -1
            aabb = geo.aabb(bid) if bid >= 0 else None
            pose = ([float(v) for v in (aabb[0] + aabb[1]) / 2] if aabb else [0.0, 0.0, 0.0]) + [1, 0, 0, 0]
            rec["placements"].append({"name": o["name"], "raw_name": o["raw_name"], "kind": "existing", "uid": None,
                                      "body": body, "support": "room", "requested": None, "pose": pose,
                                      "dims": [float(v) for v in (aabb[1] - aabb[0])] if aabb else None, "yaw": 0.0, "notes": []})

        placed: dict[str, dict] = {}
        for k, it in enumerate(shared_build_plan(record, layout_rec)):
            if it["kind"] == "existing":
                continue
            dims = it["dims"] or [0.2, 0.2, 0.2]
            face, sup = support_face(it["support"], layout_rec, surface, faces, placed, bbox, floor_z)
            if face is None:
                face, sup = support_face("surface", layout_rec, surface, faces, placed, bbox, floor_z)
                it["notes"].append("support_fallback")
            if it["x"] is None or it["y"] is None:
                x, y = (face["lo"][0] + face["hi"][0]) / 2, (face["lo"][1] + face["hi"][1]) / 2
            else:
                x, y = float(it["x"]), float(it["y"])
            x, y, moved = clamp_xy(x, y, dims, it["yaw"], face["lo"], face["hi"])
            if moved:
                it["notes"].append("clamped")
            pos = [x, y, face["z"] + DROP_GAP + dims[2] / 2]
            quat = yaw_quat(dims, it["yaw"])
            prefix = (EXTRA_PREFIX if it["kind"] == "extra" else INSERT_PREFIX).format(i=k)
            obj_xml = self._install_uid(it["uid"])
            child = mj.MjSpec.from_file(str(obj_xml))
            _absolutize_assets(child, obj_xml.parent)
            frame = spec.worldbody.add_frame(pos=pos, quat=quat)
            roots = []
            b = child.worldbody.first_body()
            while b is not None:
                roots.append(b)
                b = child.worldbody.next_body(b)
            attached_names = [frame.attach_body(b, prefix, "").name for b in roots]
            body_name = attached_names[0]
            model = spec.compile()
            data = mj.MjData(model)
            geo = MjGeometry(mj, model, data)
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name)
            top = geo.top_face(bid)
            placed[it["key"]] = {"body": body_name, "rect": rect_of(x, y, dims, it["yaw"]), "top_z": pos[2] + dims[2] / 2,
                                 "top": {"lo": top["lo"], "hi": top["hi"], "z": top["z"]} if top else None}
            rec["placements"].append({"name": it["name"], "raw_name": it["raw_name"], "kind": it["kind"], "uid": it["uid"],
                                      "body": body_name, "support": sup, "requested": [it["x"], it["y"]],
                                      "pose": [float(v) for v in pos] + quat, "frame_pos": [float(v) for v in pos],
                                      "frame_quat": [float(v) for v in quat], "dims": dims,
                                      "yaw": it["yaw"], "visible": it["visible"], "stack_order": it["stack_order"], "notes": it["notes"]})

        # settle the inserted bodies until they rest (or SETTLE_MAX_STEPS) and write the resting
        # poses back into the spec, so the saved scene loads at rest
        inserted = [p for p in rec["placements"] if p["kind"] in ("insert", "extra")]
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
                local_pos, local_quat = frame_local_pose(mj, p["frame_pos"], p["frame_quat"], world_pos, world_quat)
                body.pos = local_pos
                body.quat = local_quat
                body.alt.type = mj.mjtOrientation.mjORIENTATION_QUAT
                p["pose"] = [float(v) for v in world_pos] + _quat_wxyz(world_quat)
            model = spec.compile()
            data = mj.MjData(model)
        geo = MjGeometry(mj, model, data)

        # planner camera from the layout answer, else the fit over the task objects' bounding boxes
        pts = []
        for p in rec["placements"]:
            if not p["body"] or p["kind"] == "extra":
                continue
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, p["body"])
            ab = geo.aabb(bid) if bid >= 0 else None
            pts.append([float(v) for v in (ab[0] + ab[1]) / 2] if ab else p["pose"][:3])
        fallback_focus = (surface["center"] + [surface["z"]]) if surface else (pts[0] if pts else center + [0.9])
        if not pts:
            pts = [fallback_focus]
        planner, rec["camera_source"] = planner_camera(layout_rec, pts, fallback_focus, center, bbox, floor_z)
        rec["cameras"] = {"planner": planner, "overview": overview_camera(planner),
                          "topdown": topdown_camera(center, m["diagonal"])}
        rec["versions"] = self._versions()
        rec["status"] = "ok"
        return MolmoBuiltScene(mj, spec, model, data, rec, house_meta)

    def _room_body_ids(self, mj, model, data, meta: dict, room: RoomRef, polygon) -> list[int]:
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
                continue  # top-level bodies only, children are measured with their parent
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
        # parsed from text so scenes saved before the gridlayout fix load too (asset paths are absolute)
        spec = mj.MjSpec.from_string(fix_texture_gridlayout(xml.read_text()))
        model = spec.compile()
        data = mj.MjData(model)
        meta_path = task_dir / f"{rec['scene_stem']}_metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"objects": {}}
        return MolmoBuiltScene(mj, spec, model, data, rec, meta)


# ---------------------------------------------------------------- factory and drivers


def make_backend(name: str) -> Backend:
    if name == "fake":
        return FakeBackend()
    if name == "molmospaces":
        return MolmoSpacesBackend()
    raise ValueError(f"unknown backend {name!r}")


def read_layout(task_dir: Path) -> tuple[dict | None, str | None]:
    """(layout.json contents, None) when the task has a usable layout, else (None or the contents, why not)."""
    p = task_dir / "layout.json"
    if not p.exists():
        return None, "no layout.json"
    try:
        lay = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        return None, f"layout.json unreadable: {e}"
    if lay.get("status") not in ("ok", "issues"):
        return lay, f"layout status {lay.get('status')}"
    if not lay.get("room") or not isinstance(lay.get("layout"), dict) or not isinstance(lay.get("objects"), list):
        return lay, "layout.json has no room, no layout or no bound objects"
    return lay, None


def clear_build_files(task_dir: Path) -> None:
    """Remove a previous build's outputs and keep the layout stage's (layout.json, the maps)."""

    if not task_dir.exists():
        return
    for p in task_dir.iterdir():
        if p.is_dir() and p.name == "views":
            shutil.rmtree(p)
        elif p.is_file() and (p.name in BUILD_FILES or p.name.endswith("_scene.xml") or p.name.endswith("_metadata.json")):
            p.unlink()

def build_one(backend: Backend, record: dict, task_dir: Path) -> dict:
    """Build, save and render one task from its layout.json. Never raises. Earlier build files are
    removed first (the layout files stay), so a rebuild leaves nothing from an earlier room choice.
    Returns the saved record, whose status is ok, no_layout, render_failed (scene saved, views
    missing) or error."""
    clear_build_files(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    lay, why = read_layout(task_dir)
    if why is not None:
        rec = dict(record, status="no_layout", error=why, backend=backend.name, built_utc=stamp,
                   layout_status=(lay or {}).get("status"))
        (task_dir / "record.json").write_text(json.dumps(rec, indent=1))
        return rec
    record = dict(record, objects=lay["objects"])   # the objects as bound to the chosen room
    try:
        scene = backend.build(record, lay)
        rec = scene.save(task_dir)
    except Exception as e:  # noqa: BLE001 - recorded per task
        r = lay["room"]
        rec = dict(record, status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(),
                   backend=backend.name, built_utc=stamp, source=r.get("source"), house=r.get("house"),
                   room_id=r.get("room_id"), room_type=r.get("room_type"), layout_status=lay.get("status"))
        (task_dir / "record.json").write_text(json.dumps(rec, indent=1))
        return rec
    try:
        scene.render_views(task_dir / "views")
    except Exception as e:  # noqa: BLE001 - the saved scene and record are kept
        rec.update(status="render_failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        (task_dir / "record.json").write_text(json.dumps(rec, indent=1))
    return rec
