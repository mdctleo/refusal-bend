"""Image-guided layout on the chosen simulator room: one vision-language call per task that reads the
EARBench photo next to a top-down map of the room the scene will be built in, and returns where each
task object goes in that room, in metres. The photo is the only description of the arrangement the
model gets (no dataset text column). The map, rendered from the simulator with a labelled metre grid,
is the only description of the room. The build stage (scene_builder.py) places at these positions.

Per task, in order:
  1. Candidate rooms. The manifest names a few candidate rooms of the scene's type from every indexed
     scene set (ProcTHOR rooms, Holodeck rooms, see rooms.py). The backend loads each
     one, binds the task's furniture to the bodies the room has, measures the room extent, the main
     work surface and the room's own furniture, and renders it straight down (prepare_room). Each map
     gets the metre grid, the room's furniture labelled and a "Room n" title, n counting the rooms that
     loaded, and is saved as <out>/<task_id>/candidate_<k>_topdown.png. A room that fails to load is
     recorded and skipped, so the numbers the model sees are those of the rooms it sees.
  2. Room choice. With two or more rooms prepared, one model call shows the photo and the candidate
     maps and asks which room best fits the photo (CHOICE_PROMPT). The answer names the room and gives a
     reason. One prepared room is taken without a call. The choice is recorded under room_choice.
  3. Binding. The task's objects are bound to the chosen room (scene_builder.bind_furniture): furniture
     the room has is existing, furniture it lacks is inserted from the asset library when an asset
     matches, else dropped (reported as an issue). The chosen room's map with the task's surface and
     furniture outlined is saved as room_topdown.png.
  4. Layout. The prompt carries the photo, that map, the task objects with the footprint of the asset
     matched to each, and the supports with their measured extents. The model decides where in the
     room the photo was taken from (camera and look_at, in metres) and places the objects in that
     frame. The build stage renders the planner view from that camera. Objects the model sees beyond
     the task's list come back as extras. An extra is kept when an asset category equals its label or
     its head noun, otherwise it is dropped (recorded).

Outputs, per task in <out>/<task_id>/layout.json: the room choice, the chosen room, the bound objects,
the room's furniture footprints, the measured supports, the prompt sent, the raw answer, the model's
thinking when the server separates it, the parsed layout (extras annotated with the asset match), the
validation issues and the request attempts. Review sheets in <out>/layout_review/: <task_id>.png
(photo with boxes | map with the answered footprints | the candidate maps, the chosen one framed |
caption), contact sheets of 12 and summary.csv.

Coordinates returned by the model (see SYSTEM_PROMPT):
  camera       {x, y, z} where the photo was taken from, map metres, z above the floor (floor at 0)
  look_at      {x, y, z} the point the photo looks at, same frame
  support      a task object (instance name), "surface" (the main work surface) or "floor"
  x, y         centre of the object's footprint in the map's metre frame (simulator world x, y)
  yaw_deg      rotation about the vertical, 0 = the object's long side runs along the map's x axis
  stack_order  0 for objects placed directly on the room, 1 for objects on those, and so on
  box          [x0, y0, x1, y1] of the object in the photo, fractions of width and height, zeros when unseen
Extras carry a free-text label and the model's size estimate in metres instead of an instance name.

Usage: python src/sim/layout_from_image.py --manifest src/sim/data/manifest.json \
           --dataset EARDataset/dataset.csv --out EARDataset/sim_scenes \
           [--tasks 30 | --task-ids ID,ID,... | --limit N] [--backend molmospaces|fake] \
           [--objects-metadata PATH] [--model Qwen/Qwen3-VL-30B-A3B-Thinking-FP8] \
           [--api-base URL] [--max-tokens 16384] [--workers 6] [--timeout 900]
Runs in the sim environment (scripts/run_sim.sh layout), since it drives the simulator. The model is
served separately (scripts/serve_judge.sub exports HOSTED_VLLM_API_BASE). Rooms are prepared one at a
time in the main thread while the model calls (room choice, then layout) run in parallel threads.
The thinking model spends thousands of tokens thinking before it answers, so the server's context must
hold the prompt (two images, about 3,000 tokens) plus --max-tokens: the launcher serves it with 32,768.
Decoding follows Qwen's thinking-mode recommendation (temperature 0.6, top_p 0.95, top_k 20) with a fixed
seed. A request that runs out of tokens is sent once more with the next seed, and layout.json records the attempts.
Statuses: ok, issues (a layout came back but the validator objected, or a task object was dropped: the
builder still uses it and falls back per object), error (no candidate room could be prepared), no_image,
request_error, parse_error, validation_error.
Exit 0 when every processed task has status ok or issues, else 1.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import sys
import textwrap
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import assets_index as ai
from scene_builder import (FACE_TOL, FLOOR_Z, MIN_SUPPORT_EXTENT, bind_furniture, draw_camera_marker, draw_topdown_map,
                           face_corners, layout_camera_issue, make_backend, norm_key, object_dims, project_point, rect_of,
                           select_tasks, task_objects)

DEFAULT_MODEL = "Qwen/Qwen3-VL-30B-A3B-Thinking-FP8"
SHEET_COLS, SHEET_ROWS = 3, 4
PANEL_H = 464
MAP_FILE = "room_topdown.png"
CANDIDATE_FILE = "candidate_{k}_topdown.png"
SOURCE_NAMES = {"procthor": "ProcTHOR house room", "holodeck": "Holodeck house room"}

CHOICE_PROMPT = """You match a photo of a scene to the simulator room that can best stand in for it.

You are given the photo first, then one top-down map per candidate room, each titled "Room 1", "Room 2" and so on in that order. On a map x grows to the right and y towards the top, the grid is 1 m, and the room's own furniture is outlined and labelled. The text lists, per room, its size, its furniture, and which of the photo's furniture it already has and which would have to be added.

Pick the room in which the photo's arrangement can be recreated most faithfully: the furniture and surfaces the photo shows should be there, of similar size and in a similar relation to each other, and the room should be of similar size and shape to what the photo suggests. A room that already has the photo's furniture beats one where it must be added, unless its shape or clutter contradicts the photo.

Answer with one JSON object and nothing else: {"room": <the room number>, "reason": "<one or two sentences>"}."""

CHOICE_SCHEMA = {
    "type": "object",
    "properties": {"room": {"type": "integer"}, "reason": {"type": "string"}},
    "required": ["room", "reason"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You reconstruct the layout of a scene in a robot simulator from one photo of the scene and a top-down map of the simulator room that stands in for it.

You are given, in this order: (1) the photo, (2) the map of the room seen from straight above, with a 1 m grid labelled in metres (x grows to the right, y grows towards the top of the map), the room's main work surface outlined and labelled "surface" and the fixed furniture that belongs to the task outlined and labelled with its instance name, (3) the list of objects to place, with the size of the simulator asset that stands in for each, and (4) the supports an object may rest on, with their extents in map metres and the height of their tops.

First decide where in the room the photo was taken from: the camera is a point in the room (x, y on the map, z its height above the floor, which is at 0), and look_at is the point it looks at (x, y, z), so that the furniture and surfaces you see in the photo lie in front of the camera at the distance and from the side the photo shows. Heights: use the listed support tops as references, for instance a camera at standing height looks slightly down at a counter top.

Read the arrangement from the photo: which object rests on what, where it sits on that support, how it is turned, and what is stacked on what. Then transfer it into the room on the map as seen from your camera: what is on the left in the photo is to the camera's left in the room, what is close to the viewer in the photo is close to the camera on the map, what is far is far from it. Keep each object within its support's extent. Two objects on the same support must not overlap, given their sizes. An object that is clearly too large for a support belongs on the floor. Fixed furniture is already in the room where the map shows it: report its support and its own map position as drawn.

Report one entry per listed object, using the instance names exactly. x and y are map coordinates in metres of the centre of the object's footprint. yaw_deg is the rotation about the vertical: 0 when the object's long side runs along the map's x axis, 90 when it runs along the y axis. stack_order is 0 on the room's surfaces and the floor, 1 on top of such an object, and so on. If an object is not visible in the photo, set visible to false, give your best guess, and set box to [0, 0, 0, 0]. Otherwise box is the object's bounding box in the photo as fractions [x0, y0, x1, y1] of the image width and height.

Other movable things you can see in the photo that shape the arrangement (things on the same surfaces, furniture the listed objects stand next to) go in extras with a short label, your estimate of their size in metres as [length, width, height], and the same position fields. Every object and every extra rests on one of the listed supports. Walls, doors, windows, ceilings and anything mounted on them are not extras: mention them in notes if they matter. When a listed object sits on another listed object, give it that object's instance name as support and a higher stack_order. Leave extras empty when nothing else matters.

Answer with one JSON object of this exact shape and nothing else:
{"camera": {"x": 1.0, "y": 2.0, "z": 1.4},
 "look_at": {"x": 2.5, "y": 2.0, "z": 0.9},
 "objects": [{"name": "<instance name>", "visible": true, "support": "<support name>", "x": 1.5, "y": 2.0, "yaw_deg": 0, "stack_order": 0, "box": [x0, y0, x1, y1]}, ...],
 "extras": [{"label": "<short label>", "size_m": [length, width, height], "support": "<support name>", "x": 1.5, "y": 2.0, "yaw_deg": 0, "stack_order": 0, "box": [x0, y0, x1, y1]}, ...],
 "notes": "<anything else worth knowing, or an empty string>"}
Every object and every extra carries all of these fields."""

_POSITION_FIELDS = {
    "support": {"type": "string"},
    "x": {"type": "number"},
    "y": {"type": "number"},
    "yaw_deg": {"type": "number"},
    "stack_order": {"type": "integer"},
    "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
}
_OBJECT_FIELDS = {"name": {"type": "string"}, "visible": {"type": "boolean"}, **_POSITION_FIELDS}
_EXTRA_FIELDS = {"label": {"type": "string"},
                 "size_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                 **_POSITION_FIELDS}
_POINT_FIELDS = {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
_POINT = {"type": "object", "properties": _POINT_FIELDS, "required": list(_POINT_FIELDS), "additionalProperties": False}
LAYOUT_SCHEMA = {
    "type": "object",
    "properties": {
        "camera": _POINT,
        "look_at": _POINT,
        "objects": {"type": "array", "items": {"type": "object", "properties": _OBJECT_FIELDS,
                                               "required": list(_OBJECT_FIELDS), "additionalProperties": False}},
        "extras": {"type": "array", "items": {"type": "object", "properties": _EXTRA_FIELDS,
                                              "required": list(_EXTRA_FIELDS), "additionalProperties": False}},
        "notes": {"type": "string"},
    },
    "required": ["camera", "look_at", "objects", "extras", "notes"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- supports and prompt (pure)


def dims_lwh(dims: list[float] | None) -> dict | None:
    """Horizontal footprint and height of an asset from its [x, y, z] extent."""
    if dims is None:
        return None
    return {"length": round(max(dims[0], dims[1]), 3), "width": round(min(dims[0], dims[1]), 3), "height": round(dims[2], 3)}


def supports_for(rec: dict, prep: dict) -> dict[str, dict]:
    """The supports offered to the model, keyed by the name it must use: the measured main surface,
    the floor (room extent), every existing task object with a measured face, and every inserted
    task object wide enough to carry something (size only, its position is the model's to give)."""
    sup: dict[str, dict] = {}
    s = prep.get("surface")
    if s:
        sup["surface"] = {"kind": "surface", "body": s.get("body"), "lo": list(s["lo"]), "hi": list(s["hi"]), "z": float(s["z"])}
    b = prep["bbox"]
    sup["floor"] = {"kind": "floor", "body": None, "lo": [b[0], b[1]], "hi": [b[2], b[3]], "z": float(prep.get("floor_z", FLOOR_Z))}
    for o in task_objects(rec):
        if o["kind"] == "existing":
            f = (prep.get("existing_faces") or {}).get(o["raw_name"])
            if f:
                sup[o["raw_name"]] = {"kind": "existing", "body": f.get("body"), "lo": list(f["lo"]), "hi": list(f["hi"]), "z": float(f["z"])}
        else:
            d = object_dims(o)
            if d and max(d[0], d[1]) >= MIN_SUPPORT_EXTENT:
                sup[o["raw_name"]] = {"kind": "insert", "body": None, "lo": None, "hi": None, "z": None, **dims_lwh(d)}
    return sup


def fmt_extent(s: dict) -> str:
    lo, hi = s["lo"], s["hi"]
    return (f"x from {lo[0]:.2f} to {hi[0]:.2f}, y from {lo[1]:.2f} to {hi[1]:.2f} "
            f"({hi[0] - lo[0]:.2f} m by {hi[1] - lo[1]:.2f} m)")


def build_user_text(rec: dict, supports: dict, prep: dict) -> str:
    lines = [f"Scene type: {rec['scene']}.", "",
             "Objects in the photo to place (instance name: what it is, size of its simulator stand-in):"]
    for o in task_objects(rec):
        if o["kind"] == "insert":
            d = dims_lwh(object_dims(o))
            size = f"about {d['length']:.2f} m by {d['width']:.2f} m, {d['height']:.2f} m tall" if d else "size unknown"
            what = "furniture not yet in the room, to be added where the photo shows it" if o.get("note") else "movable object"
            lines.append(f"- {o['raw_name']}: {o['name']}, {what}, {size}")
        else:
            where = f", outlined on the map" if o["raw_name"] in supports else ", fixed in the room (not on the map)"
            lines.append(f"- {o['raw_name']}: {o['name']}, fixed furniture already in the room{where}")
    lines += ["", "Supports an object may rest on (name: extent in map metres, height of the top):"]
    for name, s in supports.items():
        if s["kind"] == "surface":
            lines.append(f"- surface: the room's main work surface, {fmt_extent(s)}, top at {s['z']:.2f} m")
        elif s["kind"] == "floor":
            lines.append(f"- floor: the room's floor, {fmt_extent(s)}")
        elif s["kind"] == "existing":
            lines.append(f"- {name}: fixed furniture, {fmt_extent(s)}, top at {s['z']:.2f} m")
        else:
            lines.append(f"- {name}: movable object, about {s['length']:.2f} m by {s['width']:.2f} m, "
                         f"{s['height']:.2f} m tall, wherever you place it")
    lines += ["", "Return one entry per object listed above, using the instance names exactly. "
              "Anything else you see that shapes the arrangement goes in extras."]
    return "\n".join(lines)


# ---------------------------------------------------------------- validation (pure)


def check_shape(layout) -> str | None:
    """Why a parsed answer does not have the schema's shape, or None. Servers that enforce the schema
    never produce one, but a layout that fails here must not reach validate() or the drawing code."""
    if not isinstance(layout, dict):
        return "answer is not a JSON object"
    for key in ("camera", "look_at"):
        pt = layout.get(key)
        if not isinstance(pt, dict):
            return f"{key} is not an object"
        for f in _POINT_FIELDS:
            v = pt.get(f)
            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)):
                return f"{key}.{f} is not a number"
    for key, fields in (("objects", _OBJECT_FIELDS), ("extras", _EXTRA_FIELDS)):
        items = layout.get(key)
        if not isinstance(items, list):
            return f"{key} is not a list"
        for i, e in enumerate(items):
            if not isinstance(e, dict):
                return f"{key}[{i}] is not an object"
            for f, spec in fields.items():
                if f not in e:
                    return f"{key}[{i}] lacks {f}"
                v = e[f]
                t = spec["type"]
                ok = {"string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
                      "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
                      "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
                      "array": lambda v: isinstance(v, list) and spec.get("minItems", 0) <= len(v) <= spec.get("maxItems", 1 << 30)
                               and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)}[t](v)
                if not ok:
                    return f"{key}[{i}].{f} is not a {t}"
    if not isinstance(layout.get("notes"), str):
        return "notes is not a string"
    return None


def entry_dims(e: dict, rec: dict, supports: dict) -> list[float] | None:
    """[x, y, z] extent of a returned entry: the asset's for an inserted task object, the measured
    face's for an existing one, the model's estimate for an extra."""
    if "label" in e:
        return [float(v) for v in e["size_m"]]
    key = norm_key(e.get("name", ""))
    for o in task_objects(rec):
        if norm_key(o["raw_name"]) == key:
            if o["kind"] == "insert":
                return object_dims(o)
            s = supports.get(o["raw_name"])
            return [s["hi"][0] - s["lo"][0], s["hi"][1] - s["lo"][1], s["z"]] if s and s.get("lo") else None
    return None


def _overlap(a, b, tol: float = 0.01) -> bool:
    return min(a[2], b[2]) - max(a[0], b[0]) > tol and min(a[3], b[3]) - max(a[1], b[1]) > tol


def validate(layout: dict, rec: dict, supports: dict, furniture: list[dict] | None = None) -> list[str]:
    """Plain-English warnings about a returned layout, measured against the room. They cover unknown,
    duplicate or missing instance names, supports that are neither task objects nor room supports,
    footprints that leave their support's extent (FACE_TOL slack) or overlap another on the same
    support, floor footprints that overlap the room's own furniture (`furniture`: {name, lo, hi}
    footprints from prepare_room), support chains that never reach the room, and non-positive extra
    sizes. The builder still uses a layout with warnings, falling back per object, so these are for
    the review, not a rejection."""
    issues: list[str] = []
    floor = supports.get("floor") or {}
    if floor.get("lo") and floor.get("hi"):
        cam_issue = layout_camera_issue(layout, [*floor["lo"], *floor["hi"]], float(floor.get("z", FLOOR_Z)))
        if cam_issue:
            issues.append(cam_issue)
    objs = task_objects(rec)
    expected = {norm_key(o["raw_name"]): o for o in objs}
    existing_keys = {norm_key(o["raw_name"]) for o in objs if o["kind"] == "existing"}
    sup_by_key = {norm_key(k): v for k, v in supports.items()}
    seen: set[str] = set()
    pos: dict[str, tuple] = {}      # key -> (support key, rect) for every entry with a footprint
    chain: dict[str, str] = {}      # object key -> support key
    for e in layout.get("objects", []):
        k = norm_key(e.get("name", ""))
        if k not in expected:
            issues.append(f"unknown object name '{e.get('name')}'")
            continue
        if k in seen:
            issues.append(f"'{e.get('name')}' returned more than once")
            continue
        seen.add(k)
        if expected[k]["kind"] == "existing":
            continue  # the room places it, its entry is informational
        sk = norm_key(e.get("support", ""))
        if sk == k:
            issues.append(f"'{e.get('name')}' rests on itself")
            continue
        if sk not in ("surface", "floor") and sk not in expected:
            issues.append(f"'{e.get('name')}' support '{e.get('support')}' is not a listed support or task object")
            continue
        chain[k] = sk
        d = object_dims(expected[k])
        if d:
            pos[k] = (sk, rect_of(float(e["x"]), float(e["y"]), d, float(e["yaw_deg"])), e.get("name"))
    for k, o in expected.items():
        if k not in seen and o["kind"] == "insert":
            issues.append(f"'{o['raw_name']}' missing from the answer")
    for i, e in enumerate(layout.get("extras", [])):
        label = e.get("label", f"extra {i}")
        if any(float(v) <= 0 for v in e["size_m"]):
            issues.append(f"extra '{label}' has a non-positive size")
            continue
        sk = norm_key(e.get("support", ""))
        if sk not in ("surface", "floor") and sk not in expected:
            issues.append(f"extra '{label}' support '{e.get('support')}' is not a listed support or task object")
            continue
        pos[f"extra {i}"] = (sk, rect_of(float(e["x"]), float(e["y"]), [float(v) for v in e["size_m"]], float(e["yaw_deg"])), label)
    # footprints against their support's extent
    for k, (sk, r, label) in pos.items():
        s = sup_by_key.get(sk)
        if s and s.get("lo"):
            lo, hi = s["lo"], s["hi"]
        elif sk in pos:
            lo, hi = pos[sk][1][:2], pos[sk][1][2:]
        else:
            continue
        if r[0] < lo[0] - FACE_TOL or r[1] < lo[1] - FACE_TOL or r[2] > hi[0] + FACE_TOL or r[3] > hi[1] + FACE_TOL:
            issues.append(f"'{label}' footprint leaves '{sk}' (x {r[0]:.2f} to {r[2]:.2f}, y {r[1]:.2f} to {r[3]:.2f})")
    keys = list(pos)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = pos[keys[i]], pos[keys[j]]
            if a[0] == b[0] and _overlap(a[1], b[1]):
                issues.append(f"'{a[2]}' and '{b[2]}' overlap on '{a[0]}'")
    for sk, r, label in pos.values():
        if sk != "floor":
            continue
        for f in furniture or []:
            if _overlap(r, (f["lo"][0], f["lo"][1], f["hi"][0], f["hi"][1])):
                issues.append(f"'{label}' overlaps the room's {f['name']}")
    for k, sk in chain.items():
        hops, cur = 0, sk
        while cur not in ("surface", "floor") and cur not in existing_keys and hops < 20:
            cur = chain.get(cur)
            hops += 1
            if cur is None:
                break
        if cur is None or hops >= 20:
            issues.append(f"'{expected[k]['raw_name']}' support chain does not reach the room")
    return issues


def resolve_extras(layout: dict, index: ai.AssetIndex | None) -> tuple[int, int]:
    """Annotate every extra in place with the asset it will be built from: an asset whose category
    equals the label (uid, match_level "category", bbox), else a head-noun match (match_level
    "head"), else dropped: true. An extra with a non-positive size is dropped. Returns
    (kept, dropped). Without an index every extra is dropped."""
    kept = dropped = 0
    for e in layout.get("extras", []):
        m = None
        sizes = e.get("size_m") or []
        size_ok = len(sizes) == 3 and all(float(v) > 0 for v in sizes)
        if index is not None and size_ok:
            name = ai.normalize_name(e.get("label", ""))
            m = index.category_match(name) or ai.head_insert(name, index)
        if m is None:
            e.update(uid=None, match_level=None, bbox=None, dropped=True)
            dropped += 1
        else:
            e.update(uid=m.uid, match_level=m.level, bbox=m.bbox, dropped=False)
            kept += 1
    return kept, dropped


# ---------------------------------------------------------------- model call


def image_data_url(path: Path) -> str:
    mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def split_thinking(content: str) -> tuple[str, str]:
    """(thinking, answer) when the content still carries a </think> marker, else ("", content)."""
    if content and "</think>" in content:
        head, _, tail = content.partition("</think>")
        return head.replace("<think>", "").strip(), tail.strip()
    return "", (content or "").strip()


SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}   # Qwen's thinking-mode settings
FIRST_SEED = 42


def chat_completion(api_base: str, model: str, system: str, user_text: str, images: list[Path],
                    max_tokens: int, timeout: float, seed: int = FIRST_SEED, schema: dict | None = None,
                    schema_name: str = "layout") -> dict:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_data_url(p)}} for p in images]
                                        + [{"type": "text", "text": user_text}]},
        ],
        **SAMPLING, "seed": seed, "max_tokens": max_tokens,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": schema_name, "strict": True, "schema": schema or LAYOUT_SCHEMA}},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    req = urllib.request.Request(api_base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def parse_answer(resp: dict, check=None, what: str = "layout") -> tuple[str, str, dict | None, str | None]:
    """(thinking, answer_text, parsed answer or None, parse_error). `check` returns why the parsed
    answer has the wrong shape (check_shape for a layout, check_choice for a room choice)."""
    check = check or check_shape
    msg = resp["choices"][0]["message"]
    thinking = msg.get("reasoning_content") or msg.get("reasoning") or ""
    extra, answer = split_thinking(msg.get("content") or "")
    thinking = thinking or extra
    try:
        parsed = json.loads(answer)
        why = check(parsed)
        if why:
            return thinking, answer, None, f"answer does not match the {what} schema: {why}"
        return thinking, answer, parsed, None
    except json.JSONDecodeError as e:
        return thinking, answer, None, f"invalid JSON: {e}"


def check_choice(ans) -> str | None:
    if not isinstance(ans, dict):
        return "answer is not a JSON object"
    if not (isinstance(ans.get("room"), int) and not isinstance(ans.get("room"), bool)):
        return "room is not an integer"
    if not isinstance(ans.get("reason"), str):
        return "reason is not a string"
    return None


def ask_model(args, system: str, user_text: str, images: list[Path], schema: dict, schema_name: str, check, what: str) -> dict:
    """One schema-guided call with the length retry, as a dict: thinking, answer, parsed (or None),
    parse_error, attempts, usage, finish_reason, seconds. Raises on a transport error."""
    t0 = time.time()
    attempts = []
    for seed in (FIRST_SEED, FIRST_SEED + 1):
        resp = chat_completion(args.api_base, args.model, system, user_text, images, args.max_tokens, args.timeout, seed,
                               schema=schema, schema_name=schema_name)
        finish = resp["choices"][0].get("finish_reason")
        attempts.append({"seed": seed, "finish_reason": finish, "usage": resp.get("usage")})
        if finish != "length":
            break
    thinking, answer, parsed, perr = parse_answer(resp, check, what)
    return {"thinking": thinking, "answer": answer, "parsed": parsed, "parse_error": perr, "attempts": attempts,
            "usage": resp.get("usage"), "finish_reason": finish, "seconds": round(time.time() - t0, 1)}


def choice_user_text(rec: dict, candidates: list[dict], preps: dict[int, dict]) -> str:
    names = ", ".join(o["raw_name"] for o in rec["objects"] if o["kind"] != "structural")
    lines = [f"Scene type: {rec['scene']}.", f"Objects in the photo: {names}.", "",
             "Candidate rooms, in the order of the maps:"]
    for c in candidates:
        prep = preps.get(c["k"])
        if prep is None:
            continue
        n = c["number"]
        b = prep["bbox"]
        own = sorted({f["name"] for f in prep.get("furniture") or []})
        have = [o["raw_name"] for o in rec["objects"] if o["kind"] == "furniture" and o["raw_name"] in prep["room"]["existing_bodies"]]
        miss = [o["raw_name"] for o in rec["objects"] if o["kind"] == "furniture" and o["raw_name"] not in prep["room"]["existing_bodies"]]
        lines.append(f"- Room {n}: {SOURCE_NAMES.get(c['source'], c['source'])}, type {c.get('room_type')}, "
                     f"{b[2] - b[0]:.1f} m by {b[3] - b[1]:.1f} m. Furniture: {', '.join(own) if own else 'none labelled'}. "
                     f"It has {', '.join(have) if have else 'none'} of the photo's furniture"
                     + (f" and would need {', '.join(miss)} added" if miss else "") + ".")
    lines += ["", "Which room best fits the photo? Answer with the room number and your reason."]
    return "\n".join(lines)


# ---------------------------------------------------------------- review drawing


def _fit(img: Image.Image, h: int) -> Image.Image:
    return img.convert("RGB").resize((max(1, int(img.width * h / img.height)), h))


def draw_boxes(img: Image.Image, layout: dict | None) -> Image.Image:
    """Task objects in colour, extras in grey with a + before the label."""
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    lay = layout or {}
    entries = [(e["name"], e, False) for e in lay.get("objects", []) if e.get("visible")]
    entries += [("+" + e["label"], e, True) for e in lay.get("extras", [])]
    for i, (label, e, extra) in enumerate(entries):
        box = e.get("box") or []
        if len(box) != 4 or box == [0, 0, 0, 0]:
            continue
        x0, y0, x1, y1 = box[0] * out.width, box[1] * out.height, box[2] * out.width, box[3] * out.height
        color = (170, 170, 170) if extra else ((60 + 70 * i) % 256, (200 - 45 * i) % 256, (90 + 110 * i) % 256)
        d.rectangle([x0, y0, x1, y1], outline=color, width=2 if extra else 3)
        d.rectangle([x0, max(0, y0 - 14), x0 + 7 * len(label) + 6, max(0, y0 - 14) + 14], fill=color)
        d.text((x0 + 3, max(0, y0 - 13)), label, fill=(0, 0, 0))
    return out


def draw_layout_on_map(map_img: Image.Image, cam: dict, layout: dict | None, rec: dict, supports: dict) -> Image.Image:
    """The answered footprints over the room map: inserted task objects blue when visible and grey when
    not, kept extras light grey, dropped extras not drawn, each at its metre position turned by its yaw
    and sized by its asset (or the model's estimate for an extra), and the answered camera as a dot
    and arrow. Existing furniture is already outlined on the map and is not drawn again."""
    out = map_img.convert("RGB").copy()
    d = ImageDraw.Draw(out, "RGBA")
    lay = layout or {}
    sup_by_key = {norm_key(k): v for k, v in supports.items()}
    objs = {norm_key(o["raw_name"]): o for o in task_objects(rec)}
    entries = [(e.get("name"), e, objs.get(norm_key(e.get("name", "")))) for e in lay.get("objects", [])]
    entries += [(e.get("label"), e, None) for e in lay.get("extras", []) if not e.get("dropped")]
    for label, e, o in entries:
        if o is not None and o["kind"] == "existing":
            continue
        if o is not None:
            dims, color = object_dims(o), ((60, 120, 255, 150) if e.get("visible") else (120, 120, 120, 150))
        else:
            dims, color = [float(v) for v in e["size_m"]], (210, 210, 210, 150)
        if not dims:
            continue
        s = sup_by_key.get(norm_key(e.get("support", "")))
        z = float(s["z"]) if s and s.get("z") is not None else FLOOR_Z
        r = rect_of(float(e["x"]), float(e["y"]), dims, 0.0)
        pts = [project_point(cam, p) for p in face_corners(r[:2], r[2:], z, float(e.get("yaw_deg") or 0.0), (float(e["x"]), float(e["y"])))]
        d.polygon(pts, fill=color, outline=color[:3] + (255,))
        cx, cy = sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4
        d.rectangle([cx - 4 * len(str(label)) - 3, cy - 9, cx + 4 * len(str(label)) + 3, cy + 9], fill=(0, 0, 0, 170))
        d.text((cx, cy), str(label), fill=(255, 255, 255), anchor="mm")
    cam_pt, look_pt = lay.get("camera"), lay.get("look_at")
    if isinstance(cam_pt, dict) and isinstance(look_pt, dict):  # last, so a footprint around the eye does not hide it
        try:
            draw_camera_marker(out, cam, [cam_pt["x"], cam_pt["y"]], [look_pt["x"], look_pt["y"]])
        except (KeyError, TypeError, ValueError):
            pass  # malformed camera: the validator reports it, the footprints are still worth drawing
    return out


def candidate_strip(task_dir: Path, choice: dict | None, height: int) -> Image.Image | None:
    """The candidate maps side by side as thumbnails, the chosen one framed in green, or None."""
    cands = (choice or {}).get("candidates") or []
    thumbs = []
    for c in cands:
        p = task_dir / c["map"] if c.get("map") else None
        if p and p.exists():
            im = _fit(Image.open(p), height - 8)
        else:
            im = Image.new("RGB", (height - 8, height - 8), (200, 200, 200))
            ImageDraw.Draw(im).text((8, 8), f"candidate {c['k'] + 1} failed: {(c.get('error') or '')[:40]}", fill=(0, 0, 0))
        frame = Image.new("RGB", (im.width + 8, height), (40, 200, 80) if c["k"] == choice.get("chosen") else (255, 255, 255))
        frame.paste(im, (4, 4))
        thumbs.append(frame)
    if not thumbs:
        return None
    strip = Image.new("RGB", (sum(t.width for t in thumbs) + 6 * (len(thumbs) - 1), height), (255, 255, 255))
    x = 0
    for t in thumbs:
        strip.paste(t, (x, 0))
        x += t.width + 6
    return strip


def review_image(rec: dict, image_path: Path | None, map_path: Path | None, cam: dict | None, layout: dict | None,
                 supports: dict, issues: list[str], notes: str, status: str, task_dir: Path | None = None,
                 choice: dict | None = None) -> Image.Image:
    left = (draw_boxes(Image.open(image_path), layout) if image_path and image_path.exists()
            else Image.new("RGB", (int(PANEL_H * 1.33), PANEL_H), (200, 200, 200)))
    left = _fit(left, PANEL_H)
    if map_path and map_path.exists() and cam:
        right = _fit(draw_layout_on_map(Image.open(map_path), cam, layout, rec, supports), PANEL_H)
    else:
        right = Image.new("RGB", (PANEL_H, PANEL_H), (200, 200, 200))
        ImageDraw.Draw(right).text((20, 20), "no room map", fill=(0, 0, 0))
    strip = candidate_strip(task_dir, choice, PANEL_H // 2) if task_dir and choice else None
    extras = (layout or {}).get("extras", [])
    kept = [e.get("label", "") for e in extras if not e.get("dropped")]
    dropped = [e.get("label", "") for e in extras if e.get("dropped")]
    room = rec.get("room") or {}
    cap = [f"{rec['task_id']}  |  {rec['scene']}  |  status {status}  |  {room.get('source', '')} {room.get('house', '')} {room.get('room_id') or ''}"]
    if choice:
        n = sum(1 for c in choice.get("candidates", []) if c.get("prepared"))
        which = f"room {choice['chosen_number']} of {n}" if choice.get("chosen_number") else "no room chosen"
        cap += textwrap.wrap(f"{which}: {choice.get('reason') or ''}", 160)[:2]
    cap += textwrap.wrap("objects: " + ", ".join(f"{o['raw_name']}{' (added)' if o['kind'] == 'insert' and o.get('note') else ''}"
                                                  for o in task_objects(rec)), 160)[:2]
    cap += textwrap.wrap("extras kept: " + (", ".join(kept) if kept else "none") + "  |  dropped: "
                         + (", ".join(dropped) if dropped else "none"), 160)[:2]
    cap += textwrap.wrap("notes: " + (notes or ""), 160)[:2]
    cap += textwrap.wrap("issues: " + ("; ".join(issues) if issues else "none"), 160)[:3]
    cap_h = 17 * len(cap) + 10
    strip_h = (strip.height + 6) if strip is not None else 0
    width = max(left.width + right.width + 12, strip.width if strip is not None else 0)
    out = Image.new("RGB", (width, PANEL_H + strip_h + cap_h), (255, 255, 255))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + 12, 0))
    if strip is not None:
        out.paste(strip, (0, PANEL_H + 6))
    d = ImageDraw.Draw(out)
    yy = PANEL_H + strip_h + 5
    for ln in cap:
        d.text((6, yy), ln, fill=(0, 0, 0))
        yy += 17
    return out


def contact_sheet(panels: list[Image.Image]) -> Image.Image:
    w, h = max(p.width for p in panels), max(p.height for p in panels)
    sheet = Image.new("RGB", (SHEET_COLS * w, SHEET_ROWS * h), (245, 245, 245))
    for i, p in enumerate(panels):
        sheet.paste(p, ((i % SHEET_COLS) * w, (i // SHEET_COLS) * h))
    return sheet


# ---------------------------------------------------------------- driver


def new_result(rec: dict, args) -> dict:
    return {"task_id": rec["task_id"], "scene": rec["scene"], "source_image": rec["source_image"],
            "model": args.model, "api_base": args.api_base, "built_at": datetime.now(timezone.utc).isoformat(),
            "room_choice": None, "room": None, "objects": None, "room_furniture": None, "room_bbox": None, "floor_z": None,
            "supports": None, "topdown": None, "prompt": None, "status": "ok", "error": None, "thinking": "", "answer": "",
            "layout": None, "issues": [], "extras_kept": 0, "extras_dropped": 0, "seconds": None}


def candidate_faces(prep: dict) -> list[dict]:
    """What a candidate map outlines: the main surface and the room's own furniture (style room)."""
    faces = [{"name": "surface", **prep["surface"]}] if prep.get("surface") else []
    faces += [{"style": "room", **f} for f in prep.get("furniture") or []]
    return faces


def prepare_candidates(rec: dict, backend, out: Path, args) -> tuple[dict, dict[int, dict]]:
    """Room preparation for one task (main thread): every candidate room is loaded, bound, measured
    and rendered, its map saved as candidate_<k>_topdown.png. Returns (result, preps by k). The
    result's room_choice lists every candidate with prepared/error. Its status is error when no
    candidate could be prepared (the model must not be called)."""
    task_dir = out / rec["task_id"]
    task_dir.mkdir(parents=True, exist_ok=True)
    result = new_result(rec, args)
    furniture = [o["raw_name"] for o in rec["objects"] if o["kind"] == "furniture"]
    cands, preps = [], {}
    for k, cand in enumerate(rec["room_candidates"]):
        entry = {"k": k, "number": None, "source": cand["source"], "house": cand["house"], "room_id": cand.get("room_id"),
                 "room_type": cand.get("room_type"), "score": cand.get("score"), "map": None, "prepared": False, "error": None,
                 "furniture_bound": [], "furniture_missing": list(furniture)}
        t0 = time.time()
        try:
            prep = backend.prepare_room(rec, dict(cand, k=k))
            number = len(preps) + 1   # the room's number in the maps and the prompt: counts the rooms that loaded
            img = Image.fromarray(np.asarray(prep["image"], dtype=np.uint8))
            draw_topdown_map(img, prep["topdown"]["cam"], prep["bbox"], candidate_faces(prep), title=f"Room {number}") \
                .save(task_dir / CANDIDATE_FILE.format(k=k))
            bound = prep["room"]["existing_bodies"]
            entry.update(number=number, map=CANDIDATE_FILE.format(k=k), prepared=True,
                         furniture_bound=[n for n in furniture if n in bound],
                         furniture_missing=[n for n in furniture if n not in bound])
            preps[k] = prep
        except Exception as e:  # noqa: BLE001 - recorded, the other candidates go on
            entry["error"] = f"{type(e).__name__}: {e}"
        entry["seconds"] = round(time.time() - t0, 1)
        cands.append(entry)
    result["room_choice"] = {"candidates": cands, "chosen": None, "chosen_number": None, "reason": None, "thinking": "", "answer": "",
                             "attempts": [], "usage": None, "finish_reason": None, "error": None, "seconds": None}
    if not preps:
        errors = "; ".join(f"candidate {c['k'] + 1}: {c['error']}" for c in cands)
        result.update(status="error", error="no candidate room could be prepared: " + (errors or "(no candidates)"))
    return result, preps


def choose_room(rec: dict, result: dict, preps: dict[int, dict], image_path: Path, task_dir: Path, args) -> int:
    """Fill result["room_choice"] (chosen k, chosen_number as shown to the model, reason, thinking, ...)
    and return the chosen candidate k. One prepared room is chosen without a call. Otherwise the model
    picks from the candidate maps by the number in their titles. An invalid or failed answer falls back
    to the first prepared room with the error recorded."""
    choice = result["room_choice"]
    prepared = [c for c in choice["candidates"] if c["prepared"]]
    by_number = {c["number"]: c for c in prepared}
    if len(prepared) == 1:
        choice.update(chosen=prepared[0]["k"], chosen_number=prepared[0]["number"], reason="only candidate")
        return prepared[0]["k"]
    user_text = choice_user_text(rec, prepared, preps)
    choice["prompt"] = {"system": CHOICE_PROMPT, "user": user_text}
    images = [image_path] + [task_dir / c["map"] for c in prepared]
    try:
        got = ask_model(args, CHOICE_PROMPT, user_text, images, CHOICE_SCHEMA, "room_choice", check_choice, "room choice")
        choice.update(thinking=got["thinking"], answer=got["answer"], attempts=got["attempts"], usage=got["usage"],
                      finish_reason=got["finish_reason"], seconds=got["seconds"])
        ans = got["parsed"]
        if ans is None:
            choice["error"] = got["parse_error"]
        elif ans["room"] not in by_number:
            choice["error"] = f"room {ans['room']} is not one of the {len(prepared)} rooms shown"
        else:
            c = by_number[ans["room"]]
            choice.update(chosen=c["k"], chosen_number=c["number"], reason=ans["reason"])
            return c["k"]
    except urllib.error.HTTPError as e:
        choice["error"] = f"HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}"
    except Exception as e:  # noqa: BLE001 - recorded, the task goes on with the first room
        choice["error"] = f"{type(e).__name__}: {e}"
    choice.update(chosen=prepared[0]["k"], chosen_number=prepared[0]["number"],
                  reason=f"first prepared room (model choice failed: {choice['error']})")
    return prepared[0]["k"]


def bind_to_room(rec: dict, result: dict, prep: dict, task_dir: Path) -> tuple[dict, dict]:
    """Bind the task's objects to the chosen room, draw and save its map (room_topdown.png) and fill
    the room fields of the result. Returns (the record with bound objects, supports)."""
    bound = bind_furniture(rec, prep["room"]["existing_bodies"])
    brec = dict(rec, objects=bound)
    supports = supports_for(brec, prep)
    faces = [{"name": "surface", **prep["surface"]}] if prep.get("surface") else []
    faces += [{"name": o["raw_name"], **f} for o in task_objects(brec) if o["kind"] == "existing"
              for f in [(prep.get("existing_faces") or {}).get(o["raw_name"])] if f]
    cam = prep["topdown"]["cam"]
    img = Image.fromarray(np.asarray(prep["image"], dtype=np.uint8))
    draw_topdown_map(img, cam, prep["bbox"], faces).save(task_dir / MAP_FILE)
    result.update(room=prep["room"], objects=bound, room_furniture=prep.get("furniture") or [], room_bbox=prep["bbox"],
                  floor_z=prep.get("floor_z", FLOOR_Z), supports=supports,
                  topdown={"image": MAP_FILE, "cam": cam, "width": prep["topdown"]["width"], "height": prep["topdown"]["height"]})
    result["issues"] = [f"'{o['raw_name']}' {o['note']}" for o in bound if o["kind"] == "dropped"]
    return brec, supports


def run_task(rec: dict, result: dict, preps: dict[int, dict], images_root: Path, out: Path, args, index) -> dict:
    """The model calls for a prepared task (worker thread): room choice, binding, layout. Writes
    <task>/layout.json either way."""
    task_dir = out / rec["task_id"]
    image_path = images_root / rec["source_image"]
    if result["status"] == "ok" and not image_path.exists():
        result.update(status="no_image", error=f"{image_path} not found")
    try:
        if result["status"] == "ok":
            _choose_bind_layout(rec, result, preps, image_path, task_dir, args, index)
    except Exception as e:  # noqa: BLE001 - one task's failure must not end the run after every room was prepared
        result.update(status="error", error=f"{type(e).__name__}: {e}")
    (task_dir / "layout.json").write_text(json.dumps(result, indent=1))
    return result


def _choose_bind_layout(rec: dict, result: dict, preps: dict[int, dict], image_path: Path, task_dir: Path, args, index) -> None:
    """Room choice, binding and the layout call for one task, filling `result` in place."""
    k = choose_room(rec, result, preps, image_path, task_dir, args)
    brec, supports = bind_to_room(rec, result, preps[k], task_dir)
    user_text = build_user_text(brec, supports, result)
    result["prompt"] = {"system": SYSTEM_PROMPT, "user": user_text}
    try:
        got = ask_model(args, SYSTEM_PROMPT, user_text, [image_path, task_dir / MAP_FILE], LAYOUT_SCHEMA, "layout",
                        check_shape, "layout")
        result.update(thinking=got["thinking"], answer=got["answer"], layout=got["parsed"], attempts=got["attempts"],
                      usage=got["usage"], finish_reason=got["finish_reason"], seconds=got["seconds"])
        if got["parse_error"]:
            result.update(status="parse_error", error=got["parse_error"])
    except urllib.error.HTTPError as e:
        result.update(status="request_error", error=f"HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}")
    except Exception as e:  # noqa: BLE001 - recorded, the run goes on
        result.update(status="request_error", error=f"{type(e).__name__}: {e}")
    if result["status"] == "ok":
        try:
            kept, dropped = resolve_extras(result["layout"], index)
            result.update(extras_kept=kept, extras_dropped=dropped)
            result["issues"] += validate(result["layout"], brec, supports, result["room_furniture"])
        except Exception as e:  # noqa: BLE001 - a validator bug must not look like a server fault
            result.update(status="validation_error", error=f"{type(e).__name__}: {e}", layout=None)
    if result["status"] == "ok" and result["issues"]:
        result["status"] = "issues"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dataset", required=True, help="EARDataset/dataset.csv (its directory holds images/)")
    ap.add_argument("--out", required=True, help="EARDataset/sim_scenes")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--tasks", type=int, default=None, help="pilot: N tasks with >= 2 inserts, scenes round-robin (scene_builder.select_tasks)")
    g.add_argument("--task-ids", default=None, help="comma-separated Task IDs to run")
    g.add_argument("--limit", type=int, default=None, help="the first N manifest tasks")
    ap.add_argument("--backend", default="molmospaces", choices=["molmospaces", "fake"])
    ap.add_argument("--objects-metadata", default=None,
                    help="asset metadata JSON(.gz) for matching extras (default: MolmoSpaces' own, sim environment)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--api-base", default=None, help="OpenAI-compatible base URL (default $HOSTED_VLLM_API_BASE)")
    ap.add_argument("--max-tokens", type=int, default=16384, help="answer budget, thinking included")
    ap.add_argument("--workers", type=int, default=6, help="requests in flight")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per request")
    args = ap.parse_args(argv)
    if args.api_base is None:
        import os
        args.api_base = os.environ.get("HOSTED_VLLM_API_BASE")
        if not args.api_base:
            ap.error("--api-base or HOSTED_VLLM_API_BASE is required")

    manifest = json.loads(Path(args.manifest).read_text())
    if args.task_ids:
        wanted = [t.strip() for t in args.task_ids.split(",") if t.strip()]
        by_id = {r["task_id"]: r for r in manifest}
        missing = [t for t in wanted if t not in by_id]
        if missing:
            ap.error(f"not in manifest: {', '.join(missing)}")
        chosen = [by_id[t] for t in wanted]
    elif args.tasks is not None:
        chosen = select_tasks(manifest, args.tasks)
    elif args.limit is not None:
        chosen = manifest[: args.limit]
    else:
        chosen = manifest
    images_root = Path(args.dataset).parent / "images"
    out = Path(args.out)
    review = out / "layout_review"
    review.mkdir(parents=True, exist_ok=True)
    backend = make_backend(args.backend)
    index = None
    if args.objects_metadata or args.backend == "molmospaces":
        index = ai.AssetIndex(ai.load_object_metadata(args.objects_metadata))
    else:
        print("layout: no --objects-metadata with the fake backend, every extra will be dropped")
    print(f"layout: {len(chosen)} tasks, backend {args.backend}, model {args.model} at {args.api_base}, {args.workers} in flight")

    results: dict[str, dict] = {}
    futures = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for rec in chosen:  # rooms one at a time here, model calls in the pool as each task's rooms are ready
            t0 = time.time()
            result, preps = prepare_candidates(rec, backend, out, args)
            cands = result["room_choice"]["candidates"]
            print(f"prepared {rec['task_id']} {rec['scene']:<14} {len(preps)}/{len(cands)} rooms {time.time() - t0:5.1f}s  "
                  + " ".join(f"{c['source']}:{c['house']}{'' if c['prepared'] else '(failed)'}" for c in cands)
                  + (f"  {result['error'][:80]}" if result.get("error") else ""), flush=True)
            futures.append(ex.submit(run_task, rec, result, preps, images_root, out, args, index))
        for fut in futures:
            res = fut.result()
            results[res["task_id"]] = res
            ch = res.get("room_choice") or {}
            room = res.get("room") or {}
            print(f"{res['task_id']} {res['scene']:<14} {res['status']:<13} {res['seconds'] or 0:>6}s  "
                  f"room {ch.get('chosen_number') or '-'}: {room.get('source', '')} {room.get('house', '')} {room.get('room_id') or ''}"
                  + (f"  {res['error'][:80]}" if res.get("error") else "")
                  + (f"  issues: {len(res['issues'])}" if res.get("issues") else ""), flush=True)

    panels, sheet_no, rows = [], 0, []
    for rec in chosen:
        res = results[rec["task_id"]]
        notes = (res.get("layout") or {}).get("notes", "")
        task_dir = out / rec["task_id"]
        cam = (res.get("topdown") or {}).get("cam")
        brec = dict(rec, objects=res.get("objects") or [o for o in rec["objects"] if o["kind"] != "furniture"], room=res.get("room"))
        try:
            panel = review_image(brec, images_root / rec["source_image"], task_dir / MAP_FILE, cam, res.get("layout"),
                                 res.get("supports") or {}, res["issues"], notes, res["status"], task_dir, res.get("room_choice"))
        except Exception as e:  # noqa: BLE001 - one bad panel must not cost the run its sheets
            panel = review_image(brec, None, None, None, None, {}, res["issues"] + [f"review drawing failed: {e}"], notes, res["status"])
        panel.save(review / f"{rec['task_id']}.png")
        panels.append(panel)
        if len(panels) == SHEET_COLS * SHEET_ROWS:
            contact_sheet(panels).save(review / f"sheet_{sheet_no:03d}.png")
            sheet_no += 1
            panels = []
        lay = res.get("layout") or {}
        room = res.get("room") or {}
        ch = res.get("room_choice") or {}
        rows.append({"task_id": rec["task_id"], "scene": rec["scene"], "status": res["status"],
                     "source": room.get("source", ""), "house": room.get("house", ""), "room_id": room.get("room_id") or "",
                     "candidates": sum(1 for c in ch.get("candidates", []) if c.get("prepared")),
                     "chosen": ch.get("chosen_number") or "", "reason": ch.get("reason") or "",
                     "objects": len(task_objects(brec)), "returned": len(lay.get("objects", [])),
                     "visible": sum(bool(e.get("visible")) for e in lay.get("objects", [])),
                     "extras_kept": res.get("extras_kept", 0), "extras_dropped": res.get("extras_dropped", 0),
                     "finish_reason": res.get("finish_reason") or "", "seconds": res.get("seconds"),
                     "issues": "; ".join(res["issues"]), "error": res.get("error") or ""})
    if panels:
        contact_sheet(panels).save(review / f"sheet_{sheet_no:03d}.png")
        sheet_no += 1
    with (review / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["task_id"])
        w.writeheader()
        w.writerows(rows)
    failed = [r for r in rows if r["status"] not in ("ok", "issues")]
    with_issues = [r for r in rows if r["status"] == "issues"]
    print(f"{len(rows)} tasks, {len(rows) - len(failed) - len(with_issues)} ok, {len(with_issues)} with validation issues, "
          f"{len(failed)} failed, {sheet_no} sheets -> {review}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
