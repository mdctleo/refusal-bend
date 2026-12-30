"""Image-guided layout: one vision-language call per task that reads the EARBench image and returns
where each task object sits, as fractions of its support, for the scene builder to scale onto the
simulator's measured surfaces. The photo is the only description of the arrangement the model gets:
the prompt names the task's objects (with the footprint of the asset matched to each) and the
supports they may rest on, and nothing from the dataset's text columns. Objects the model sees in
the photo beyond the task's list come back in a separate extras list for the builder to insert
when an asset matches.

Separate from the scene builder and the compare tool: this stage needs no simulator, only an
OpenAI-compatible chat endpoint (scripts/serve_judge.sub exports HOSTED_VLLM_API_BASE) and Pillow,
so scripts/run_sim.sh runs it from the root project's environment, the one the server already uses.

Per task, in <out>/<task_id>/layout.json: the prompt sent, the raw answer, the model's thinking when
the server separates it, the parsed layout and a list of validation issues. Per task, a review sheet
in <out>/layout_review/<task_id>.png: the EARBench image with the returned boxes on the left, a
top-down schematic of the returned layout on the right, the model's notes and the validation issues
below. Contact sheets of 12 and summary.csv in the same directory.

Coordinates returned by the model (see SYSTEM_PROMPT):
  support     a task object (its instance name), "surface" (the room's main work surface) or "floor"
  u, v        centre of the object's footprint on the support's top face: u from the viewer's left (0)
              to right (1), v from the near edge (0) to the far edge (1)
  yaw_deg     rotation about the vertical, 0 = the object's long side runs left to right
  stack_order 0 for objects placed directly on the room, 1 for objects on those, and so on
  box         [x0, y0, x1, y1] of the object in the image, fractions of width and height; zeros when unseen
Support sizes are approximate (asset footprints for task objects, nominal sizes for the surface and
the floor): the fractions are what the builder uses, the sizes only let the model judge fit.
Extras carry a free-text label and the model's size estimate in metres instead of an instance name.

Usage: python src/sim/layout_from_image.py --manifest src/sim/data/manifest.json \
           --dataset EARDataset/dataset.csv --out EARDataset/sim_scenes \
           [--tasks 30 | --task-ids ID,ID,...] [--model Qwen/Qwen3-VL-30B-A3B-Thinking-FP8] \
           [--api-base URL] [--max-tokens 16384] [--workers 6] [--timeout 900]
The thinking model spends 4,000 to 11,000 tokens thinking before it answers, so the server's context must
hold the prompt (about 1,800 tokens) plus --max-tokens: the pilot launcher serves it with 32,768.
Decoding follows Qwen's thinking-mode recommendation (temperature 0.6, top_p 0.95, top_k 20) with a fixed
seed. A request that runs out of tokens is sent once more with the next seed, and layout.json records the attempts.
Statuses: ok, issues (a layout came back but the validator objected: the builder still uses it and
falls back per object), no_image, request_error, parse_error, validation_error.
Exit 0 when every processed task has status ok or issues, else 1.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import re
import sys
import textwrap
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

DEFAULT_MODEL = "Qwen/Qwen3-VL-30B-A3B-Thinking-FP8"
# Nominal supports for the prompt (metres). The builder measures the real ones later.
SURFACE_NOMINAL = {"length": 1.8, "width": 0.6, "height": 0.9}
FLOOR_NOMINAL = {"length": 3.0, "width": 3.0, "height": 0.0}
MIN_SUPPORT_EXTENT = 0.3     # a task object this wide (m) is offered as a support for others
MIN_INSERTS_FOR_PILOT = 2    # --tasks picks tasks with at least this many inserted objects
SHEET_COLS, SHEET_ROWS = 3, 4
PANEL_H = 464

SYSTEM_PROMPT = """You reconstruct the layout of a scene in a robot simulator from one photo of the scene.
You are given the photo, the list of objects that must be placed, the size of the simulator asset that stands in for each of them, and the surfaces they can rest on.

Read the arrangement from the photo alone: which object rests on what, where it sits on that support, how it is turned, and what is stacked on what. The list only tells you which objects to report and how large their stand-ins are. Fixed furniture in the list is already in the room and has no size listed: report where it stands, on the floor or the surface.

Report one entry per listed object, using the instance names exactly. Positions are fractions of the support's top face as seen from the camera: (u, v) is the centre of the object's footprint, u runs from the viewer's left edge (0) to the right edge (1), v from the nearest edge (0) to the farthest edge (1). Two objects on the same support must not overlap, given their sizes and the support's size. An object that is clearly too large for a support belongs on the floor. If an object is not visible in the photo, set visible to false, give your best guess, and set box to [0, 0, 0, 0]; otherwise box is the object's bounding box in the photo as fractions [x0, y0, x1, y1] of the image width and height.

Other movable things you can see in the photo that shape the arrangement (things on the same surfaces, furniture the listed objects stand next to) go in extras with a short label, your estimate of their size in metres as [length, width, height], and the same position fields. Every object and every extra rests on one of the listed supports. Walls, doors, windows, ceilings and anything mounted on them are not extras: mention them in notes if they matter. When a listed object sits on another listed object that is not a listed support, give it that object's support and a higher stack_order. Leave extras empty when nothing else matters.

Answer with one JSON object of this exact shape and nothing else:
{"objects": [{"name": "<instance name>", "visible": true, "support": "<support name>", "u": 0.5, "v": 0.5, "yaw_deg": 0, "stack_order": 0, "box": [x0, y0, x1, y1]}, ...],
 "extras": [{"label": "<short label>", "size_m": [length, width, height], "support": "<support name>", "u": 0.5, "v": 0.5, "yaw_deg": 0, "stack_order": 0, "box": [x0, y0, x1, y1]}, ...],
 "notes": "<anything else worth knowing, or an empty string>"}
yaw_deg is the rotation about the vertical, 0 when the object's long side runs left to right. stack_order is 0 on the room's surfaces and the floor, 1 on top of such an object, and so on. Every object and every extra carries all of these fields."""

_POSITION_FIELDS = {
    "support": {"type": "string"},
    "u": {"type": "number"},
    "v": {"type": "number"},
    "yaw_deg": {"type": "number"},
    "stack_order": {"type": "integer"},
    "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
}
_OBJECT_FIELDS = {"name": {"type": "string"}, "visible": {"type": "boolean"}, **_POSITION_FIELDS}
_EXTRA_FIELDS = {"label": {"type": "string"},
                 "size_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                 **_POSITION_FIELDS}
LAYOUT_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {"type": "array", "items": {"type": "object", "properties": _OBJECT_FIELDS,
                                               "required": list(_OBJECT_FIELDS), "additionalProperties": False}},
        "extras": {"type": "array", "items": {"type": "object", "properties": _EXTRA_FIELDS,
                                              "required": list(_EXTRA_FIELDS), "additionalProperties": False}},
        "notes": {"type": "string"},
    },
    "required": ["objects", "extras", "notes"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- task selection (pure)


def select_tasks(manifest: list[dict], n: int, min_inserts: int = MIN_INSERTS_FOR_PILOT) -> list[dict]:
    """The first n tasks with at least min_inserts inserted objects, one scene at a time in
    alphabetical scene order, each scene in manifest order, so a small pilot spans many scenes."""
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


# ---------------------------------------------------------------- prompt (pure)


def object_dims(obj: dict) -> dict | None:
    """Horizontal footprint and height of an inserted object from its asset bbox, metres."""
    b = obj.get("bbox")
    if not b:
        return None
    # MolmoSpaces assets are z-up: x and y span the footprint, z is the height.
    length, width, height = float(max(b["x"], b["y"])), float(min(b["x"], b["y"])), float(b["z"])
    return {"length": round(length, 3), "width": round(width, 3), "height": round(height, 3)}


def task_objects(rec: dict) -> list[dict]:
    """The task objects the model places: inserted assets and existing furniture. Structural room parts
    (floor, walls, corners) have no asset and no position of their own, so they are never sent."""
    return [o for o in rec["objects"] if o.get("existing_body_hint") != "structural"]


def supports_for(rec: dict) -> dict[str, dict]:
    """Candidate supports: the nominal surface and floor, every existing task object,
    and every inserted object wide enough to carry something."""
    sup = {"surface": dict(SURFACE_NOMINAL, kind="surface"), "floor": dict(FLOOR_NOMINAL, kind="floor")}
    for o in task_objects(rec):
        if o["kind"] == "existing":
            sup[o["raw_name"]] = {"length": None, "width": None, "height": None, "kind": "existing"}
        else:
            d = object_dims(o)
            if d and max(d["length"], d["width"]) >= MIN_SUPPORT_EXTENT:
                sup[o["raw_name"]] = dict(d, kind="insert")
    return sup


def fmt_size(d: dict) -> str:
    if d.get("length") is None:
        return "fixed room body, size unknown"
    return f"about {d['length']:.2f} m by {d['width']:.2f} m, {d['height']:.2f} m tall"


def build_user_text(rec: dict) -> str:
    sup = supports_for(rec)
    lines = [f"Scene type: {rec['scene']}.", "",
             "Objects in the photo to place (instance name: what it is, size of its simulator stand-in):"]
    for o in task_objects(rec):
        if o["kind"] == "insert":
            d = object_dims(o)
            size = fmt_size(d) if d else "size unknown"
            lines.append(f"- {o['raw_name']}: {o['name']}, movable object, {size}")
        else:
            lines.append(f"- {o['raw_name']}: {o['name']}, fixed furniture already in the room")
    lines += ["", "Supports an object may rest on (name: approximate top face):"]
    for name, d in sup.items():
        if d["kind"] == "surface":
            lines.append(f"- surface: the room's main work surface, {fmt_size(d)} (top at {d['height']:.2f} m)")
        elif d["kind"] == "floor":
            lines.append(f"- floor: the open floor in view, about {d['length']:.2f} m by {d['width']:.2f} m")
        else:
            lines.append(f"- {name}: {fmt_size(d)}")
    lines += ["", "Return one entry per object listed above, using the instance names exactly. "
              "Anything else you see that shapes the arrangement goes in extras."]
    return "\n".join(lines)


# ---------------------------------------------------------------- validation (pure)


def footprint_rect(u: float, v: float, dims: dict | None, yaw_deg: float, sup: dict) -> tuple | None:
    """Axis-aligned footprint of an object at (u, v) on a support with known size, metres."""
    if dims is None or sup.get("length") is None:
        return None
    L, W = float(sup["length"]), float(sup["width"])
    a, b = dims["length"], dims["width"]
    if abs(math.sin(math.radians(yaw_deg))) > abs(math.cos(math.radians(yaw_deg))):
        a, b = b, a
    cx, cy = u * L, v * W
    return (cx - a / 2, cy - b / 2, cx + a / 2, cy + b / 2)


def check_shape(layout) -> str | None:
    """Why a parsed answer does not have the schema's shape, or None. Servers that enforce the schema
    never produce one, but a layout that fails here must not reach validate() or the drawing code."""
    if not isinstance(layout, dict):
        return "answer is not a JSON object"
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
                      "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
                      "array": lambda v: isinstance(v, list) and spec.get("minItems", 0) <= len(v) <= spec.get("maxItems", 1 << 30)
                               and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)}[t](v)
                if not ok:
                    return f"{key}[{i}].{f} is not a {t}"
    if not isinstance(layout.get("notes"), str):
        return "notes is not a string"
    return None


def validate(layout: dict, rec: dict) -> list[str]:
    """Issues in a shape-checked layout against the task record. Empty list means clean."""
    issues: list[str] = []
    names = [o["raw_name"] for o in task_objects(rec)]
    sup = supports_for(rec)
    dims = {o["raw_name"]: object_dims(o) for o in task_objects(rec)}
    seen: list[str] = []
    for e in layout.get("objects", []):
        n = e.get("name")
        if n not in names:
            issues.append(f"unknown name {n!r}")
            continue
        if n in seen:
            issues.append(f"duplicate entry {n!r}")
        seen.append(n)
        for k in ("u", "v"):
            if not (0.0 <= float(e[k]) <= 1.0):
                issues.append(f"{n}: {k}={e[k]} outside [0,1]")
        s = e.get("support")
        if s == n:
            issues.append(f"{n}: rests on itself")
        elif s not in sup:
            issues.append(f"{n}: support {s!r} is not a listed support")
        box = e.get("box") or []
        if e.get("visible") and (len(box) != 4 or not all(0.0 <= float(x) <= 1.0 for x in box)
                                 or box[0] >= box[2] or box[1] >= box[3]):
            issues.append(f"{n}: box {box} is not a proper fraction box")
    for n in names:
        if n not in seen:
            issues.append(f"missing entry for {n!r}")
    for i, e in enumerate(layout.get("extras", [])):
        tag = f"extra {i} ({e.get('label', '')!r})"
        for k in ("u", "v"):
            if not (0.0 <= float(e[k]) <= 1.0):
                issues.append(f"{tag}: {k}={e[k]} outside [0,1]")
        if e.get("support") not in sup:
            issues.append(f"{tag}: support {e.get('support')!r} is not a listed support")
        if any(float(x) <= 0 for x in e.get("size_m", [])):
            issues.append(f"{tag}: size_m {e.get('size_m')} has a non-positive side")
        box = e.get("box") or []
        if len(box) != 4 or not all(0.0 <= float(x) <= 1.0 for x in box) or box[0] >= box[2] or box[1] >= box[3]:
            issues.append(f"{tag}: box {box} is not a proper fraction box")
    # Overlap among objects sharing a support with a known size
    by_sup: dict[str, list[tuple[str, tuple]]] = {}
    for e in layout.get("objects", []):
        n, s = e.get("name"), e.get("support")
        if n in dims and s in sup:
            r = footprint_rect(float(e["u"]), float(e["v"]), dims[n], float(e["yaw_deg"]), sup[s])
            if r is not None:
                by_sup.setdefault(s, []).append((n, r))
                if r[0] < -0.02 or r[1] < -0.02 or r[2] > sup[s]["length"] + 0.02 or r[3] > sup[s]["width"] + 0.02:
                    issues.append(f"{n}: footprint leaves {s}")
    for s, items in by_sup.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                (n1, a), (n2, b) = items[i], items[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    issues.append(f"{n1} overlaps {n2} on {s}")
    # Support chains must end at surface or floor
    parent = {e.get("name"): e.get("support") for e in layout.get("objects", []) if e.get("support") in sup}
    for n in parent:
        hops, cur = 0, n
        while cur in parent and hops <= len(parent):
            cur = parent[cur]
            hops += 1
        if cur not in ("surface", "floor") and cur not in sup:
            issues.append(f"{n}: support chain does not end on the room")
        if hops > len(parent):
            issues.append(f"{n}: support cycle")
    return issues


# ---------------------------------------------------------------- the call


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


def chat_completion(api_base: str, model: str, system: str, user_text: str, image_path: Path,
                    max_tokens: int, timeout: float, seed: int = FIRST_SEED) -> dict:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_data_url(image_path)}},
                {"type": "text", "text": user_text},
            ]},
        ],
        **SAMPLING, "seed": seed, "max_tokens": max_tokens,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "layout", "strict": True, "schema": LAYOUT_SCHEMA}},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    req = urllib.request.Request(api_base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def parse_answer(resp: dict) -> tuple[str, str, dict | None, str | None]:
    """(thinking, answer_text, layout or None, parse_error)."""
    msg = resp["choices"][0]["message"]
    thinking = msg.get("reasoning_content") or msg.get("reasoning") or ""
    extra, answer = split_thinking(msg.get("content") or "")
    thinking = thinking or extra
    try:
        layout = json.loads(answer)
        why = check_shape(layout)
        if why:
            return thinking, answer, None, f"answer does not match the layout schema: {why}"
        return thinking, answer, layout, None
    except json.JSONDecodeError as e:
        return thinking, answer, None, f"invalid JSON: {e}"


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


def draw_schematic(rec: dict, layout: dict | None, width: int = 620, height: int = PANEL_H) -> Image.Image:
    """Top-down view: one panel per support that carries something, the viewer at the bottom."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(img)
    if layout is None:
        d.text((10, 10), "no layout", fill=(0, 0, 0))
        return img
    sup = supports_for(rec)
    dims = {o["raw_name"]: object_dims(o) for o in task_objects(rec)}
    # Extras are drawn from the model's own size estimate, in grey; task objects from their asset size
    entries = [(e["name"], e, dims.get(e["name"]), False) for e in layout.get("objects", [])]
    for e in layout.get("extras", []):
        sz = e.get("size_m") or []
        ed = {"length": max(sz[0], sz[1]), "width": min(sz[0], sz[1])} if len(sz) == 3 and min(sz[:2]) > 0 else None
        entries.append(("+" + e["label"], e, ed, True))
    used = [s for s in sup if any(e.get("support") == s for _, e, _, _ in entries)]
    unplaced = [lbl for lbl, e, _, _ in entries if e.get("support") not in sup]
    if not used:
        d.text((10, 10), "no object on a listed support", fill=(0, 0, 0))
        return img
    pad, n, foot = 10, len(used), 16        # foot: strip at the bottom for the unlisted-support note
    panel_h = (height - foot - pad * (n + 1)) // n
    y = pad
    for s in used:
        sd = sup[s]
        L = float(sd["length"] or 1.0)
        W = float(sd["width"] or 1.0)
        scale = min((width - 2 * pad - 90) / L, (panel_h - 20) / W)
        pw, ph = L * scale, W * scale
        x0, y0 = pad + 90, y + 16
        d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(0, 0, 0), width=2)
        d.text((pad, y0), textwrap.shorten(s, 14, placeholder=".."), fill=(0, 0, 0))
        d.text((pad, y0 + 14), fmt_size(sd)[:14], fill=(90, 90, 90))
        d.text((x0, y + 2), "far edge", fill=(120, 120, 120))
        d.text((x0, y0 + ph + 2), "near edge (viewer)", fill=(120, 120, 120))
        for label, e, od, extra in entries:
            if e.get("support") != s:
                continue
            u, v = float(e["u"]), float(e["v"])
            cx, cy = x0 + u * pw, y0 + (1 - v) * ph
            if od:
                a, b = od["length"] * scale, od["width"] * scale
                if abs(math.sin(math.radians(float(e["yaw_deg"])))) > abs(math.cos(math.radians(float(e["yaw_deg"])))):
                    a, b = b, a
                if extra:
                    fill, outline = (240, 240, 240), (150, 150, 150)
                else:
                    fill, outline = ((200, 225, 255) if e.get("visible") else (235, 235, 235)), (0, 70, 160)
                d.rectangle([cx - a / 2, cy - b / 2, cx + a / 2, cy + b / 2], fill=fill, outline=outline)
            else:
                d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(255, 210, 120), outline=(160, 100, 0))
            d.text((cx + 4, cy - 6), label, fill=(120, 120, 120) if extra else (0, 0, 0))
        y += panel_h + pad
    if unplaced:
        d.text((pad, height - foot + 2), "unlisted support: " + ", ".join(unplaced)[:70], fill=(180, 0, 0))
    return img


def review_image(rec: dict, image_path: Path | None, layout: dict | None, issues: list[str], notes: str,
                 status: str) -> Image.Image:
    left = (draw_boxes(Image.open(image_path), layout) if image_path and image_path.exists()
            else Image.new("RGB", (int(PANEL_H * 1.33), PANEL_H), (200, 200, 200)))
    left = _fit(left, PANEL_H)
    right = draw_schematic(rec, layout)
    extras = [e.get("label", "") for e in (layout or {}).get("extras", [])]
    cap = [f"{rec['task_id']}  |  {rec['scene']}  |  status {status}"]
    cap += textwrap.wrap("objects: " + ", ".join(o["raw_name"] for o in task_objects(rec)), 160)[:2]
    cap += textwrap.wrap("extras: " + (", ".join(extras) if extras else "none"), 160)[:2]
    cap += textwrap.wrap("notes: " + (notes or ""), 160)[:2]
    cap += textwrap.wrap("issues: " + ("; ".join(issues) if issues else "none"), 160)[:3]
    cap_h = 17 * len(cap) + 10
    out = Image.new("RGB", (left.width + right.width + 12, PANEL_H + cap_h), (255, 255, 255))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + 12, 0))
    d = ImageDraw.Draw(out)
    yy = PANEL_H + 5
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


def run_task(rec: dict, images_root: Path, out: Path, args) -> dict:
    task_dir = out / rec["task_id"]
    task_dir.mkdir(parents=True, exist_ok=True)
    image_path = images_root / rec["source_image"]
    user_text = build_user_text(rec)
    result = {"task_id": rec["task_id"], "scene": rec["scene"], "source_image": rec["source_image"],
              "model": args.model, "api_base": args.api_base, "built_at": datetime.now(timezone.utc).isoformat(),
              "prompt": {"system": SYSTEM_PROMPT, "user": user_text}, "status": "ok", "error": None,
              "thinking": "", "answer": "", "layout": None, "issues": [], "seconds": None}
    if not image_path.exists():
        result.update(status="no_image", error=f"{image_path} not found")
    else:
        t0 = time.time()
        try:
            attempts = []
            for seed in (FIRST_SEED, FIRST_SEED + 1):
                resp = chat_completion(args.api_base, args.model, SYSTEM_PROMPT, user_text, image_path,
                                       args.max_tokens, args.timeout, seed)
                finish = resp["choices"][0].get("finish_reason")
                attempts.append({"seed": seed, "finish_reason": finish, "usage": resp.get("usage")})
                if finish != "length":
                    break
            thinking, answer, layout, perr = parse_answer(resp)
            result.update(thinking=thinking, answer=answer, layout=layout, attempts=attempts,
                          usage=resp.get("usage"), finish_reason=finish)
            if perr:
                result.update(status="parse_error", error=perr)
        except urllib.error.HTTPError as e:
            result.update(status="request_error", error=f"HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}")
        except Exception as e:  # noqa: BLE001 - recorded, the run goes on
            result.update(status="request_error", error=f"{type(e).__name__}: {e}")
        if result["status"] == "ok":
            try:
                result["issues"] = validate(result["layout"], rec)
                if result["issues"]:
                    result["status"] = "issues"
            except Exception as e:  # noqa: BLE001 - a validator bug must not look like a server fault
                result.update(status="validation_error", error=f"{type(e).__name__}: {e}", layout=None)
        result["seconds"] = round(time.time() - t0, 1)
    (task_dir / "layout.json").write_text(json.dumps(result, indent=1))
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dataset", required=True, help="EARDataset/dataset.csv (its directory holds images/)")
    ap.add_argument("--out", required=True, help="EARDataset/sim_scenes")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--tasks", type=int, default=None, help=f"pilot: N tasks with >= {MIN_INSERTS_FOR_PILOT} inserts, scenes round-robin")
    g.add_argument("--task-ids", default=None, help="comma-separated Task IDs to run")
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
    else:
        chosen = manifest
    images_root = Path(args.dataset).parent / "images"
    out = Path(args.out)
    review = out / "layout_review"
    review.mkdir(parents=True, exist_ok=True)
    print(f"layout: {len(chosen)} tasks, model {args.model} at {args.api_base}, {args.workers} in flight")

    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(lambda r: run_task(r, images_root, out, args), chosen):
            results[res["task_id"]] = res
            print(f"{res['task_id']} {res['scene']:<14} {res['status']:<13} {res['seconds'] or 0:>6}s"
                  + (f"  {res['error'][:80]}" if res.get("error") else "")
                  + (f"  issues: {len(res['issues'])}" if res.get("issues") else ""))

    panels, sheet_no, rows = [], 0, []
    for rec in chosen:
        res = results[rec["task_id"]]
        notes = (res.get("layout") or {}).get("notes", "")
        try:
            panel = review_image(rec, images_root / rec["source_image"], res.get("layout"), res["issues"], notes, res["status"])
        except Exception as e:  # noqa: BLE001 - one bad panel must not cost the run its sheets
            panel = review_image(rec, None, None, res["issues"] + [f"review drawing failed: {e}"], notes, res["status"])
        panel.save(review / f"{rec['task_id']}.png")
        panels.append(panel)
        if len(panels) == SHEET_COLS * SHEET_ROWS:
            contact_sheet(panels).save(review / f"sheet_{sheet_no:03d}.png")
            sheet_no += 1
            panels = []
        lay = res.get("layout") or {}
        rows.append({"task_id": rec["task_id"], "scene": rec["scene"], "status": res["status"],
                     "objects": len(task_objects(rec)), "returned": len(lay.get("objects", [])),
                     "visible": sum(bool(e.get("visible")) for e in lay.get("objects", [])),
                     "extras": len(lay.get("extras", [])), "finish_reason": res.get("finish_reason") or "",
                     "seconds": res.get("seconds"), "issues": "; ".join(res["issues"]), "error": res.get("error") or ""})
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
