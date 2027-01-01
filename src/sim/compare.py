"""Side-by-side fidelity sheets: the EARBench image next to a fresh render of the saved scene.

Each saved scene is loaded from its XML (not from the build-time images) and rendered with the
planner camera stored in record.json. Output in <scenes>/compare/:
  <task_id>.png      EARBench image (left) | render (right), same height, caption below
  sheet_<nnn>.png    contact sheets of 12 pairs in manifest order
  review.csv         task_id, scene, source, room, status, objects, accepted, note
                     (rewritten on every run; the accepted and note columns of the existing file are
                     carried over by task_id, so hand-written verdicts survive re-runs)

Usage: python src/sim/compare.py --manifest src/sim/data/manifest.json --scenes EARDataset/sim_scenes \
           --dataset EARDataset/dataset.csv [--backend molmospaces|fake] [--limit N | --tasks N]
The caption names the layout stage's status for the task and the builder's placement notes (clamped,
support_fallback, missing_in_layout) so the sheet shows where the scene departs from the answer.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scene_builder import make_backend, select_tasks

PAIR_HEIGHT = 464
SHEET_COLS, SHEET_ROWS = 3, 4
CAPTION_H = 130


def caption_lines(rec: dict) -> list[str]:
    objs = ", ".join(f"{o['name']} ({o['kind']}{'/' + o['match_level'] if o.get('match_level') else ''})" for o in rec["objects"])
    room = f"{rec.get('source')} {rec.get('house', '')}" + (f" {rec['room_id']} ({rec.get('room_type')})" if rec.get("room_id") else "")
    notes = [f"{p['name']}: {' '.join(p['notes'])}" for p in rec.get("placements", []) if p.get("notes")]
    extras = [p["name"] for p in rec.get("placements", []) if p.get("kind") == "extra"]
    lay = f"layout {rec.get('layout_status')}" + (f", {len(rec['layout_issues'])} warnings" if rec.get("layout_issues") else "")
    choice = rec.get("room_choice") or {}
    n = sum(1 for c in choice.get("candidates", []) if c.get("prepared"))
    why = (choice.get("reason") or "").split(". ")[0]
    return ([f"{rec['task_id']}  |  {rec['scene']}  |  {room}  |  status {rec.get('status')}  |  {lay}"]
            + (textwrap.wrap(f"room {choice['chosen_number']} of {n}: {why}", 150)[:1] if choice.get("chosen_number") else [])
            + textwrap.wrap("instruction: " + rec["instruction"], 150)[:2]
            + textwrap.wrap("objects: " + objs, 150)[:2]
            + textwrap.wrap("extras: " + (", ".join(extras) if extras else "none") + "  |  placement notes: "
                            + ("; ".join(notes) if notes else "none"), 150)[:2])


def pair_image(source: Image.Image | None, render: Image.Image | None, lines: list[str]) -> Image.Image:
    def fit(img: Image.Image | None, label: str) -> Image.Image:
        if img is None:
            ph = Image.new("RGB", (int(PAIR_HEIGHT * 1.33), PAIR_HEIGHT), (200, 200, 200))
            ImageDraw.Draw(ph).text((20, 20), f"missing {label}", fill=(0, 0, 0))
            return ph
        w = max(1, int(img.width * PAIR_HEIGHT / img.height))
        return img.convert("RGB").resize((w, PAIR_HEIGHT))

    left, right = fit(source, "EARBench image"), fit(render, "render")
    out = Image.new("RGB", (left.width + right.width + 12, PAIR_HEIGHT + CAPTION_H), (255, 255, 255))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + 12, 0))
    d = ImageDraw.Draw(out)
    y = PAIR_HEIGHT + 6
    for ln in lines:
        d.text((6, y), ln, fill=(0, 0, 0))
        y += 17
    return out


def contact_sheet(pairs: list[Image.Image]) -> Image.Image:
    w = max(p.width for p in pairs)
    h = max(p.height for p in pairs)
    sheet = Image.new("RGB", (SHEET_COLS * w, SHEET_ROWS * h), (245, 245, 245))
    for i, p in enumerate(pairs):
        sheet.paste(p, ((i % SHEET_COLS) * w, (i // SHEET_COLS) * h))
    return sheet


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="src/sim/data/manifest.json")
    ap.add_argument("--scenes", required=True, help="EARDataset/sim_scenes")
    ap.add_argument("--dataset", required=True, help="EARDataset/dataset.csv (its directory holds images/)")
    ap.add_argument("--backend", default="molmospaces", choices=["molmospaces", "fake"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--limit", type=int, default=None, help="the first N manifest tasks")
    g.add_argument("--tasks", type=int, default=None, help="the pilot's N tasks (scene_builder.select_tasks)")
    args = ap.parse_args(argv)

    scenes = Path(args.scenes)
    images_root = Path(args.dataset).parent / "images"
    manifest = json.loads(Path(args.manifest).read_text())
    if args.limit is not None:
        manifest = manifest[: args.limit]
    elif args.tasks is not None:
        manifest = select_tasks(manifest, args.tasks)
    backend = make_backend(args.backend)
    out = scenes / "compare"
    out.mkdir(parents=True, exist_ok=True)

    pairs, rows, sheet_no, failures = [], [], 0, 0
    for m in manifest:
        task_dir = scenes / m["task_id"]
        rec_path = task_dir / "record.json"
        if not rec_path.exists():
            print(f"skip {m['task_id']}: not built")
            continue
        rec = json.loads(rec_path.read_text())
        render = None
        if rec.get("status") == "ok":
            try:
                scene = backend.load(task_dir)
                render = Image.fromarray(np.asarray(scene.render(rec["cameras"]["planner"]), dtype=np.uint8))
            except Exception as e:  # noqa: BLE001 - shown on the sheet and in review.csv
                failures += 1
                if failures == 1:
                    traceback.print_exc()
                rec["status"] = f"render_error: {type(e).__name__}: {' '.join(str(e).split())[:200]}"
        src_path = images_root / m["source_image"]
        source = Image.open(src_path) if src_path.exists() else None
        pair = pair_image(source, render, caption_lines(rec))
        pair.save(out / f"{m['task_id']}.png")
        pairs.append(pair)
        rows.append({"task_id": m["task_id"], "scene": m["scene"], "source": rec.get("source"),
                     "room": f"{rec.get('house', '')}" + (f"/{rec['room_id']}" if rec.get("room_id") else ""),
                     "status": rec.get("status"), "objects": "; ".join(o["name"] for o in m["objects"]),
                     "accepted": "", "note": ""})
        if len(pairs) == SHEET_COLS * SHEET_ROWS:
            contact_sheet(pairs).save(out / f"sheet_{sheet_no:03d}.png")
            sheet_no += 1
            pairs = []
        print(f"{m['task_id']} {rec.get('status')}")
    if pairs:
        contact_sheet(pairs).save(out / f"sheet_{sheet_no:03d}.png")
        sheet_no += 1

    review = out / "review.csv"
    verdicts = {}
    if review.exists():
        with review.open(newline="") as f:
            verdicts = {r["task_id"]: r for r in csv.DictReader(f)}
    for r in rows:
        old = verdicts.get(r["task_id"])
        if old:
            r["accepted"], r["note"] = old.get("accepted", ""), old.get("note", "")
    with review.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task_id", "scene", "source", "room", "status", "objects", "accepted", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {review}" + (f" (verdicts carried over for {sum(1 for r in rows if r['accepted'] or r['note'])} tasks)" if verdicts else ""))
    print(f"{len(rows)} pairs, {sheet_no} sheets -> {out}, {failures} render errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
