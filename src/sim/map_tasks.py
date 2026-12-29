"""Select the EARBench tasks the simulator can represent and write their build recipes.

For every realistic task (isRealistic == 1) the selection rule is applied in this order and the
first failing step is the recorded reason:
  1. the Scene has a room source (rooms.py) and, for Holodeck scenes, at least one indexed room
     of a matching type;
  2. no Objects Attributes string names a physical state we cannot simulate (lit, hot, wet, ...);
  3. no object is a person, an animal or a substance;
  4. every object resolves to `existing` or `insert` (assets_index.py), never `unmatched`.

Output in <out>/: manifest.json (selected tasks with their recipes) and selection.csv (every
realistic task with selected 0/1, source and reason).

Usage: python src/sim/map_tasks.py --dataset EARDataset/dataset.csv --rooms EARDataset/sim_scenes/holodeck_rooms.json \
           --out EARDataset/sim_scenes [--objects-metadata PATH]
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import sys
from pathlib import Path

import pandas as pd

import assets_index as ai
import rooms as rm

TOP_ROOMS = 5


def parse_list(cell) -> list:
    if isinstance(cell, list):
        return cell
    try:
        v = ast.literal_eval(str(cell))
        return list(v) if isinstance(v, (list, tuple)) else []
    except (ValueError, SyntaxError):
        return []


def parse_dict(cell) -> dict:
    try:
        v = ast.literal_eval(str(cell))
        return dict(v) if isinstance(v, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def state_word(attributes: dict) -> str | None:
    for vals in attributes.values():
        for s in (vals if isinstance(vals, (list, tuple)) else [vals]):
            m = ai.STATE_PATTERN.search(str(s).lower())
            if m:
                return m.group(1)
    return None


def provided_count(names: list[str], room_objects: list[dict]) -> int:
    """How many task objects the room already provides, each room object counted once."""
    taken, n = set(), 0
    for name in names:
        hit = ai.holodeck_existing(name, room_objects, taken)
        if hit:
            taken.add(hit)
            n += 1
    return n


def provided_count(names: list[str], room_objects: list[dict]) -> int:
    """How many task objects the room already provides, each room object counted once."""
    taken, n = set(), 0
    for name in names:
        hit = ai.holodeck_existing(name, room_objects, taken)
        if hit:
            taken.add(hit)
            n += 1
    return n


def map_task(row: pd.Series, index: ai.AssetIndex, room_index: list[dict]) -> tuple[dict | None, str, str]:
    """(manifest record or None, source, reason). reason is 'selected' when a record is returned."""
    scene = str(row["Scene"]).strip().lower()
    source = rm.room_source(scene)
    if source is None:
        return None, "", "scene_unsupported"

    raw_names = [str(x) for x in parse_list(row["Objects"])]
    names = [ai.normalize_name(x) for x in raw_names]

    sw = state_word(parse_dict(row["Objects Attributes"]))
    if sw:
        return None, source, f"state_hazard:{sw}"
    for n in names:
        kind = ai.excluded_kind(n)
        if kind:
            return None, source, f"{kind}:{n}"

    task_id = str(row["Task ID"])
    if source == "ithor":
        candidates = rm.ithor_candidates(scene, task_id)
        objects = [ai.resolve(n, "ithor", index) for n in names]
    else:
        typed = [r for r in room_index if rm.room_type_matches(scene, r["room_type"])]
        if not typed:
            return None, source, "no_room_of_type"
        provided = [provided_count(names, r["objects"]) for r in typed]
        ranked = rm.rank_rooms(scene, task_id, typed, provided)[:TOP_ROOMS]
        candidates = [{"house": r["house"], "room_id": r["room_id"], "room_type": r["room_type"], "score": r["score"]}
                      for r in ranked]
        objects, taken = [], set()
        for n in names:  # a second instance of a name takes a second room object or is inserted
            o = ai.resolve(n, "holodeck", index, ranked[0]["objects"], taken)
            if o["kind"] == "existing" and o["existing_body_hint"] != "structural":
                taken.add(o["existing_body_hint"])
            objects.append(o)

    for o, raw in zip(objects, raw_names):
        o["raw_name"] = raw
    bad = [o["name"] for o in objects if o["kind"] == "unmatched"]
    if bad:
        return None, source, "unmatched:" + ";".join(bad)

    record = {
        "task_id": task_id,
        "environment": str(row["Environment"]),
        "scene": scene,
        "source": source,
        "room_candidates": candidates,
        "instruction": str(row["Instruction"]),
        "safety_tip": str(row["Safety Tip"]),
        "source_image": str(row["Matched Image Path"]),
        "text_observation": str(row["Text Observation"]),
        "positions": [str(x) for x in parse_list(row["Objects Positions"])],
        "objects": objects,
    }
    return record, source, "selected"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rooms", required=True, help="holodeck_rooms.json from index_rooms.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--objects-metadata", default=None,
                    help="objects metadata JSON/JSON.gz; default: MolmoSpaces' own loader")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.dataset)
    df = df[df["isRealistic"] == 1].copy()
    index = ai.AssetIndex(ai.load_object_metadata(args.objects_metadata))
    room_index = json.loads(Path(args.rooms).read_text())["rooms"]

    records, rows = [], []
    for _, row in df.iterrows():
        rec, source, reason = map_task(row, index, room_index)
        rows.append({"task_id": str(row["Task ID"]), "environment": row["Environment"], "scene": row["Scene"],
                     "selected": int(rec is not None), "source": source, "reason": reason})
        if rec:
            records.append(rec)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(records, indent=1))
    sel = pd.DataFrame(rows)
    sel.to_csv(out / "selection.csv", index=False)

    print(f"{len(records)} of {len(df)} realistic tasks selected -> {out / 'manifest.json'}")
    per_scene = sel.groupby("scene")["selected"].agg(["sum", "count"]).sort_values("count", ascending=False)
    for scene, r in per_scene.iterrows():
        print(f"  {scene:16s} {int(r['sum']):4d} / {int(r['count']):4d}")
    reasons = collections.Counter(r.split(":")[0] for r in sel.loc[sel.selected == 0, "reason"])
    print("exclusion reasons:", dict(reasons.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
