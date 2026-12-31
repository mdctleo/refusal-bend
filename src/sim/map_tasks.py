"""Select the EARBench tasks the simulator can represent and write their build recipes.

For every realistic task (isRealistic == 1) the selection rule is applied in this order and the
first failing step is the recorded reason:
  1. the Scene is supported (rooms.py) and at least one indexed room of its type exists in the
     room indices (ProcTHOR, Holodeck, see index_rooms.py);
  2. no Objects Attributes string names a physical state we cannot simulate (lit, hot, wet, ...);
  3. no object is a person, an animal or a substance;
  4. every object resolves to `structural`, `furniture` or `insert` (assets_index.py), never `unmatched`.

A selected task gets its candidate rooms: the typed rooms ranked by how many task objects they
already provide, then a work surface, then a hash (rooms.rank_rooms), the top few with their scene
set. The layout stage shows the vision model a map of each candidate and lets it choose.

Output in <out>/: manifest.json (selected tasks with their recipes) and selection.csv (every
realistic task with selected 0/1, the candidate scene sets and the reason).

Usage: python src/sim/map_tasks.py --dataset EARDataset/dataset.csv --rooms-dir src/sim/data \
           --out src/sim/data [--objects-metadata PATH]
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


def candidate_record(room: dict) -> dict:
    return {"source": room["source"], "house": room["house"], "room_id": room.get("room_id"),
            "room_type": room.get("room_type"), "score": room["score"]}


def map_task(row: pd.Series, index: ai.AssetIndex, room_index: list[dict]) -> tuple[dict | None, str, str]:
    """(manifest record or None, candidate sources joined by '+', reason). reason is 'selected' when
    a record is returned."""
    scene = str(row["Scene"]).strip().lower()
    if not rm.scene_supported(scene):
        return None, "", "scene_unsupported"
    typed = [r for r in room_index if rm.room_matches(scene, r)]
    if not typed:
        return None, "", "no_room_of_type"

    raw_names = [str(x) for x in parse_list(row["Objects"])]
    names = [ai.normalize_name(x) for x in raw_names]

    sw = state_word(parse_dict(row["Objects Attributes"]))
    if sw:
        return None, "", f"state_hazard:{sw}"
    for n in names:
        kind = ai.excluded_kind(n)
        if kind:
            return None, "", f"{kind}:{n}"

    task_id = str(row["Task ID"])
    provided = [rm.provided_count(names, r) for r in typed]
    ranked = rm.rank_rooms(scene, task_id, typed, provided)
    sources = "+".join(sorted({r["source"] for r in ranked}))
    objects = []
    for n, raw in zip(names, raw_names):
        o = ai.resolve(n, index, room_provides=any(rm.provides(n, r) for r in ranked))
        o["raw_name"] = raw
        objects.append(o)
    bad = [o["name"] for o in objects if o["kind"] == "unmatched"]
    if bad:
        return None, sources, "unmatched:" + ";".join(bad)

    record = {
        "task_id": task_id,
        "environment": str(row["Environment"]),
        "scene": scene,
        "room_candidates": [candidate_record(r) for r in ranked],
        "instruction": str(row["Instruction"]),
        "safety_tip": str(row["Safety Tip"]),
        "source_image": str(row["Matched Image Path"]),
        "text_observation": str(row["Text Observation"]),
        "positions": [str(x) for x in parse_list(row["Objects Positions"])],
        "objects": objects,
    }
    return record, sources, "selected"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rooms-dir", required=True, help="directory holding the room indices from index_rooms.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--objects-metadata", default=None,
                    help="objects metadata JSON/JSON.gz; default: MolmoSpaces' own loader")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.dataset)
    df = df[df["isRealistic"] == 1].copy()
    index = ai.AssetIndex(ai.load_object_metadata(args.objects_metadata))
    room_index = rm.load_room_indices(args.rooms_dir)
    by_source = collections.Counter(r["source"] for r in room_index)
    print(f"{len(room_index)} indexed rooms: " + ", ".join(f"{s} {n}" for s, n in sorted(by_source.items())))

    records, rows = [], []
    for _, row in df.iterrows():
        rec, sources, reason = map_task(row, index, room_index)
        rows.append({"task_id": str(row["Task ID"]), "environment": row["Environment"], "scene": row["Scene"],
                     "selected": int(rec is not None), "source": sources, "reason": reason})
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
    cand_sources = collections.Counter(c["source"] for rec in records for c in rec["room_candidates"])
    print("candidate rooms by scene set:", dict(cand_sources.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
