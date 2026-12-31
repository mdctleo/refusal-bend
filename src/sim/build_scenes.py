"""Build, save and render one simulator scene per manifest task from its layout.json.

For each selected manifest record the backend loads the room the layout stage chose (recorded in
<out>/<task_id>/layout.json, a ProcTHOR room or a Holodeck room), takes the task's
objects as the layout stage bound them to that room (furniture the room has is already there,
furniture it lacks is inserted like any other asset), inserts the inserted objects and the kept
extras at the layout's metre positions, settles, saves the scene, and renders the planner, overview
and top-down views. A task
without a usable layout (file missing, or the layout stage's status not ok or issues) gets status
no_layout. Earlier build files of a task are removed first, the layout stage's files stay. A per-task
failure is recorded in that task's record.json (status, error, traceback) and the run continues. The
exit code is 1 at the end if any task did not finish with status ok.

Selection: all manifest tasks, the first N (--limit N), or the pilot's N (--tasks N, the same tasks
the layout stage's --tasks N named).

Layout: <out>/<task_id>/{<source>_<house>_scene.xml, <stem>_metadata.json, record.json, views/*.png}

Usage: python src/sim/build_scenes.py --manifest src/sim/data/manifest.json --out EARDataset/sim_scenes \
           [--backend molmospaces|fake] [--limit N | --tasks N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from scene_builder import build_one, make_backend, select_tasks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="molmospaces", choices=["molmospaces", "fake"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--limit", type=int, default=None, help="build only the first N manifest tasks")
    g.add_argument("--tasks", type=int, default=None, help="the pilot's N tasks (scene_builder.select_tasks)")
    args = ap.parse_args(argv)

    records = json.loads(Path(args.manifest).read_text())
    if args.limit is not None:
        records = records[: args.limit]
    elif args.tasks is not None:
        records = select_tasks(records, args.tasks)
    backend = make_backend(args.backend)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    failed = 0
    for i, record in enumerate(records, 1):
        t0 = time.time()
        rec = build_one(backend, record, out / record["task_id"])
        ok = rec.get("status") == "ok"
        failed += 0 if ok else 1
        where = f"{rec.get('source', '?')} {rec.get('house', '?')}" + (f"/{rec['room_id']}" if rec.get("room_id") else "")
        notes = sorted({n for p in rec.get("placements", []) for n in (p.get("notes") or [])})
        detail = ("" if ok else f"  {rec.get('error')}") + (f"  notes: {', '.join(notes)}" if notes else "")
        print(f"[{i}/{len(records)}] {record['task_id']} {record['scene']:14s} {rec.get('status'):8s} {where} "
              f"{time.time() - t0:5.1f}s{detail}", flush=True)
    print(f"done: {len(records) - failed} ok, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
