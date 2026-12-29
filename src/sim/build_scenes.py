"""Build, save and render one simulator scene per manifest task.

For each record of the manifest (in order; the first N with --limit) the backend picks the first
candidate room that provides every `existing` object, inserts the `insert` assets by the task's
spatial relations, settles, saves the scene, and renders the planner, overview and top-down views.
A task directory is always rebuilt and overwritten. A per-task failure is recorded in that task's
record.json (status, error, traceback) and the run continues; the exit code is 1 at the end if any
task did not finish with status ok.

Layout: <out>/<task_id>/{<source>_<house>_scene.xml, <stem>_metadata.json, record.json, views/*.png}

Usage: python src/sim/build_scenes.py --manifest EARDataset/sim_scenes/manifest.json --out EARDataset/sim_scenes \
           [--backend molmospaces|fake] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from scene_builder import build_one, make_backend


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="molmospaces", choices=["molmospaces", "fake"])
    ap.add_argument("--limit", type=int, default=None, help="build only the first N manifest tasks")
    args = ap.parse_args(argv)

    records = json.loads(Path(args.manifest).read_text())
    if args.limit is not None:
        records = records[: args.limit]
    backend = make_backend(args.backend)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    failed = 0
    for i, record in enumerate(records, 1):
        t0 = time.time()
        rec = build_one(backend, record, out / record["task_id"])
        ok = rec.get("status") == "ok"
        failed += 0 if ok else 1
        where = f"{rec.get('house', '?')}" + (f"/{rec['room_id']}" if rec.get("room_id") else "")
        detail = "" if ok else f"  {rec.get('error') or rec.get('missing_existing')}"
        print(f"[{i}/{len(records)}] {record['task_id']} {record['scene']:14s} {rec.get('status'):8s} {where} "
              f"{time.time() - t0:5.1f}s{detail}", flush=True)
    print(f"done: {len(records) - failed} ok, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
