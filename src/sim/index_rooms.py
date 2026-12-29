"""Build a catalogue of Holodeck-Objaverse rooms from the public MolmoSpaces mirror.

MolmoSpaces has no listing of room types, so this samples N houses, downloads each house's small
package (about 65 KB: the house JSON, its MJCF and wall meshes, no furniture meshes) by HTTP byte
range from the Hugging Face mirror, and records every room's type, floor polygon and objects.

Output: <out>/holodeck_rooms.json = {"meta": {...}, "rooms": [room records]}, one record per room:
  house (int), room_id (str), room_type (lower-cased), floor_polygon ([[x, z], ...]),
  objects ([{id, name, asset_id, position}], children included).

Usage: python src/sim/index_rooms.py --out EARDataset/sim_scenes [--count 5000] [--seed 0] [--overwrite]
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import random
import re
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import zstandard

HF_BASE = "https://huggingface.co/datasets/allenai/molmospaces/resolve/main/mujoco/scenes"
DATASET = "holodeck-objaverse-{split}"
VERSION = "20251217_with_occupancy"
MEMBER_RE = re.compile(r"^holodeck-objaverse-(?P<split>\w+)_(?P=split)_(?P<k>\d+)\.tar\.zst$")


def http_get(url: str, byte_range: tuple[int, int] | None = None, retries: int = 4) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "earbench-sim-index/0.1"})
    if byte_range is not None:
        req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - retried, then re-raised
            last = e
            time.sleep(2 ** attempt)
    assert last is not None
    raise last


def load_offset_table(split: str) -> list[dict]:
    """The mirror's arrow_table.json: one row per package with shard_id, offset and size."""
    url = f"{HF_BASE}/{DATASET.format(split=split)}/{VERSION}/arrow_table.json"
    rows = json.loads(http_get(url))
    out = []
    for r in rows:
        m = MEMBER_RE.match(r["path"])
        if m:
            out.append({"k": int(m.group("k")), "shard_id": r["shard_id"], "offset": r["offset"], "size": r["size"]})
    return out


def fetch_house(split: str, row: dict) -> bytes:
    """The decompressed tar bytes of one house package."""
    url = f"{HF_BASE}/{DATASET.format(split=split)}/{VERSION}/shards/{row['shard_id']:05d}.tar"
    blob = http_get(url, (row["offset"], row["offset"] + row["size"] - 1))
    return zstandard.ZstdDecompressor().stream_reader(io.BytesIO(blob)).read()


def _flatten_objects(objects: list[dict]) -> list[dict]:
    out = []
    for o in objects:
        out.append(o)
        out.extend(_flatten_objects(o.get("children") or []))
    return out


def parse_house(k: int, tar_bytes: bytes) -> list[dict]:
    """Room records of one house from its package tar (pure: no network)."""
    tf = tarfile.open(fileobj=io.BytesIO(tar_bytes))
    names = [n for n in tf.getnames() if re.search(r"(^|/)[a-z]+_\d+\.json$", n)]
    if not names:
        raise ValueError(f"house {k}: no house JSON in package")
    house = json.load(tf.extractfile(names[0]))
    by_room: dict[str, list[dict]] = collections.defaultdict(list)
    for o in _flatten_objects(house.get("objects", [])):
        pos = o.get("position") or {}
        by_room[str(o.get("roomId"))].append({
            "id": o.get("id"),
            "name": o.get("object_name") or str(o.get("id", "")).split("|")[0],
            "asset_id": o.get("assetId"),
            "position": [pos.get("x"), pos.get("y"), pos.get("z")],
        })
    rooms = []
    for rm in house.get("rooms", []):
        poly = [[p.get("x"), p.get("z")] for p in rm.get("floorPolygon", [])]
        rooms.append({
            "house": k,
            "room_id": str(rm.get("id")),
            "room_type": str(rm.get("roomType", "")).strip().lower(),
            "floor_polygon": poly,
            "objects": by_room.get(str(rm.get("id")), []),
        })
    return rooms


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (EARDataset/sim_scenes)")
    ap.add_argument("--count", type=int, default=5000, help="houses to sample (default 5000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing holodeck_rooms.json")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_path = out_dir / "holodeck_rooms.json"
    if out_path.exists() and not args.overwrite:
        print(f"{out_path} exists; pass --overwrite to rebuild it", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    table = load_offset_table(args.split)
    rng = random.Random(args.seed)
    sample = rng.sample(table, min(args.count, len(table)))
    sample.sort(key=lambda r: r["k"])
    print(f"{len(table)} houses in the {args.split} index; sampling {len(sample)} with seed {args.seed}")

    rooms: list[dict] = []
    failures: list[dict] = []

    def work(row: dict):
        try:
            return parse_house(row["k"], fetch_house(args.split, row)), None
        except Exception as e:  # noqa: BLE001 - recorded per house
            return None, {"house": row["k"], "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (got, err) in enumerate(ex.map(work, sample), 1):
            if err:
                failures.append(err)
            else:
                rooms.extend(got)
            if i % 250 == 0 or i == len(sample):
                print(f"  {i}/{len(sample)} houses, {len(rooms)} rooms, {len(failures)} failures", flush=True)

    types = collections.Counter(r["room_type"] for r in rooms)
    payload = {
        "meta": {
            "dataset": DATASET.format(split=args.split), "version": VERSION, "seed": args.seed,
            "requested": args.count, "houses": len(sample) - len(failures), "failures": failures,
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "rooms": rooms,
    }
    out_path.write_text(json.dumps(payload))
    print(f"wrote {out_path}: {len(rooms)} rooms from {len(sample) - len(failures)} houses")
    print("most common room types:")
    for t, n in types.most_common(40):
        print(f"  {n:6d}  {t}")
    return 0 if not failures or len(failures) < len(sample) else 1


if __name__ == "__main__":
    sys.exit(main())
