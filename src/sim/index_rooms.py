"""Build a room catalogue of one MolmoSpaces scene set from the public mirror.

Two scene sets, one index file each under <out> (src/sim/data, committed):
  holodeck-objaverse  Holodeck houses (Objaverse furniture, free-text room types)   -> holodeck_rooms.json
  procthor-10k        ProcTHOR houses (THOR furniture, rooms typed Kitchen, LivingRoom,
                      Bedroom, Bathroom)                                            -> procthor-10k_rooms.json.gz
(The 120 iTHOR floorplans are on the mirror too but are not used: their furniture is flagged movable
and their kitchen counters and sinks are untyped meshes, and ProcTHOR covers the same room types.)

MolmoSpaces has no listing of room types, so this samples N houses and downloads each house's
package by HTTP byte range from the Hugging Face mirror (about 65 to 100 KB each: the house JSON, its
MJCF, wall meshes and a metadata file, no furniture meshes) and records every room's type, floor
polygon and objects.

Room record: {source, house, room_id, room_type, floor_polygon, objects}
  source         holodeck | procthor
  house          package index (int), "train_<k>" on disk
  room_id        the house JSON room id ("room|2")
  room_type      lower-cased ("living room" for ProcTHOR's LivingRoom)
  floor_polygon  [[x, z], ...] from the house JSON
  objects        [{id, name, category, asset_id, is_static, position}], children included. category is
                 the THOR type from the package metadata (ProcTHOR) or the head noun of the name
                 (Holodeck). is_static comes from the metadata (None when the package has none).

Usage: python src/sim/index_rooms.py --dataset procthor-10k --out src/sim/data [--count 1000] [--seed 0] [--overwrite]
       python src/sim/index_rooms.py --dataset holodeck-objaverse --out src/sim/data [--count 400]
rooms.load_room_indices() reads every index file in the directory.
"""
from __future__ import annotations

import argparse
import collections
import gzip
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

import assets_index as ai

HF_BASE = "https://huggingface.co/datasets/allenai/molmospaces/resolve/main/mujoco/scenes"
VERSION = "20251217_with_occupancy"   # Holodeck house set (recorded in build records as holodeck_house_set)

# One entry per scene set: the mirror directory, the package version, the package-name pattern (group k
# is the house index) and the index file written. Versions as in molmo_spaces_constants (0.2.9).
DATASETS: dict[str, dict] = {
    "holodeck-objaverse": {
        "source": "holodeck", "dir": "holodeck-objaverse-{split}", "version": VERSION,
        "member": r"^holodeck-objaverse-(?P<split>\w+)_(?P=split)_(?P<k>\d+)\.tar\.zst$",
        "file": "holodeck_rooms.json", "default_count": 400,
    },
    "procthor-10k": {
        "source": "procthor", "dir": "procthor-10k-{split}", "version": "20251122_with_occupancy",
        "member": r"^procthor-10k-(?P<split>\w+)_(?P=split)_(?P<k>\d+)\.tar\.zst$",
        "file": "procthor-10k_rooms.json.gz", "default_count": 1000,
    },
}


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


def dataset_dir(dataset: str, split: str) -> str:
    return DATASETS[dataset]["dir"].format(split=split)


def load_offset_table(dataset: str, split: str) -> list[dict]:
    """The mirror's arrow_table.json: one row per package with shard_id, offset and size."""
    d = DATASETS[dataset]
    url = f"{HF_BASE}/{dataset_dir(dataset, split)}/{d['version']}/arrow_table.json"
    rows = json.loads(http_get(url))
    pat = re.compile(d["member"])
    out = []
    for r in rows:
        m = pat.match(r["path"])
        if m:
            out.append({"k": int(m.group("k")), "shard_id": r["shard_id"], "offset": r["offset"], "size": r["size"]})
    return out


def fetch_house(dataset: str, split: str, row: dict) -> bytes:
    """The decompressed tar bytes of one house package."""
    url = f"{HF_BASE}/{dataset_dir(dataset, split)}/{DATASETS[dataset]['version']}/shards/{row['shard_id']:05d}.tar"
    blob = http_get(url, (row["offset"], row["offset"] + row["size"] - 1))
    return zstandard.ZstdDecompressor().stream_reader(io.BytesIO(blob)).read()


def _flatten_objects(objects: list[dict]) -> list[dict]:
    out = []
    for o in objects:
        out.append(o)
        out.extend(_flatten_objects(o.get("children") or []))
    return out


def _metadata_by_object_id(tf: tarfile.TarFile) -> dict[str, dict]:
    """object_id -> {category, is_static, room_id, body} from the package's *_metadata.json, empty when absent."""
    names = [n for n in tf.getnames() if n.endswith("_metadata.json")]
    if not names:
        return {}
    meta = json.load(tf.extractfile(names[0]))
    out: dict[str, dict] = {}
    for body, v in meta.get("objects", {}).items():
        oid = v.get("object_id") or body
        out[str(oid)] = {"category": v.get("category"), "is_static": v.get("is_static"), "room_id": v.get("room_id"), "body": body}
    return out


def parse_house(dataset: str, k: int, tar_bytes: bytes) -> list[dict]:
    """Room records of one house from its package tar (pure: no network)."""
    source = DATASETS[dataset]["source"]
    tf = tarfile.open(fileobj=io.BytesIO(tar_bytes))
    meta = _metadata_by_object_id(tf)
    names = [n for n in tf.getnames() if re.search(r"(^|/)[a-z]+_\d+\.json$", n)]
    if not names:
        raise ValueError(f"house {k}: no house JSON in package")
    house = json.load(tf.extractfile(names[0]))
    # Holodeck objects carry roomId. ProcTHOR objects do not, their room comes from the metadata.
    # Rooms are keyed by the digits of their id ("room|2" and 2 both become "2").
    by_room: dict[str, list[dict]] = collections.defaultdict(list)
    for o in _flatten_objects(house.get("objects", [])):
        pos = o.get("position") or {}
        oid = str(o.get("id", ""))
        name = o.get("object_name") or oid.split("|")[0]
        m = meta.get(oid, {})
        category = m.get("category") if source == "procthor" else ai.object_head(name)
        room = o.get("roomId") if o.get("roomId") is not None else m.get("room_id")
        by_room[_room_key(room)].append({
            "id": o.get("id"), "name": name, "category": category, "asset_id": o.get("assetId"),
            "is_static": m.get("is_static"), "position": [pos.get("x"), pos.get("y"), pos.get("z")],
        })
    rooms = []
    for rm in house.get("rooms", []):
        poly = [[p.get("x"), p.get("z")] for p in rm.get("floorPolygon", [])]
        rooms.append({
            "source": source,
            "house": k,
            "room_id": str(rm.get("id")),
            "room_type": room_type_text(str(rm.get("roomType", ""))),
            "floor_polygon": poly,
            "objects": by_room.get(_room_key(rm.get("id")), []),
        })
    return rooms


def _room_key(room_id) -> str:
    return re.sub(r"\D", "", str(room_id)) if room_id is not None else ""


def room_type_text(raw: str) -> str:
    """'LivingRoom' -> 'living room', 'Kitchen' -> 'kitchen'. Holodeck free text is lower-cased as is."""
    s = raw.strip()
    if re.fullmatch(r"[A-Za-z]+", s) and s != s.lower():
        s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    return s.lower()


def write_index(path: Path, payload: dict) -> None:
    text = json.dumps(payload)
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--out", required=True, help="output directory (src/sim/data, committed)")
    ap.add_argument("--count", type=int, default=None, help="houses to sample (default per dataset)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing index file")
    args = ap.parse_args(argv)

    d = DATASETS[args.dataset]
    out_dir = Path(args.out)
    out_path = out_dir / d["file"]
    if out_path.exists() and not args.overwrite:
        print(f"{out_path} exists; pass --overwrite to rebuild it", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    table = load_offset_table(args.dataset, args.split)
    count = args.count if args.count is not None else d["default_count"]
    if count is None or count >= len(table):
        sample = list(table)
    else:
        sample = random.Random(args.seed).sample(table, count)
    sample.sort(key=lambda r: r["k"])
    print(f"{len(table)} houses in {dataset_dir(args.dataset, args.split)}, indexing {len(sample)} (seed {args.seed})")

    rooms: list[dict] = []
    failures: list[dict] = []

    def work(row: dict):
        try:
            return parse_house(args.dataset, row["k"], fetch_house(args.dataset, args.split, row)), None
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
            "dataset": dataset_dir(args.dataset, args.split), "source": d["source"], "version": d["version"],
            "seed": args.seed, "requested": count, "houses": len(sample) - len(failures), "failures": failures,
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "rooms": rooms,
    }
    write_index(out_path, payload)
    print(f"wrote {out_path}: {len(rooms)} rooms from {len(sample) - len(failures)} houses")
    print("most common room types:")
    for t, n in types.most_common(40):
        print(f"  {n:6d}  {t}")
    return 0 if not failures or len(failures) < len(sample) else 1


if __name__ == "__main__":
    sys.exit(main())
