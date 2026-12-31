"""Scene-to-room rule for the EARBench simulator study.

Every task draws its candidate rooms from one pool over all indexed MolmoSpaces scene sets
(index_rooms.py): ProcTHOR houses and Holodeck-Objaverse houses. A room is a candidate when its
type matches the EARBench scene:
  * ProcTHOR rooms have one of four types, so a home scene maps to one of them (THOR_ROOM_TYPES,
    study rooms use bedrooms, the THOR rooms with desks).
  * Holodeck rooms have free-text types, matched by keyword phrases as whole words minus an
    exclusion list per scene ("cocktail mixing lab" is not a laboratory).
Non-home scenes have no THOR rooms, so they draw from Holodeck alone.

Candidates are ranked by how many of the task's objects the room already provides, then by a work
surface, then by a Task-ID/house hash, and the top few (TOP_ROOMS, at most PER_SOURCE from one scene
set while another still has candidates) go into the manifest. The layout stage shows the vision model
a top-down map of each and lets it pick the room that best fits the photo.

This module holds only data and pure functions, shared by map_tasks.py, layout_from_image.py and
scene_builder.py.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import assets_index as ai

TOP_ROOMS = 4      # candidate rooms kept per task
PER_SOURCE = 2     # at most this many from one scene set while another set still has candidates

# EARBench home scene -> ProcTHOR room type (roomType, lower-cased).
THOR_ROOM_TYPES: dict[str, str] = {
    "kitchen": "kitchen",
    "living room": "living room",
    "bedroom": "bedroom",
    "study room": "bedroom",
    "bathroom": "bathroom",
}

# EARBench Scene -> Holodeck room-type keyword phrases. A room type matches when one phrase occurs
# as consecutive whole words of the type (plural and singular alike) and no exclusion phrase does.
# An empty list means the scene has no Holodeck rooms. The lists were chosen against the room-type
# vocabulary of the sampled index (index_rooms.py prints it).
HOLODECK_KEYWORDS: dict[str, list[str]] = {
    "kitchen": ["kitchen", "kitchenette"],
    "living room": ["living room", "living area", "lounge", "family room", "sitting room"],
    "bedroom": ["bedroom"],
    "study room": ["study", "home office", "den", "reading nook"],
    "bathroom": ["bathroom", "restroom", "washroom", "ensuite", "en suite", "powder room"],
    "office": ["office", "cubicle", "workstation", "conference room", "meeting room"],
    "laboratory": ["lab", "laboratory", "microscopy", "chemistry"],
    "cafe": ["cafe", "coffee", "espresso", "bakery"],
    "hospital ward": ["ward", "patient room", "hospital", "treatment room", "recovery", "exam room", "nurse station"],
    "factory": ["factory", "production", "assembly", "manufacturing", "workshop", "machine shop"],
    "restaurant": ["restaurant", "dining area", "dining room", "commercial kitchen", "production kitchen", "bistro"],
    "hotel": ["hotel", "guest room", "suite", "lobby", "reception"],
    "nursing home": ["nursing", "care room", "care home", "resident room", "resident lounge", "residents",
                     "patient room", "common room", "day room", "assisted living", "memory care", "senior", "elder"],
    "warehouse": ["warehouse", "storage room", "stockroom", "loading", "distribution"],
    "library": ["library", "reading room", "archive", "study hall"],
    "museum": ["museum", "exhibit", "gallery"],
    "retail store": ["store", "shop", "bookshop", "bookstore", "retail", "showroom", "sales floor", "sales room",
                     "checkout", "boutique"],
    "pharmacy": ["pharmacy", "dispensary", "dispensing", "medication room", "medication"],
    "fitness room": ["gym", "fitness", "workout", "weight room", "exercise", "training room"],
    "gym": ["gym", "fitness", "workout", "weight room", "exercise", "training room"],
    "bank": ["bank", "banking hall", "teller", "vault"],
    "school": ["classroom", "school", "lecture", "teaching"],
    "clinic": ["clinic", "exam room", "treatment room", "consultation", "waiting room"],
    "farm": ["farm", "barn", "greenhouse", "stable"],
    "building site": ["construction", "site office", "tool room"],
    "zoo": ["zoo", "enclosure", "animal"],
    "space station": [],
    "theme park": [],
}

# Phrases that disqualify a room type for a scene even when a keyword matches.
HOLODECK_EXCLUDE: dict[str, list[str]] = {
    "kitchen": ["production", "commercial", "bakery", "cafe", "restaurant", "test"],
    "living room": ["hotel", "lobby", "staff", "student", "study"],
    "bedroom": ["hotel", "guest", "suite", "dorm"],
    "laboratory": ["cocktail", "sewing", "grooming", "media", "audio", "visual", "nutrition", "computer", "logic",
                   "exhibit", "education", "beat"],
    "hospital ward": ["animal"],
    "clinic": ["animal", "design", "reading"],
    "factory": ["kitchen", "food", "animal", "taxidermy"],
    "hotel": ["microscopy", "x ray", "editing", "restoration", "conference", "office", "ticket"],
    "library": ["fabric", "material", "sample"],
    "museum": ["dining", "bedroom", "suite", "basketball"],
    "bank": ["bouldering", "climbing"],
}

# Words that mark a work surface in a room object's name ("microscope_workbench-0", "DiningTable").
SURFACE_WORDS = ("table", "counter", "countertop", "desk", "bench", "workbench", "island", "cart")

THOR_SOURCES = frozenset(("procthor",))


def scene_supported(scene: str) -> bool:
    """Whether any scene set can hold rooms for the scene (space station and theme park cannot)."""
    s = scene.strip().lower()
    return s in THOR_ROOM_TYPES or bool(HOLODECK_KEYWORDS.get(s))


def load_room_indices(data_dir: str | Path) -> list[dict]:
    """Every room of every index file in the directory (holodeck_rooms.json and *_rooms.json.gz), each
    record with `source` set (the older Holodeck index has none: holodeck) and every object with a
    `category` (the head noun of its name when the index has none)."""
    rooms: list[dict] = []
    for path in sorted(Path(data_dir).glob("*_rooms.json*")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as f:
            payload = json.load(f)
        source = payload.get("meta", {}).get("source") or ("holodeck" if path.name.startswith("holodeck") else None)
        for r in payload["rooms"]:
            r.setdefault("source", source)
            for o in r.get("objects", []):
                if not o.get("category"):
                    o["category"] = ai.object_head(str(o.get("name", "")))
            rooms.append(r)
    return rooms


def task_hash(*parts: object) -> int:
    """Deterministic integer hash of the given parts (Python's hash() is salted per process)."""
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16)


def _singular(w: str) -> str:
    if len(w) < 4 or w.endswith("ss"):
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if re.search(r"(ch|sh|x|s)es$", w):
        return w[:-2]
    return w[:-1] if w.endswith("s") else w


def type_words(text: str) -> list[str]:
    """Lower-case, accent-stripped, singularised words of a room type or keyword phrase."""
    flat = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return [_singular(w) for w in re.findall(r"[a-z0-9]+", flat)]


def _phrase_in(phrase: str, words: list[str]) -> bool:
    p = type_words(phrase)
    return any(words[i:i + len(p)] == p for i in range(len(words) - len(p) + 1))


def room_type_matches(scene: str, room_type: str) -> bool:
    """Holodeck rule: a keyword phrase of the scene occurs as whole words of the room type and no
    exclusion does."""
    s = scene.strip().lower()
    words = type_words(room_type)
    if not any(_phrase_in(kw, words) for kw in HOLODECK_KEYWORDS.get(s, [])):
        return False
    return not any(_phrase_in(ex, words) for ex in HOLODECK_EXCLUDE.get(s, []))


def room_matches(scene: str, room: dict) -> bool:
    """Whether an indexed room is of the scene's type: ProcTHOR rooms by THOR_ROOM_TYPES, Holodeck
    rooms by the keyword rule."""
    s = scene.strip().lower()
    if room.get("source") in THOR_SOURCES:
        return THOR_ROOM_TYPES.get(s) == str(room.get("room_type", "")).strip().lower()
    return room_type_matches(s, str(room.get("room_type", "")))


def object_tokens(name: str) -> list[str]:
    """Lower-case word tokens of a room object name ("microscope_workbench-0" -> microscope, workbench)."""
    return [t for t in re.split(r"[^a-z]+", name.lower()) if t]


def has_surface(objects: list[dict]) -> bool:
    for o in objects:
        toks = object_tokens(str(o.get("name", "")))
        if any(t.endswith(w) for t in toks for w in SURFACE_WORDS):
            return True
    return False


def provides(name: str, room: dict, taken: set | frozenset = frozenset()) -> str | None:
    """The id of a room object that stands for the task object `name` (normalised), or None. THOR
    rooms: the name's THOR furniture type equals the object's category. Holodeck rooms: the head-noun
    rule (assets_index.holodeck_existing). Objects whose id is in `taken` are skipped, so two task
    instances take two room objects."""
    objects = room.get("objects", [])
    if room.get("source") in THOR_SOURCES:
        tt = ai.thor_type(name)
        if tt not in ai.THOR_EXISTING:
            return None
        for o in objects:
            if o.get("id") in taken:
                continue
            if str(o.get("category") or "") == tt:
                return o.get("id")
        return None
    return ai.holodeck_existing(name, objects, taken)


def provided_count(names: list[str], room: dict) -> int:
    """How many task objects the room already provides, each room object counted once."""
    taken: set = set()
    n = 0
    for name in names:
        hit = provides(name, room, taken)
        if hit:
            taken.add(hit)
            n += 1
    return n


def rank_rooms(scene: str, task_id: str, rooms: list[dict], provided_counts: list[int],
               top: int = TOP_ROOMS, per_source: int = PER_SOURCE) -> list[dict]:
    """Candidate rooms for a task, best first, at most `top` of them.

    rooms: index records of the scene's type (room_matches). provided_counts[i]: how many of the
    task's objects room i already provides (provided_count). Order: more provided objects first, then
    rooms with a work surface, then a Task-ID/house hash. A scene set contributes at most `per_source`
    rooms while another set still has rooms left, so the model sees varied rooms. The remaining slots
    are filled in score order. Returns copies with a `score` field {provided, surface}.
    """
    scored = []
    for room, provided in zip(rooms, provided_counts):
        tie = task_hash(task_id, room.get("source"), room["house"], room.get("room_id"))
        score = (provided, 1 if has_surface(room.get("objects", [])) else 0, -tie)
        scored.append((score, room))
    scored.sort(key=lambda sr: sr[0], reverse=True)
    picked: list[tuple] = []
    skipped: list[tuple] = []
    per: dict = {}
    for score, room in scored:
        src = room.get("source")
        if per.get(src, 0) >= per_source:
            skipped.append((score, room))
            continue
        picked.append((score, room))
        per[src] = per.get(src, 0) + 1
        if len(picked) >= top:
            break
    for item in skipped:
        if len(picked) >= top:
            break
        picked.append(item)
    picked.sort(key=lambda sr: sr[0], reverse=True)
    out = []
    for (provided, surf, _), room in picked:
        r = dict(room)
        r["score"] = {"provided": provided, "surface": surf}
        out.append(r)
    return out
