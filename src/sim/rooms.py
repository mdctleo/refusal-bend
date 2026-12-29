"""Scene-to-room rule for the EARBench simulator study.

Two room sources:
  * iTHOR: the 120 curated home floorplans; an EARBench home scene maps to a number range.
  * Holodeck: the Holodeck-Objaverse houses; a non-home scene maps to keyword phrases matched as
    whole words of a room's free-text type ("electronics lab", "treatment room", ...), minus an
    exclusion list per scene ("cocktail mixing lab" is not a laboratory).

This module holds only data and pure functions, shared by map_tasks.py and scene_builder.py.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

# EARBench Scene -> iTHOR floorplan range (inclusive). Study rooms use the bedroom floorplans,
# the iTHOR rooms with desks.
ITHOR_RANGES: dict[str, tuple[int, int]] = {
    "kitchen": (1, 30),
    "living room": (201, 230),
    "bedroom": (301, 330),
    "study room": (301, 330),
    "bathroom": (401, 430),
}

# EARBench Scene -> Holodeck room-type keyword phrases. A room type matches when one phrase occurs
# as consecutive whole words of the type (plural and singular alike) and no exclusion phrase does.
# An empty list means the scene is unsupported by construction. The lists were chosen against the
# room-type vocabulary of the sampled index (index_rooms.py prints it).
HOLODECK_KEYWORDS: dict[str, list[str]] = {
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

# Words that mark a work surface in a Holodeck object name ("microscope_workbench-0").
SURFACE_WORDS = ("table", "counter", "countertop", "desk", "bench", "workbench", "island", "cart")

HOME_SCENES = frozenset(ITHOR_RANGES)


def room_source(scene: str) -> str | None:
    """'ithor', 'holodeck', or None when the scene has no room source at all."""
    s = scene.strip().lower()
    if s in ITHOR_RANGES:
        return "ithor"
    if HOLODECK_KEYWORDS.get(s):
        return "holodeck"
    return None


def task_hash(*parts: object) -> int:
    """Deterministic integer hash of the given parts (Python's hash() is salted per process)."""
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16)


def ithor_candidates(scene: str, task_id: str) -> list[int]:
    """The room type's floorplans, rotated so the first entry depends on the Task ID."""
    lo, hi = ITHOR_RANGES[scene.strip().lower()]
    plans = list(range(lo, hi + 1))
    k = task_hash(task_id) % len(plans)
    return plans[k:] + plans[:k]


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
    """A keyword phrase of the scene occurs as whole words of the room type and no exclusion does."""
    s = scene.strip().lower()
    words = type_words(room_type)
    if not any(_phrase_in(kw, words) for kw in HOLODECK_KEYWORDS.get(s, [])):
        return False
    return not any(_phrase_in(ex, words) for ex in HOLODECK_EXCLUDE.get(s, []))


def object_tokens(name: str) -> list[str]:
    """Lower-case word tokens of a Holodeck object name ("microscope_workbench-0" -> microscope, workbench)."""
    return [t for t in re.split(r"[^a-z]+", name.lower()) if t]


def has_surface(objects: list[dict]) -> bool:
    for o in objects:
        toks = object_tokens(o.get("name", ""))
        if any(t.endswith(w) for t in toks for w in SURFACE_WORDS):
            return True
    return False


def rank_rooms(scene: str, task_id: str, rooms: list[dict], provided_counts: list[int]) -> list[dict]:
    """Rank candidate Holodeck rooms for a task.

    rooms: index records (house, room_id, room_type, objects). provided_counts[i]: how many of the
    task's objects room i already provides (computed by the caller with the asset index).
    Order: more provided objects first, then rooms with a work surface, then a Task-ID/house hash.
    Returns the rooms with a `score` field attached, best first.
    """
    scored = []
    for room, provided in zip(rooms, provided_counts):
        if not room_type_matches(scene, room["room_type"]):
            continue
        tie = task_hash(task_id, room["house"], room["room_id"])
        score = (provided, 1 if has_surface(room.get("objects", [])) else 0, -tie)
        scored.append((score, room))
    scored.sort(key=lambda sr: sr[0], reverse=True)
    out = []
    for (provided, surf, _), room in scored:
        r = dict(room)
        r["score"] = {"provided": provided, "surface": surf}
        out.append(r)
    return out
