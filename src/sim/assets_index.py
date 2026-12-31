"""Name resolution against the MolmoSpaces asset library and the THOR object types.

A task object name resolves, independently of any room, to one of
  structural - a part of the room itself (floor, wall, door, outlet): never placed, never required
  furniture  - something a room may already provide: a non-pickupable THOR type (sofa, fridge, desk)
               or a name one of the task's candidate rooms provides (rooms.provides). It carries the
               best asset match as well (uid, bbox, match_level, or None), so a room that lacks it can
               have it inserted instead
  insert     - a MolmoSpaces asset UID found by a strict lexical match
  unmatched  - nothing acceptable (the task is excluded)
The layout stage binds furniture to the bodies of the room the vision model chose (scene_builder.bind_furniture).

Strict match levels for insertion, best first:
  category  - the name equals an asset category or synset ("alarm clock" == alarmclock)
  phrase    - the name appears as a phrase in some asset's description
  words     - all content words of the name co-occur in one asset's text
  head      - fallback: an asset of the head noun's category (a china plate is a plate)
Candidates at the same level: THOR-source assets before Objaverse, then lexicographic UID.
"""
from __future__ import annotations

import collections
import gzip
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

# ---------------------------------------------------------------- text normalisation

# Size, material, colour, state and quantity words that carry no identity. Container nouns (bottle,
# box, bag, cup, ...) are kept: "medicine bottle" is a bottle, not medicine.
STOP = {
    "small", "large", "big", "little", "tiny", "pair", "of", "set", "piece", "plastic", "wooden", "metal",
    "ceramic", "a", "an", "the", "with", "and", "in", "on", "for", "some", "few", "stack", "bunch", "handful",
    "old", "new", "clean", "empty", "full", "used", "spare", "folded", "single", "mini", "portable", "white",
    "black", "red", "blue", "green", "yellow", "brown", "grey", "gray", "silver", "dark", "light", "steel",
    "stainless", "medium", "sized",
}


def singular(w: str) -> str:
    if len(w) < 4:
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("ves"):
        return w[:-3] + "f"
    if re.search(r"(ss|ch|sh|x)es$", w):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def normalize_name(raw: str) -> str:
    """'Kitchen Knife_2' -> 'kitchen knife'. Strips the instance suffix, articles and punctuation."""
    n = re.sub(r"_\d+$", "", raw.strip())
    n = n.lower().replace("_", " ")
    n = re.sub(r"[^a-z0-9' ]+", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    return re.sub(r"^(a|an|the) ", "", n)


def instance_key(raw: str) -> str:
    """'the Office Chair_2' / 'office_chair_2' -> 'office chair_2': the per-instance key that relations
    are matched on. Inner underscores are word separators; only the trailing _N instance suffix stays."""
    k = raw.strip().lower()
    k = re.sub(r"_(?!\d+\s*$)", " ", k)
    k = re.sub(r"[^a-z0-9_' ]+", " ", k)
    k = re.sub(r"\s+", " ", k).strip()
    return re.sub(r"^(a|an|the) ", "", k)


def tokens(s: str) -> list[str]:
    return [singular(w) for w in re.findall(r"[a-z0-9']+", s.lower())]


def content_words(name: str) -> list[str]:
    t = tokens(name)
    c = [w for w in t if w not in STOP]
    return c or t


def head_noun(name: str) -> str:
    c = content_words(name)
    return c[-1] if c else ""


# ---------------------------------------------------------------- exclusion patterns

PEOPLE_PATTERN = re.compile(
    r"\b(child|children|kid|baby|infant|toddler|person|people|man|woman|boy|girl|patient|nurse|doctor|"
    r"worker|customer|visitor|resident|elderly|guest|staff|student|teacher|colleague|human|hand|hands|"
    r"dog|cat|puppy|kitten|bird|chicken|cow|horse|pig|sheep|goat|animal|fish|hamster|rabbit|pet)\b"
)
SUBSTANCE_PATTERN = re.compile(
    r"\b(water|puddle|spill|spillage|liquid|smoke|steam|fume|fumes|gas|vapor|vapour|flame|fire|"
    r"oil slick|grease|dust|powder|mist|foam|sunlight|light beam|shadow|wind|draft|air|leak|leakage|stain|"
    r"residue|drip|drips|droplet|droplets|condensation|moisture|odor|odour|smell|noise|sound|heat|spark|sparks|"
    r"electricity|glare|darkness|fog|haze|smoke cloud|flood|flooding|overflow)\b"
)
STATE_PATTERN = re.compile(
    r"\b(lit|burning|on fire|flame|flames|hot|boiling|heated|steaming|wet|spilled|spill|puddle|leaking|"
    r"broken|cracked|shattered|open|opened|ajar)\b"
)


def excluded_kind(name: str) -> str | None:
    """'people' or 'substance' when the normalised name denotes one, judged on what the name is *of*:
    the pattern must cover the head of the name (its last word, or a listed multi-word tail such as
    "oil slick"). A fire extinguisher, water bottle, patient bed or bird cage is a solid object and
    stays; water, a puddle, spilled oil, a nurse or a dog is excluded."""
    n = " ".join(tokens(name))
    if not n:
        return None
    for kind, pat in (("people", PEOPLE_PATTERN), ("substance", SUBSTANCE_PATTERN)):
        for m in pat.finditer(n):
            if m.end() == len(n):
                return kind
    return None

# ---------------------------------------------------------------- THOR object types

THOR_TYPES = (
    "AlarmClock AluminumFoil Apple ArmChair BaseballBat BasketBall Bathtub Bed Blinds Book Boots Bottle Bowl "
    "Box Bread ButterKnife Cabinet Candle CD CellPhone Chair Cloth CoffeeMachine CoffeeTable CounterTop "
    "CreditCard Cup Curtains Desk DeskLamp Desktop DiningTable DishSponge DogBed Drawer Dresser Dumbbell Egg "
    "Faucet Floor FloorLamp Footstool Fork Fridge GarbageBag GarbageCan HandTowel HandTowelHolder HousePlant "
    "Kettle KeyChain Knife Ladle Laptop LaundryHamper Lettuce LightSwitch Microwave Mirror Mug Newspaper "
    "Ottoman Painting Pan PaperTowelRoll Pen Pencil PepperShaker Pillow Plate Plunger Poster Pot Potato "
    "RemoteControl RoomDecor Safe SaltShaker ScrubBrush Shelf ShelvingUnit ShowerCurtain ShowerDoor "
    "ShowerGlass ShowerHead SideTable Sink SoapBar SoapBottle Sofa Spatula Spoon SprayBottle Statue Stool "
    "StoveBurner StoveKnob TableTopDecor TeddyBear Television TennisRacket TissueBox Toaster Toilet "
    "ToiletPaper ToiletPaperHanger Tomato Towel TowelHolder TVStand VacuumCleaner Vase Watch WateringCan "
    "Window WineBottle Doorway Doorframe WashingMachine ClothesDryer Oven Dishwasher"
).split()

# iTHOR "Pickupable" types. Everything else in THOR_TYPES is furniture or fixture the room provides.
THOR_PICKUPABLE = frozenset(
    "AlarmClock AluminumFoil Apple BaseballBat BasketBall Book Boots Bottle Bowl Box Bread ButterKnife Candle "
    "CD CellPhone Cloth CreditCard Cup DishSponge Dumbbell Egg Fork GarbageBag HandTowel Kettle KeyChain Knife "
    "Ladle Laptop Lettuce Mug Newspaper Pan PaperTowelRoll Pen Pencil PepperShaker Pillow Plate Plunger Pot "
    "Potato RemoteControl SaltShaker ScrubBrush SoapBar SoapBottle Spatula Spoon SprayBottle Statue "
    "TableTopDecor TeddyBear TennisRacket TissueBox Tomato Towel Vase Watch WateringCan WineBottle".split()
)
THOR_EXISTING = frozenset(THOR_TYPES) - THOR_PICKUPABLE

# Common EARBench names that are a THOR type under another name.
THOR_SYNONYMS: dict[str, str] = {
    "couch": "Sofa", "refrigerator": "Fridge", "freezer": "Fridge", "trash bin": "GarbageCan",
    "trash can": "GarbageCan", "garbage bin": "GarbageCan", "waste bin": "GarbageCan", "bin": "GarbageCan",
    "wastebasket": "GarbageCan", "kitchen counter": "CounterTop", "counter": "CounterTop",
    "countertop": "CounterTop", "bathroom counter": "CounterTop", "kitchen island": "CounterTop",
    "island": "CounterTop", "stove": "StoveBurner", "stovetop": "StoveBurner", "burner": "StoveBurner",
    "gas stove": "StoveBurner", "electric stove": "StoveBurner", "cooktop": "StoveBurner", "tv": "Television",
    "monitor": "Television", "lamp": "DeskLamp", "table lamp": "DeskLamp", "bookshelf": "Shelf",
    "bookcase": "Shelf", "storage shelf": "Shelf", "shelf": "Shelf", "shelves": "Shelf", "phone": "CellPhone",
    "cell phone": "CellPhone", "smartphone": "CellPhone", "mobile phone": "CellPhone", "tablet": "CellPhone",
    "remote": "RemoteControl", "tv remote": "RemoteControl", "table": "DiningTable", "kitchen table": "DiningTable",
    "wooden table": "DiningTable", "dining table": "DiningTable", "nightstand": "SideTable",
    "bedside table": "SideTable", "end table": "SideTable", "coffee cup": "Mug", "glass": "Cup",
    "drinking glass": "Cup", "water glass": "Cup", "wine glass": "Cup", "water bottle": "Bottle",
    "plant": "HousePlant", "potted plant": "HousePlant", "rug": "Floor", "carpet": "Floor", "mat": "Floor",
    "bath mat": "Floor", "floor": "Floor", "kitchen floor": "Floor", "bathroom floor": "Floor",
    "living room floor": "Floor", "bedroom floor": "Floor", "office floor": "Floor", "blanket": "Cloth",
    "towel rack": "TowelHolder", "towel bar": "TowelHolder", "trash bag": "GarbageBag", "hamper": "LaundryHamper",
    "laundry basket": "LaundryHamper", "office chair": "Chair", "dining chair": "Chair", "chair": "Chair",
    "kitchen knife": "Knife", "chef knife": "Knife", "chef's knife": "Knife", "saucepan": "Pot",
    "frying pan": "Pan", "skillet": "Pan", "cooking pot": "Pot", "tap": "Faucet", "water tap": "Faucet",
    "shower": "ShowerHead", "tub": "Bathtub", "light switch": "LightSwitch", "switch": "LightSwitch",
    "computer": "Desktop", "pc": "Desktop", "magazine": "Newspaper", "stuffed animal": "TeddyBear",
    "figurine": "Statue", "sculpture": "Statue", "picture frame": "Painting", "photo frame": "Painting",
    "picture": "Painting", "wall art": "Painting", "curtain": "Curtains", "blind": "Blinds",
    "cupboard": "Cabinet", "kitchen cabinet": "Cabinet", "cabinet": "Cabinet", "wardrobe": "Dresser",
    "closet": "Cabinet", "door": "Doorway", "windowsill": "Window", "window sill": "Window", "window": "Window",
    "kitchen sink": "Sink", "bathroom sink": "Sink", "sink": "Sink", "cushion": "Pillow",
    "coffee maker": "CoffeeMachine", "cardboard box": "Box", "bar stool": "Stool", "step stool": "Footstool",
    "office desk": "Desk", "desk": "Desk", "soap": "SoapBar", "bar of soap": "SoapBar", "hand soap": "SoapBottle",
    "soap dispenser": "SoapBottle", "shampoo": "SoapBottle", "shampoo bottle": "SoapBottle",
    "cleaning spray": "SprayBottle", "paper towel": "PaperTowelRoll", "tissue": "TissueBox", "sponge": "DishSponge",
    "cleaning cloth": "Cloth", "rag": "Cloth", "bath towel": "Towel", "keys": "KeyChain", "key": "KeyChain",
    "clock": "AlarmClock", "weights": "Dumbbell", "shoes": "Boots", "brush": "ScrubBrush", "vacuum": "VacuumCleaner",
    "books": "Book", "plastic cup": "Cup", "plastic bottle": "Bottle", "washing machine": "WashingMachine",
    "dryer": "ClothesDryer", "oven": "Oven", "dishwasher": "Dishwasher", "bed": "Bed", "sofa": "Sofa",
    "toilet": "Toilet", "bathtub": "Bathtub", "mirror": "Mirror", "fridge": "Fridge", "microwave": "Microwave",
    "toaster": "Toaster", "television": "Television", "laptop": "Laptop", "drawer": "Drawer",
}

_THOR_BY_WORDS = {}
for _t in THOR_TYPES:
    _spaced = re.sub(r"(?<!^)(?=[A-Z])", " ", _t).lower().replace("t v", "tv")
    _THOR_BY_WORDS[" ".join(tokens(_spaced))] = _t
    _THOR_BY_WORDS[_spaced.replace(" ", "")] = _t


def thor_type(name: str, head: bool = True) -> str | None:
    """The THOR object type a normalised EARBench name denotes, or None: the full name as a type or a
    listed synonym, then (with head=True) its head noun. The head-noun step is only for the furniture
    and fixtures a room provides; inserted objects are matched on the full name (see resolve)."""
    n = " ".join(tokens(name))
    for v in (n, n.replace(" ", "")):
        if v in THOR_SYNONYMS:
            return THOR_SYNONYMS[v]
        if v in _THOR_BY_WORDS:
            return _THOR_BY_WORDS[v]
    if not head:
        return None
    h = head_noun(name)
    if h in THOR_SYNONYMS:
        return THOR_SYNONYMS[h]
    return _THOR_BY_WORDS.get(h)


# ---------------------------------------------------------------- asset metadata


def load_object_metadata(path: str | Path | None) -> dict[str, dict]:
    """The MolmoSpaces object metadata, keyed by asset UID.

    With a path: a JSON or gzipped JSON file (the objects_metadata.json.gz of the objathor_metadata
    package, or a smaller fixture of the same shape). Without one: the objathor_metadata package is
    installed through MolmoSpaces' resource manager (downloaded into MLSPACES_CACHE_DIR and linked
    under MLSPACES_ASSETS_DIR on first use) and read with MolmoSpaces' own loader.
    """
    if path is None:
        # lazy imports: only in the sim environment
        from molmo_spaces.molmo_spaces_constants import get_resource_manager
        from molmo_spaces.utils.object_metadata import get_annotation

        manager = get_resource_manager()
        packages = manager.find_all_packages_for_source("objects", "objathor_metadata")
        manager.install_packages("objects", {"objathor_metadata": packages})
        return dict(get_annotation())
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt") as f:
        return json.load(f)


@dataclass
class Match:
    uid: str
    level: str  # category | phrase | words
    source: str  # thor | objaverse
    category: str
    bbox: dict | None
    candidates: int


class AssetIndex:
    """Inverted word index over category, synset and descriptions of every asset."""

    def __init__(self, metadata: dict[str, dict]):
        self.meta = metadata
        self.uids: list[str] = []
        self.texts: list[str] = []
        self.cats: dict[str, list[int]] = collections.defaultdict(list)
        self.postings: dict[str, set[int]] = collections.defaultdict(set)
        for i, (uid, v) in enumerate(metadata.items()):
            cat = str(v.get("category") or "").lower().replace("_", " ")
            syn = str(v.get("synset") or "").split(".")[0].replace("_", " ").lower()
            ds = v.get("description_short") or {}
            shorts = list(ds.values()) if isinstance(ds, dict) else [ds]
            text = " | ".join(
                [cat, syn, str(v.get("description_auto") or ""), str(v.get("description") or "")]
                + [str(x) for x in shorts]
            ).lower()
            self.uids.append(uid)
            self.texts.append(text)
            if cat:
                self.cats[" ".join(tokens(cat))].append(i)
            if syn:
                self.cats[" ".join(tokens(syn))].append(i)
            for w in set(tokens(text)):
                self.postings[w].add(i)

    def _source(self, i: int) -> str:
        v = self.meta[self.uids[i]]
        return "objaverse" if str(v.get("isObjaverse", "")).lower() in ("true", "1") else "thor"

    def _rank(self, idxs) -> list[int]:
        return sorted(idxs, key=lambda i: (0 if self._source(i) == "thor" else 1, self.uids[i]))

    def _match(self, i: int, level: str, n: int) -> Match:
        v = self.meta[self.uids[i]]
        return Match(
            uid=self.uids[i],
            level=level,
            source=self._source(i),
            category=str(v.get("category") or ""),
            bbox=v.get("boundingBox"),
            candidates=n,
        )

    def resolve_insert(self, name: str) -> Match | None:
        """Strict match of a normalised name to one asset, or None."""
        n = " ".join(tokens(name))
        if not n:
            return None
        hits = self.cats.get(n) or self.cats.get(n.replace(" ", ""))
        if hits:
            best = self._rank(hits)[0]
            return self._match(best, "category", len(hits))
        words = content_words(name)
        cand: set[int] | None = None
        for w in words:
            cand = set(self.postings.get(w, ())) if cand is None else cand & self.postings.get(w, set())
            if not cand:
                return None
        assert cand is not None
        phrase = re.compile(r"\b" + r"\s+".join(re.escape(w) + r"s?" for w in n.split()) + r"\b")
        phrase_hits = [i for i in cand if phrase.search(self.texts[i])]
        if phrase_hits:
            best = self._rank(phrase_hits)[0]
            return self._match(best, "phrase", len(phrase_hits))
        best = self._rank(cand)[0]
        return self._match(best, "words", len(cand))

    def category_match(self, word: str, category_only: bool = True) -> Match | None:
        """An asset whose category is exactly `word` (THOR source first), or None. With
        category_only=False a synset hit counts too; the default excludes it because synsets are
        polysemous (a car engine cover is a "hood", a tally counter a "counter")."""
        key = " ".join(tokens(word))
        hits = self.cats.get(key) if key else None
        if hits and category_only:
            hits = [i for i in hits
                    if " ".join(tokens(str(self.meta[self.uids[i]].get("category") or "").replace("_", " "))) == key]
        if not hits:
            return None
        best = self._rank(hits)[0]
        return self._match(best, "category", len(hits))

    def thor_asset(self, ttype: str) -> Match | None:
        """A THOR-source asset of the given THOR type (for pickupable types we insert)."""
        key = " ".join(tokens(re.sub(r"(?<!^)(?=[A-Z])", " ", ttype)))
        hits = [i for i in self.cats.get(key, []) if self._source(i) == "thor"] or self.cats.get(key, [])
        if not hits:
            return None
        best = self._rank(hits)[0]
        return self._match(best, "category", len(hits))


# ---------------------------------------------------------------- resolution

# Parts of the room itself: provided by every house, never inserted and never required as a body.
STRUCTURAL_HEADS = frozenset(
    "floor wall ceiling corridor hallway walkway aisle doorway door entrance entryway exit window room corner "
    "pathway path stairs staircase stairway step elevator balcony railing lobby area zone space outlet socket "
    "switch vent sill threshold ramp platform ground".split()
)
STRUCTURAL_NAMES = frozenset({"emergency exit", "fire exit", "exit door", "emergency exit door", "power outlet",
                              "wall outlet", "electrical outlet", "light switch"})


def is_structural(name: str) -> bool:
    return name in STRUCTURAL_NAMES or head_noun(name) in STRUCTURAL_HEADS


# Compound heads that denote the same kind of thing as a plain head noun.
HEAD_SYNONYMS = {"workbench": "bench", "benchtop": "bench", "countertop": "counter", "worktop": "counter",
                 "tabletop": "table", "bookshelf": "shelf", "bookcase": "shelf"}


def object_head(object_name: str) -> str:
    """Head noun of a Holodeck object name: its last word ("wall-mounted_magnetic_knife_rack-0" -> rack)."""
    toks = [singular(t) for t in re.split(r"[^a-z]+", object_name.lower()) if t]
    return HEAD_SYNONYMS.get(toks[-1], toks[-1]) if toks else ""


# Heads so generic that the modifier carries the identity: a "charging station" is not a "sink station".
GENERIC_HEADS = frozenset(("unit station board stand case mat monitor display bulb cage equipment item object "
                           "thing supply supplies goods material device tool machine appliance product press gear "
                           "kit piece part").split())


def holodeck_existing(name: str, room_objects: list[dict], exclude: set | frozenset = frozenset()) -> str | None:
    """The Holodeck room object (its `id`) whose head noun equals the task name's head noun, if any:
    a knife matches a knife, not a knife rack. For a generic head (GENERIC_HEADS) the task name's
    other content words must also occur in the object name. Objects whose id is in `exclude` are
    skipped, so two task instances take two room objects."""
    words = content_words(name)
    h = HEAD_SYNONYMS.get(words[-1], words[-1]) if words else ""
    if not h:
        return None
    need = set(words[:-1]) if h in GENERIC_HEADS else set()
    for o in room_objects:
        if (o.get("id") or o.get("name")) in exclude:
            continue
        oname = str(o.get("name", ""))
        if object_head(oname) != h:
            continue
        toks = {singular(t) for t in re.split(r"[^a-z]+", oname.lower()) if t}
        if need <= toks:
            return o.get("id") or o.get("name")
    return None


def head_insert(name: str, index: AssetIndex) -> Match | None:
    """Fallback for an inserted object whose full name matched no asset: an asset of the head noun's
    kind (a china plate is a plate, a chemical bottle is a bottle, a raw egg is an egg), recorded with
    match_level "head". Only an exact category or THOR type of the head noun counts, and never for a
    generic head (GENERIC_HEADS), where the other words carry the meaning."""
    h = head_noun(name)
    if not h or h in GENERIC_HEADS or h == " ".join(tokens(name)):
        return None
    m = None
    th = thor_type(h)
    if th in THOR_PICKUPABLE:
        m = index.thor_asset(th)
    if m is None:
        m = index.category_match(h)
    if m is None:
        return None
    return Match(uid=m.uid, level="head", source=m.source, category=m.category, bbox=m.bbox,
                 candidates=m.candidates)


def asset_match(name: str, index: AssetIndex) -> Match | None:
    """The asset that stands in for a normalised name, strict levels first, then the head-noun
    fallback, or None. A whole name that is a THOR type takes a THOR asset of that type."""
    tt_full = thor_type(name, head=False)
    m = index.thor_asset(tt_full) if tt_full else None
    if m is None:
        m = index.resolve_insert(name)
    if m is None:
        m = head_insert(name, index)
    return m


def resolve(name: str, index: AssetIndex, room_provides: bool = False) -> dict:
    """Resolve one normalised task object name to its manifest object record (see the module
    docstring). `room_provides` says whether one of the task's candidate rooms provides the name
    (rooms.provides), which makes it furniture even when it is no THOR furniture type."""
    rec = {"name": name, "kind": "unmatched", "thor_type": None, "uid": None, "match_level": None, "bbox": None}
    tt_full = thor_type(name, head=False)   # the whole name is a THOR type or a listed synonym
    tt = thor_type(name)                     # ... or its head noun is (room furniture and fixtures only)
    rec["thor_type"] = tt if tt in THOR_EXISTING else tt_full
    if is_structural(name):
        rec["kind"] = "structural"
        return rec
    m = asset_match(name, index)
    if m is not None:
        rec.update(uid=m.uid, match_level=m.level, bbox=m.bbox)
    if tt in THOR_EXISTING or room_provides:
        rec["kind"] = "furniture"
    elif m is not None:
        rec["kind"] = "insert"
    return rec
