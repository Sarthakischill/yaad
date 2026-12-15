"""Concept expansion: search a few everyday variants of common words alongside the query.

"drinks at a bar" is also searched as "beer at a bar", "cocktails at a bar"... and the
embeddings are averaged. It costs a few extra text encodings per query and nothing at
index time. The map is deliberately small and generic; it is not tuned to any library.
"""

from __future__ import annotations

import re

CONCEPTS: dict[str, tuple[str, ...]] = {
    "food": ("a meal", "a dish", "a plate of food"),
    "meal": ("food on a table", "a dish"),
    "dinner": ("an evening meal", "eating at a restaurant"),
    "breakfast": ("a morning meal", "coffee and food"),
    "street food": ("a food stall", "a street vendor cooking"),
    "drinks": ("beer", "cocktails", "a cup of coffee", "glasses of drinks"),
    "drink": ("a beverage", "a glass", "a cup"),
    "coffee": ("a cup of coffee", "a cafe latte", "an iced coffee"),
    "beer": ("a glass of beer", "beer bottles"),
    "noodles": ("a bowl of noodle soup", "pho"),
    "cafe": ("a coffee shop", "people sitting in a cafe"),
    "restaurant": ("people eating at tables", "a dining room"),
    "beach": ("sand and sea", "the seaside", "a sandy shore"),
    "sea": ("the ocean", "sea water and waves"),
    "boat": ("a ship", "a ferry", "a cruise boat", "a small boat on the water"),
    "river": ("a river with boats", "a riverbank"),
    "lake": ("a calm lake", "a reservoir"),
    "waterfall": ("a cascade", "water falling over rocks"),
    "mountain": ("hills", "a mountain landscape", "a valley view"),
    "mountains": ("hills", "a mountain range", "a valley view"),
    "hill": ("a hilltop", "rolling hills"),
    "forest": ("trees", "woods", "a jungle"),
    "temple": ("a pagoda", "a shrine", "a buddhist temple"),
    "church": ("a cathedral", "a church building"),
    "market": ("a bazaar", "market stalls", "vendors selling goods"),
    "night market": ("market stalls at night", "an evening street market"),
    "street": ("a road in a town", "a city street"),
    "traffic": ("scooters on the road", "motorbikes and cars", "a busy road"),
    "scooter": ("a motorbike", "a moped"),
    "scooters": ("motorbikes", "mopeds"),
    "rain": ("a rainy day", "wet streets", "people with umbrellas"),
    "sunset": ("the evening sky", "golden hour", "dusk"),
    "sunrise": ("dawn", "the morning sky"),
    "night": ("the evening", "city lights in the dark"),
    "friends": ("a group of people", "people together"),
    "group": ("several people together", "a group photo"),
    "selfie": ("a self portrait with a phone", "people posing close to the camera"),
    "party": ("a celebration", "people dancing"),
    "karaoke": ("singing with a microphone", "a karaoke room"),
    "dancing": ("people dancing", "a dance"),
    "singing": ("someone singing into a microphone", "a performance"),
    "airport": ("an airport terminal", "planes at the gate", "a departure hall"),
    "plane": ("an airplane", "an aircraft"),
    "runway": ("an airport runway", "planes on the tarmac"),
    "hotel": ("a hotel room", "a hotel lobby"),
    "pool": ("a swimming pool", "people swimming"),
    "sign": ("a signboard", "text on a board", "a shop sign"),
    "menu": ("a menu board", "a restaurant menu with prices"),
    "bus": ("a coach", "a bus interior"),
    "train": ("a railway carriage", "a train station"),
}

_PATTERNS = sorted(CONCEPTS, key=len, reverse=True)  # match "street food" before "food"


def expand(query: str, limit: int = 6) -> list[str]:
    """Variants of the query with known concepts swapped for everyday alternatives."""
    q = query.strip()
    variants: list[str] = []
    for term in _PATTERNS:
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        if pattern.search(q):
            variants += [pattern.sub(alt, q, count=1) for alt in CONCEPTS[term]]
            q = pattern.sub(" ", q)  # don't also expand words inside this term
        if len(variants) >= limit:
            break
    return variants[:limit]
