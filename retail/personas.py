"""Preset shoppers for quick testing of "Recommend for me" without building history by hand.

Each preset is a list of (search query, event type). Queries resolve to real catalog items via
plain hybrid search (no LLM), so presets are deterministic for a given catalog.
"""
from __future__ import annotations

import time

from retail.search import get_catalog

PERSONAS: dict[str, list[tuple[str, str, dict]]] = {
    "Weekend runner": [
        ("running tights", "purchase", {"index_group_name": ["Sport"]}),
        ("sports bra high support", "purchase", {"index_group_name": ["Sport"]}),
        ("running jacket", "view", {"index_group_name": ["Sport"]}),
        ("training shorts", "like", {"index_group_name": ["Sport"]}),
        ("running cap", "view", {}),
    ],
    "Office menswear": [
        ("slim fit chinos", "purchase", {"index_group_name": ["Menswear"]}),
        ("oxford shirt", "purchase", {"index_group_name": ["Menswear"]}),
        ("wool blazer", "cart", {"index_group_name": ["Menswear"]}),
        ("leather belt", "view", {"index_group_name": ["Menswear"]}),
    ],
    "New parent": [
        ("baby bodysuit organic cotton", "purchase", {"index_group_name": ["Baby/Children"]}),
        ("baby romper", "like", {"index_group_name": ["Baby/Children"]}),
        ("knitted baby hat", "view", {"index_group_name": ["Baby/Children"]}),
        ("baby sleepsuit", "cart", {"index_group_name": ["Baby/Children"]}),
    ],
    "Party season": [
        ("sequin dress", "purchase", {"index_group_name": ["Ladieswear"]}),
        ("velvet blazer", "view", {"index_group_name": ["Ladieswear"]}),
        ("heeled sandals", "like", {}),
        ("clutch bag", "view", {}),
    ],
}


def persona_events(name: str) -> list[dict]:
    cat = get_catalog()
    now = time.time()
    events = []
    steps = PERSONAS[name]
    for i, (query, etype, filters) in enumerate(steps):
        hits = cat.hybrid_search(query, cat.normalise_filters(filters)[0], k=1)
        if hits:
            # spread over the last few hours, oldest first
            events.append({"article_id": hits[0]["article_id"], "type": etype,
                           "ts": now - (len(steps) - i) * 3600})
    return events
