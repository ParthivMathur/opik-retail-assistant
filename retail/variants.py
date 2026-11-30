"""Feature flags for the fix experiments. Empty = the baseline app (what the UI runs).

Set with RETAIL_FIXES=usd_prices,kw_filter_aware ... or retail.variants.set_fixes([...]).

  usd_prices            answer context labels prices as USD; prompt says always write $
  kw_filter_aware       keyword search filters BEFORE taking its top 300 (was: global top 300, then filter)
  name_lookup           products the shopper names are looked up by name and put in the answer context
  stock_honesty         name lookup also returns out-of-stock products; prompt must say so plainly
  rank_faithful         recs ranker sees only real activity (no profile/search ideas); stricter reason rule
  allow_colour_variants recs may suggest another colour of something the shopper bought
"""
from __future__ import annotations

import os

ALL = ("usd_prices", "kw_filter_aware", "name_lookup", "stock_honesty", "rank_faithful", "allow_colour_variants")
FIXES: set[str] = {f for f in os.getenv("RETAIL_FIXES", "").split(",") if f}


def on(name: str) -> bool:
    return name in FIXES


def set_fixes(names) -> None:
    unknown = set(names) - set(ALL)
    if unknown:
        raise ValueError(f"unknown fixes: {unknown}")
    FIXES.clear()
    FIXES.update(names)
