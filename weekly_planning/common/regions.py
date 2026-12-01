"""
The weekly day off of the regions of the EnvConfig (tools 2-2-3 and 2-4).  The solver plans no module work of a region on
that day.

The caller puts weekly_planning/ on the import path (the tool script and the tests do).
"""
from __future__ import annotations

WEEKLY_OFF = "sun"
_SUNDAY_NAMES = ("sun", "sunday")


def add_weekly_off(region):
    """Gives a region of the EnvConfig Sunday as weekly day off in unavailable_dates, in place; what is already there stays."""
    entries = region.get("unavailable_dates") or []
    if not isinstance(entries, list):                       # one entry written without a list
        entries = [entries]
    weekly = [e["weekly"] for e in entries if isinstance(e, dict) and isinstance(e.get("weekly"), dict)]
    if not any(str(day).strip().lower() in _SUNDAY_NAMES for w in weekly for day in w.get("weekdays") or []):
        if weekly:
            weekly[0]["weekdays"] = list(weekly[0].get("weekdays") or []) + [WEEKLY_OFF]
        else:
            entries.append({"weekly": {"weekdays": [WEEKLY_OFF]}})
    region["unavailable_dates"] = entries
