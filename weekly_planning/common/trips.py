"""
Trips (FI / FO): the shapes of trip_list, reading FI / FO marks from sheet text, and pairing them (with the repair of
marks that have no partner).
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime

from .text import match_key, tool_code


def flatten_trips(trip_list):
    """[{worker, trip}] from the nested form ({worker, trips:[...]}) and the flat form ({worker, start_date, ...})."""
    out = []
    for item in trip_list or []:
        if not isinstance(item, dict) or not item.get("worker"):
            continue
        if isinstance(item.get("trips"), list):
            for t in item["trips"]:
                if isinstance(t, dict):
                    out.append({"worker": item["worker"], "trip": t})
        elif "start_date" in item:
            out.append({"worker": item["worker"], "trip": item})
    return out


def _mark_events(marks):
    for day in sorted(marks):
        for kind in (("FO", "FI") if marks[day] in ("FO/FI", "FI/FO") else (marks[day],)):
            yield day, kind


def pair_fifo(marks):
    """
    marks: {date: 'FI' | 'FO' | 'FO/FI'} of one worker. Pairs every FI with the next FO.
    FO/FI closes the preceding trip and starts the next trip on the same date.
    Returns ([(start, end)], [warning]).  Orphans (FI without FO, FO without FI, FI FI, FO FO) are reported, not guessed.
    """
    pairs, warnings, open_fi = [], [], None
    for d, kind in _mark_events(marks):
        if kind == "FI":
            if open_fi is not None:
                warnings.append(f"FI {open_fi} has no FO before the next FI {d}")
            open_fi = d
        else:
            if open_fi is None:
                warnings.append(f"FO {d} has no FI before it")
            else:
                pairs.append((open_fi, d))
                open_fi = None
    if open_fi is not None:
        warnings.append(f"FI {open_fi} has no FO after it")
    return pairs, warnings


MOVE_TEXT = "移動"     # a day of travel; 3-3 writes it where an FO and an FI fall on the same day


def is_move(text):
    """True for a cell that says only 移動. It is not a mark by itself: most such cells are travel inside one trip."""
    return isinstance(text, str) and unicodedata.normalize("NFKC", text).strip() == MOVE_TEXT


def read_mark(text):
    """'FI' / 'FO' / 'FO/FI' / None for one cell text. Tolerates case, full-width letters, spaces, the typos F1 / Fl / F0
    and a trailing note such as FI(仮).  Anything else (including 移動) is not a mark."""
    if not isinstance(text, str):
        return None
    t = re.sub(r"[\(\[【].*$", "", unicodedata.normalize("NFKC", text).strip().upper().replace(" ", "")).strip()
    if t in ("FI", "F1", "FL", "F|", "F!"):
        return "FI"
    if t in ("FO", "F0"):
        return "FO"
    if t in ("FO/FI", "FI/FO"):
        return "FO/FI"
    return None


def task_key(text):
    """What makes two bars the same task: their module code (製番), else their words (case, width and spaces ignored)."""
    return tool_code(text) or match_key(text)


def _day(s):
    return datetime.strptime(s, "%Y/%m/%d").date()


def _walk(marked_day, busy_days, max_gap, same_task_gap, regions, tasks):
    """Follows busy_days (listed from the marked day outwards) as one run. The next day belongs to the run when it is at
    most max_gap days away (same_task_gap days when it goes on with the task the run had last) and its work is not of
    another region than the run's (that of its first day with a known one).
    Returns (the last day reached, True when work of another region stopped the run)."""
    cur, region, task = marked_day, None, None
    for x in busy_days:
        limit = same_task_gap if task and tasks.get(x) == task else max_gap
        if abs((_day(x) - _day(cur)).days) > limit:
            break
        here = regions.get(x)
        if here and region and here != region:
            return cur, True
        cur, region, task = x, region or here, tasks.get(x) or task
    return cur, False


def _run_end(start, upto, activity, rules):
    """Last day of the run of busy days that continues after `start`, before `upto` (rules: the limits of _walk)."""
    return _walk(start, [x for x in activity if x > start and (upto is None or x < upto)], **rules)[0]


def _run_start(end, lower, activity, window_start, rules):
    """First day of the run of busy days that leads up to `end`, after `lower` (rules: the limits of _walk)."""
    before = [x for x in reversed(activity) if x < end and (lower is None or x > lower)]
    first, other_region = _walk(end, before, **rules)
    if lower is None and not other_region and window_start and (_day(first) - _day(window_start)).days <= rules["max_gap"]:
        first = window_start        # the sheet starts while the worker is already away: the trip began before it
    return first


def pair_fifo_repaired(marks, activity, window=(None, None), max_gap=7, dup_days=2, chain_days=3, regions=None,
                       tasks=None, same_task_gap=14):
    """
    Like pair_fifo, but every FI / FO that has no partner is repaired from the days the worker is busy in the sheet.
    marks: {date: 'FI'|'FO'|'FO/FI'} of one worker; activity: that worker's busy dates (any text in the sheet), window: first and
    last date of the sheet; regions: {date: region} of the busy days whose region is known; tasks: {date: task_key() of the
    work of that day}.  Returns ([(start, end)], [note]).
      FI right after FI or FO right after FO (<= dup_days apart, nothing busy between) .. one mark: the first FI, the last FO
      FI without FO (next FI or end of the sheet) .. ends on the last day of the busy run after the FI
      FO without FI (previous FO or start of the sheet) .. starts on the first day of the busy run before the FO
      FI, work, FI / FO, work, FO in a chain: a trip may end and the next one start on the SAME date (FI = FO date).
        FO after an FO: if the busy run starts within chain_days of the previous FO, the trip starts on the previous FO's date
        FI before an FI: if the next FI is within chain_days of the end of the busy run, the trip ends on that FI's date
    A busy run may have gaps of up to max_gap days, or of up to same_task_gap days where the same task goes on after the
    gap.  It holds the work of one region only: it stops before work of another one (days without a known region belong to
    any run).  The two chain rules above do not reach over such work.
    Repaired trips are listed in the notes as INFERRED.
    """
    activity = sorted(set(activity))
    rules = {"max_gap": max_gap, "same_task_gap": max(max_gap, same_task_gap), "regions": regions or {}, "tasks": tasks or {}}
    w_start = window[0]
    seq = []
    notes = []
    for d, k in _mark_events(marks):
        if (seq and seq[-1][1] == k and (_day(d) - _day(seq[-1][0])).days <= dup_days
                and marks[d] not in ("FO/FI", "FI/FO") and marks[seq[-1][0]] not in ("FO/FI", "FI/FO")
                and not any(seq[-1][0] < x < d for x in activity)):
            if k == "FO":
                notes.append(f"duplicate FO {seq[-1][0]} / {d}: trip ends {d}")
                seq[-1] = (d, k)
            else:
                notes.append(f"duplicate FI {seq[-1][0]} / {d}: trip starts {seq[-1][0]}")
            continue
        seq.append((d, k))
    trips, open_fi, boundary, boundary_is_fo = [], None, None, False
    for d, k in seq:
        if k == "FI":
            if open_fi is not None:
                end = _run_end(open_fi, d, activity, rules)
                if (_day(d) - _day(end)).days <= chain_days and not any(end < x < d for x in activity):
                    end = d       # the next trip starts right after the busy run: same date for FO and FI
                    notes.append(f"INFERRED end {end} of the trip from FI {open_fi} (the next FI {d} is the same date)")
                else:
                    notes.append(f"INFERRED end {end} of the trip from FI {open_fi} (no FO before the next FI {d})")
                trips.append((open_fi, end))
                boundary, boundary_is_fo = end, False
            open_fi = d
        elif open_fi is None:
            start = _run_start(d, boundary, activity, w_start, rules)
            if (boundary_is_fo and boundary is not None and (_day(start) - _day(boundary)).days <= chain_days
                    and not any(boundary < x < start for x in activity)):
                start = boundary  # FO, work, FO: the second trip starts on the date of the first FO
                notes.append(f"INFERRED start {start} of the trip to FO {d} (same date as the previous FO)")
            else:
                notes.append(f"INFERRED start {start} of the trip to FO {d} (no FI before it)")
            trips.append((start, d))
            boundary, boundary_is_fo = d, True
        else:
            trips.append((open_fi, d))
            open_fi, boundary, boundary_is_fo = None, d, True
    if open_fi is not None:
        end = _run_end(open_fi, None, activity, rules)
        trips.append((open_fi, end))
        notes.append(f"INFERRED end {end} of the trip from FI {open_fi} (no FO after it)")
    return trips, notes