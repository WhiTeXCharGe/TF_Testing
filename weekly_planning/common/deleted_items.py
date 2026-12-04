"""
The list of what tool 2-4 deleted for the pink rows of the seiban list (02_DeletedItems.yaml), read by tool 3-3.

2-4 removes the module, the misc tasks and the trips of a deleted seiban from the Schedule.  Their bars and FI / FO marks are
still in SU_Others, so 3-3 needs to know what is gone to empty those cells.

deleted_items:
  counts:        {modules, misc_tasks, assignments, trips}
  modules:       [{code, id, name, rows, fixed_rows}]          workflow tasks that were removed
  misc_tasks:    [{code, id, name, rows, fixed_rows}]          misc tasks that were removed (their name holds the seiban)
  assignments:   [{code, kind: module|misc, task, worker, plan_flexibility, dates: [YYYY/MM/DD]}]   every removed assignment row
  trips:         [{worker, start_date, end_date, region, plan_flexibility, seiban: [code]}]        Flexible trips that held deleted work (a Fixed trip stays and is not listed)
"""
from __future__ import annotations

from pathlib import Path

from .dates import ymd
from .yaml_io import load_yaml

FILE_NAME = "02_DeletedItems.yaml"


def make_doc(modules, misc_tasks, assignments, trips):
    """The document to write (dump_yaml)."""
    return {"deleted_items": {
        "counts": {"modules": len(modules), "misc_tasks": len(misc_tasks), "assignments": len(assignments), "trips": len(trips)},
        "modules": modules, "misc_tasks": misc_tasks, "assignments": assignments, "trips": trips}}


def beside(path):
    """The list next to a file of the same run (for example FlexibleWork.yaml), or None when there is none."""
    if not path:
        return None
    candidate = Path(path).parent / FILE_NAME
    return candidate if candidate.is_file() else None


def read(path):
    """{"assignments": [...], "trips": [...], "problems": [str]} of a deleted-items file.  An entry that cannot be used is left
    out and named in problems; a file that is not a deleted-items file raises ValueError."""
    doc = load_yaml(path)
    body = doc.get("deleted_items") if isinstance(doc, dict) else None
    if not isinstance(body, dict):
        raise ValueError(f"{Path(path).name}: this is not a deleted-items file (no top-level 'deleted_items')")
    problems, assignments, trips = [], [], []
    for i, entry in enumerate(body.get("assignments") or [], start=1):
        if not isinstance(entry, dict) or not entry.get("code") or not entry.get("worker"):
            problems.append(f"assignment {i} has no seiban or no worker and is ignored: {entry}")
            continue
        dates = []
        for raw in entry.get("dates") or []:
            day = ymd(raw)
            if day:
                dates.append(day)
            else:
                problems.append(f"assignment {i} ({entry['code']}): unreadable date {raw!r} is ignored")
        assignments.append({"code": str(entry["code"]), "kind": entry.get("kind"), "task": entry.get("task"),
                            "worker": entry["worker"], "plan_flexibility": str(entry.get("plan_flexibility") or "Flexible"),
                            "dates": dates})
    for i, entry in enumerate(body.get("trips") or [], start=1):
        start = ymd(entry.get("start_date")) if isinstance(entry, dict) else None
        end = ymd(entry.get("end_date")) if isinstance(entry, dict) else None
        if not (start and end and entry.get("worker")):
            problems.append(f"trip {i} has no worker or no readable dates and is ignored: {entry}")
            continue
        trips.append({"worker": entry["worker"], "start_date": start, "end_date": end, "region": entry.get("region"),
                      "plan_flexibility": str(entry.get("plan_flexibility") or "Flexible"),
                      "seiban": list(entry.get("seiban") or [])})
    return {"assignments": assignments, "trips": trips, "problems": problems}
