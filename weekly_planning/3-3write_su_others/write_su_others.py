#!/usr/bin/env python3
"""
write_su_others.py  --  weekly planning tool "3-3": write the flexible schedule back into SU_Others.

Takes the schedule of the flexible modules (a FlexibleSchedule.yaml, a SU_Others-parser Schedule.yaml or a Timefold result
Schedule.yaml) and the old SU_Others workbook and writes a NEW workbook in which the cells of those modules follow the
schedule.  Nothing else changes:

  * the workbook is edited inside its zip (sheet XML), not through a spreadsheet library, so macros, buttons, drawings,
    comments, data validation and every other sheet stay byte for byte as they were;
  * the text of a cell is the `cell_name` of the assignment row in FlexibleSchedule.yaml (written by 3-2: the text the bar
    had in SU_Others, or a name made from fab and customer for a new module); only when a row has no cell_name the text of
    a real cell of the module is copied (the same worker's nearest cell), or, for a module with no cell in the sheet,
    the name is made here from the fab and customer (--new-module-text).  The style (colour, border, font) is the one of
    the nearest real cell of the module, or the most common module style of the sheet for a new module;
  * only worker/date cells from the previous flexible schedule may be cleared or reused; other cells sharing a module code stay;
  * cells of other tasks and text of other modules are never overwritten; module bars never go on red / grey cells;
  * a NEW module (added in step 2-4, so it has no cell in the sheet yet) is written with a name made from its fab and
    customer (--new-module-text) and the style of the most common module bar of the sheet (same colour theme as the other bars);
  * the FI / FO of the flexible trips are written too: FI on the first day of the trip, FO on the last day. Where an FO and
    an FI fall on the same date (one trip ends and the next starts, or a one-day trip) the cell says 移動. A mark that is
    already in the cell is left as it is. FI / FO are written on red / grey cells too (the cell keeps its colour).

Inputs
  --schedule      schedule of the flexible modules (a module = a workflow task whose name holds the module code)
  --env           EnvConfig.yaml that belongs to it (worker id -> name)
  --prev-flexible previous FlexibleSchedule.yaml; omitted or empty means no old cells may be cleared
  --prev-env      previous EnvConfig.yaml for the old worker IDs (default: --env)
  --su-others     the old SU_Others .xlsm (it is only read; give a copy, the output is a new file)
  --flexible-work optional FlexibleWork.yaml: limits which previous flexible modules and trips may be removed.
                  Every module of the new schedule is written, including modules new this week.
Output (in --out-dir)
  <old file name>_rewritten.xlsm   the new workbook
  <old file name>_rewritten.txt    only with --report: every change, conflict and skipped item
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))      # weekly_planning/ (the folder of common)
from common import deleted_items, su_others   # noqa: E402
from common.cell_names import DEFAULT_CELL_NAME_TEMPLATE, cell_name_key, module_cell_name, module_name_info   # noqa: E402
from common.dates import ymd   # noqa: E402
from common.excel_colors import is_grey_cell, is_red_cell   # noqa: E402
from common.flexible_schedule import read_prev_flexible   # noqa: E402
from common.text import extract_tool_code, name_key, normalize_tool_code_in_text   # noqa: E402
from common.trips import MOVE_TEXT, is_move, pair_fifo_repaired, read_mark, task_key   # noqa: E402
from common.yaml_io import load_yaml   # noqa: E402


@dataclass(frozen=True)
class Problem:
    """Something of the plan that was written over, or could not be written. The workbook is written anyway.
    kind: overwritten, unavailable, dropped, old_not_found, no_row, outside, no_style, previous_warning."""
    kind: str
    worker: str = ""
    date: str = ""
    cell: str = ""
    kept: str | None = None             # what is in the sheet now
    lost: str | None = None             # what was written over or left out
    count: int = 1


class Note(str):
    """A report line that also carries its Problem."""
    def __new__(cls, text, problem):
        note = super().__new__(cls, text)
        note.problem = problem
        return note


@dataclass(frozen=True)
class WriteResult:
    output_path: Path
    report_path: Path | None
    warning_count: int
    conflict_count: int
    problems: tuple[Problem, ...] = ()


class WriteVerificationError(RuntimeError):
    pass


DEFAULT_BLANK_STYLE = "4"       # style of an empty day cell in the real sheet; the tool uses the most common one it finds


# ----------------------------------------------------------------------------- column helpers

def col_index(letters):
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def col_letters(n):
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


# ----------------------------------------------------------------------------- sheet xml

ROW_RE = re.compile(r'<row r="(\d+)"[^>]*?(?:/>|>.*?</row>)', re.S)
CELL_RE = re.compile(r'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(.*?)</c>)', re.S)


def parse_row_cells(row_xml):
    """[(col_index, attrs_without_r, inner)] of one <row>."""
    out = []
    for m in CELL_RE.finditer(row_xml):
        out.append((col_index(m.group(1)), m.group(3), m.group(4) or ""))
    return out


def cell_style(attrs):
    m = re.search(r'\bs="(\d+)"', attrs)
    return m.group(1) if m else None


def cell_xml(row, col, attrs, inner):
    ref = f"{col_letters(col)}{row}"
    return f'<c r="{ref}"{attrs}/>' if not inner else f'<c r="{ref}"{attrs}>{inner}</c>'


def index_sheet(xml):
    """{row: (start, end)} of every <row> inside <sheetData> and the {(row, col): (style, attrs, inner)} map of all cells."""
    rows, cells = {}, {}
    body_start = xml.index("<sheetData>")
    for m in ROW_RE.finditer(xml, body_start):
        r = int(m.group(1))
        rows[r] = (m.start(), m.end())
        for c, attrs, inner in parse_row_cells(m.group(0)):
            cells[(r, c)] = (cell_style(attrs), attrs, inner)
    return rows, cells


def _widen_spans(head, cols):
    """The optional spans="a:b" hint of a <row ...> start tag covers the written columns."""
    def widen(m):
        a, b = int(m.group(1)), int(m.group(2))
        return f'spans="{min(a, min(cols))}:{max(b, max(cols))}"'
    return re.sub(r'spans="(\d+):(\d+)"', widen, head, count=1)


def patch_sheet_xml(xml, rows, new_cells):
    """
    new_cells: {(row, col): (attrs, inner)}  replaces the cell, or inserts it (in column order) when it does not exist.
    Everything outside the touched cells is copied unchanged.  Returns the new xml.
    """
    by_row = defaultdict(dict)
    for (r, c), v in new_cells.items():
        by_row[r][c] = v
    pieces, pos = [], 0
    for r in sorted(by_row):
        start, end = rows[r]
        row_xml = xml[start:end]
        if row_xml.endswith("/>") and "</row>" not in row_xml:      # <row .../> without cells
            head = _widen_spans(row_xml[:-2] + ">", by_row[r])
            new = head + "".join(cell_xml(r, c, *by_row[r][c]) for c in sorted(by_row[r])) + "</row>"
        else:
            head_end = row_xml.index(">") + 1
            head, body = row_xml[:head_end], row_xml[head_end:-len("</row>")]
            out, last, pending = [], 0, sorted(by_row[r])
            for m in CELL_RE.finditer(body):
                c = col_index(m.group(1))
                while pending and pending[0] < c:          # a cell that does not exist yet goes before the next one
                    out.append(body[last:m.start()])
                    last = m.start()
                    k = pending.pop(0)
                    out.append(cell_xml(r, k, *by_row[r][k]))
                if pending and pending[0] == c:            # an existing cell is replaced
                    out.append(body[last:m.start()])
                    last = m.end()
                    out.append(cell_xml(r, c, *by_row[r][c]))
                    pending.pop(0)
            out.append(body[last:])
            out.extend(cell_xml(r, k, *by_row[r][k]) for k in pending)
            new = _widen_spans(head, by_row[r]) + "".join(out) + "</row>"
        pieces.append(xml[pos:start])
        pieces.append(new)
        pos = end
    pieces.append(xml[pos:])
    return "".join(pieces)


# ----------------------------------------------------------------------------- more date columns

EXCEL_MAX_COL = 16384        # XFD
STYLE_WINDOW = 56            # the style of a new column is the most common one of the last columns of the same kind of day


def _day(text):
    return date(int(text[:4]), int(text[5:7]), int(text[8:10]))


def _kind(day):
    """0 Monday to Friday, 1 Saturday, 2 Sunday: the sheet colours these differently."""
    return 0 if day.weekday() < 5 else day.weekday() - 4


def _mode(styles):
    top = Counter(s for s in styles if s).most_common(1)
    return top[0][0] if top else None


def extra_columns(col_by_date, last_day):
    """{'YYYY/MM/DD': col} of the day columns that must follow the last one of the sheet so that last_day has a column."""
    if not col_by_date or not last_day:
        return {}
    last_col = max(col_by_date.values())
    last = _day(next(d for d, c in col_by_date.items() if c == last_col))
    n = (_day(last_day) - last).days
    if n <= 0:
        return {}
    if last_col + n > EXCEL_MAX_COL:
        raise ValueError(f"the plan reaches {last_day}: {n} more day columns do not fit in the sheet (Excel has {EXCEL_MAX_COL} columns); "
                         f"check the dates of the schedule")
    return {(last + timedelta(days=i)).strftime("%Y/%m/%d"): last_col + i for i in range(1, n + 1)}


def plan_extension(cells, col_by_date, date_row, last_day):
    """
    New day columns after the last one, up to last_day.  Returns ({date: col}, {(row, col): (attrs, inner)}).
    cells: {(row, col): (style, attrs, inner)} of the sheet; date_row: row of the dates (the month is the row above it, the
    weekday text the row below).  Each new header cell copies a real one: the date is a serial number, the month its number, the
    weekday text the one of the last real column of the same weekday.  The style of a header cell is the most common one among
    the last columns of the same kind of day (Mon-Fri / Sat / Sun), so a holiday colour is not copied.  Every row that has day
    cells gets an empty cell in the style a blank day of that kind has in that row.  A cell that already exists (the bars that
    sit right of the old end of the sheet) is left as it is.
    """
    new_cols = extra_columns(col_by_date, last_day)
    if not new_cols:
        return {}, {}
    day_of_col = {c: _day(d) for d, c in col_by_date.items()}
    recent = sorted(day_of_col)[-STYLE_WINDOW:]
    recent_set = set(recent)
    new = {}
    for h in range(max(1, date_row - 1), date_row + 2):
        by_kind = {k: _mode(cells[(h, c)][0] for c in recent if (h, c) in cells and _kind(day_of_col[c]) == k) for k in (0, 1, 2)}
        anywhere = _mode(cells[(h, c)][0] for c in recent if (h, c) in cells)
        for dtext, col in new_cols.items():
            day = _day(dtext)
            if (h, col) in cells:
                continue
            style = by_kind[_kind(day)] or anywhere
            s_attr = f' s="{style}"' if style else ""
            if h == date_row:
                new[(h, col)] = (s_attr, f"<v>{(day - date(1899, 12, 30)).days}</v>")
                continue
            donor = next((cells[(h, c)] for c in sorted(day_of_col, reverse=True)
                          if day_of_col[c].weekday() == day.weekday() and (h, c) in cells), None)
            if donor is None:
                continue
            rest = re.sub(r'\s+s="\d+"', "", donor[1])
            if h == date_row - 1 and not rest.strip() and re.fullmatch(r"<v>\d+</v>", donor[2]):
                new[(h, col)] = (s_attr, f"<v>{day.month}</v>")                 # the month number
            else:
                new[(h, col)] = (s_attr + rest, donor[2])                        # e.g. the weekday text (shared string)
    body_rows = sorted({r for (r, c) in cells if c in recent_set and r > date_row + 1})
    blank = defaultdict(lambda: defaultdict(list))                               # row -> kind -> styles of blank day cells
    for r in body_rows:
        for c in recent:
            if (r, c) in cells and not cells[(r, c)][2]:
                blank[r][_kind(day_of_col[c])].append(cells[(r, c)][0])
    overall = {k: _mode(s for r in body_rows for s in blank[r][k]) for k in (0, 1, 2)}
    any_blank = _mode(overall.values())
    for r in body_rows:
        for dtext, col in new_cols.items():
            if (r, col) in cells:
                continue
            k = _kind(_day(dtext))
            style = _mode(blank[r][k]) or overall[k] or any_blank
            if style:
                new[(r, col)] = (f' s="{style}"', "")
    return new_cols, new


def extend_head(head, old_last, new_last):
    """The part of the sheet XML before <sheetData> after the day columns reached new_last: the used area (dimension) and the
    width of the last column group (it is stretched when it ended at the old last day column)."""
    if new_last <= old_last:
        return head

    def dimension(m):
        end = re.match(r"([A-Z]+)(\d+)$", m.group(2))
        if end and col_index(end.group(1)) < new_last:
            return f'<dimension ref="{m.group(1)}:{col_letters(new_last)}{end.group(2)}"/>'
        return m.group(0)

    head = re.sub(r'<dimension ref="([A-Z]+\d+):([A-Z]+\d+)"/>', dimension, head, count=1)
    cols = list(re.finditer(r"<col [^>]*?/>", head))
    if cols:
        last = cols[-1]
        m = re.search(r'\bmax="(\d+)"', last.group(0))
        if m and int(m.group(1)) == old_last:
            stretched = last.group(0)[:m.start()] + f'max="{new_last}"' + last.group(0)[m.end():]
            head = head[:last.start()] + stretched + head[last.end():]
    return head


# ----------------------------------------------------------------------------- the plan (pure)

def plan_changes(old_cells, want, rows_by_worker, col_by_date, empty, blocked, from_date, new_modules=None, names=None,
                 text_of=None, removable_cells=None):
    """
    old_cells : {code: {(row, col)}}   cells of the sheet that show the module now (red/grey cells excluded)
    want      : {code: {(worker_key, 'YYYY/MM/DD')}}   what the flexible schedule says
    rows_by_worker : {worker_key: [row]}   sheet rows of a worker
    col_by_date    : {'YYYY/MM/DD': col}   date columns of the sheet
    empty(row, col) -> True when the cell has no text; blocked(row, col) -> True for red / grey cells
    from_date : cells before this date are never touched
    new_modules : {code: (text, style)} for modules that have no cell in the sheet yet (new modules): their cells are
                  written with this text and style; without an entry such a module is only reported
    names       : {code: {(worker_key, date): cell_name}} the text of the cells from the assignment rows (FlexibleSchedule)
    text_of(row, col) -> text of a sheet cell (or None); lets a cell whose real donor already has the cell_name be copied as it is
    removable_cells: exact old flexible cells permitted to change; an empty map permits no clearing or reuse
    Returns (clears [(code, row, col)], sets [(code, row, col, donor)], report [str]); donor is
      (row, col)                        a real cell of the module: its text and style are copied
      ("named", text, (row, col))       the style of that real cell, the text of the cell_name
      ("new", text, style)              a module with no cell in the sheet: the cell_name (or the made-up name) and the common style
    """
    report, clears, wants, names_at = [], [], {}, {}
    date_of_col = {c: d for d, c in col_by_date.items()}
    removable_cells = old_cells if removable_cells is None else removable_cells
    taken = set()                       # cells already chosen for a module: a second task goes to the worker's other row
    for code in sorted(set(want) | set(removable_cells)):
        old = removable_cells.get(code, set())
        old_by_row = defaultdict(set)
        for r, c in old:
            old_by_row[r].add(c)
        target = set()
        name_at = names_at.setdefault(code, {})
        missing_worker, skipped_date = Counter(), defaultdict(list)
        for wk, d in sorted(want.get(code, ())):
            if d < from_date:
                continue
            if wk not in rows_by_worker:
                missing_worker[wk] += 1
                continue
            col = col_by_date.get(d)
            if col is None:
                skipped_date[wk].append(d)
                continue
            rows = rows_by_worker[wk]
            row = max(rows, key=lambda r: (
                (r, col) in old,
                (r, col) in old_cells.get(code, ()),
                (r, col) not in taken,
                empty(r, col) and not blocked(r, col),
                not blocked(r, col),
                len(old_by_row.get(r, ())),
            ))
            target.add((row, col))
            taken.add((row, col))
            nm = (names or {}).get(code, {}).get((wk, d))
            if nm:
                name_at[(row, col)] = nm
        wants[code] = target
        for wk, n in sorted(missing_worker.items()):
            report.append(Note(f"CONFLICT: module {code}: {n} worker-days cannot be placed, the worker has no row in the sheet ({wk})",
                               Problem("no_row", worker=wk, lost=code, count=n)))
        for wk, days in sorted(skipped_date.items()):
            report.append(Note(f"CONFLICT: module {code}: {len(days)} worker-days cannot be placed, the date is outside the sheet ({wk})",
                               Problem("outside", worker=wk, date=days[0], lost=code, count=len(days))))
        for r, c in sorted(old - target):
            if date_of_col.get(c, "0000/00/00") >= from_date:
                clears.append((code, r, c))

    freed = {(r, c) for _code, r, c in clears}
    name_of_row = {r: wk for wk, rows in rows_by_worker.items() for r in rows}
    claimed, sets, no_donor = {}, [], Counter()
    for code in sorted(wants):                  # a cell that shows its module already stays with it
        for cell in sorted(wants[code] & (removable_cells.get(code, set()) | old_cells.get(code, set()))):
            if cell not in freed:
                claimed.setdefault(cell, code)
    for code in sorted(wants):
        old = old_cells.get(code, set())
        for r, c in sorted(wants[code] - removable_cells.get(code, set())):
            where = {"worker": name_of_row.get(r, ""), "date": date_of_col.get(c, ""), "cell": f"{col_letters(c)}{r}"}
            holder = claimed.get((r, c), code)
            if holder != code:
                report.append(Note(f"CONFLICT: {code} row {r} {col_letters(c)}: already given to module {holder}, not written",
                                   Problem("dropped", kept=holder, lost=code, **where)))
                continue
            name = names_at.get(code, {}).get((r, c))
            if not old:
                if code not in (new_modules or {}):
                    no_donor[code] += 1
                    continue
                donor = ("new", name or new_modules[code][0], new_modules[code][1])
            else:
                donor = min(old, key=lambda rc: (rc[0] != r, abs(rc[1] - c), rc[0]))   # same worker row first, then nearest day
                if name and cell_name_key(name) != cell_name_key((text_of(*donor) if text_of else None) or ""):
                    donor = ("named", name, donor)       # the style of the real cell, the text of the cell_name
            claimed[(r, c)] = code
            text = donor[1] if donor[0] in ("new", "named") else (text_of(*donor) if text_of else None) or ""
            current = text_of(r, c) if text_of else None
            if current and (r, c) not in freed and (((r, c) in old and not name)
                                                    or cell_name_key(current) == cell_name_key(text)):
                continue                                 # the cell says it already
            if (r, c) not in freed and not empty(r, c):
                report.append(Note(f"CONFLICT: {code} row {r} {col_letters(c)}: written over {current!r}",
                                   Problem("overwritten", kept=text or code, lost=current, **where)))
            elif blocked(r, c):
                report.append(Note(f"CONFLICT: {code} row {r} {col_letters(c)}: written on a red / grey (unavailable) cell",
                                   Problem("unavailable", kept=text or code, **where)))
            if blocked(r, c):
                donor = ("named", text, (r, c))          # the cell stays red / grey
            sets.append((code, r, c, donor))
    for code, n in sorted(no_donor.items()):
        report.append(Note(f"WARN: module {code} has no cell in the sheet, so its name and colour are unknown: {n} worker-days not written",
                           Problem("no_style", lost=code, count=n)))
    for code in sorted({c for c, _r, _k, dn in sets if dn[0] == "new"}):
        texts = Counter(dn[1] for c, _r, _k, dn in sets if c == code and dn[0] == "new")
        report.append(f"NEW module {code}: {sum(texts.values())} worker-days written as "
                      + ", ".join(repr(t) for t in sorted(texts)) + f" (style {new_modules[code][1]})")
    return clears, sets, report


def plan_trips(want_trips, remove_trips, rows_by_worker, col_by_date, marks, texts_by_row, blocked, from_date,
               moves=frozenset(), planned=None):
    """
    FI / FO of the flexible trips.
    want_trips  : {worker_key: [(start, end)]}   flexible trips of the schedule (FI on start, FO on end)
    remove_trips: {worker_key: [(start, end)]}   flexible trips of last week (FlexibleWork): their FI / FO are removed first
    marks       : {(row, col): 'FI'|'FO'|'FO/FI'}  FI / FO cells of the sheet now
    texts_by_row: {row: {date: text}}            every written day of a row (to repair the pairs of the sheet)
    blocked(row, col) -> True for red / grey cells: a mark is written on them too (reported)
    planned     : {(row, col): code} cells the plan uses for work: a mark for the same cell is left out (reported)
    moves       : {(row, col)} of the cells that say 移動: on a date of a new or previous flexible trip they count as FO/FI
    A date that holds an FO and an FI (two trips, or a one-day trip) is returned as 'FO/FI'; the caller writes 移動.
    Returns (clears [(row, col)], sets [(row, col, 'FI'|'FO'|'FO/FI')], report [str]).
    """
    report, clears, sets = [], [], []
    date_of_col = {c: d for d, c in col_by_date.items()}
    window = (min(col_by_date), max(col_by_date)) if col_by_date else (None, None)
    for wk in sorted(set(want_trips) | set(remove_trips)):
        rows = rows_by_worker.get(wk)
        if not rows:
            n = len(want_trips.get(wk, ())) + len(remove_trips.get(wk, ()))
            report.append(Note(f"CONFLICT: {n} trips of {wk} cannot be placed, the worker has no row in the sheet",
                               Problem("no_row", worker=wk, lost="FI/FO", count=n)))
            continue
        row = max(rows, key=lambda r: sum(1 for (rr, _c) in marks if rr == r))

        desired_parts = defaultdict(set)
        trips = sorted(set(want_trips.get(wk, ())))
        for s, e in trips:
            desired_parts[s].add("FI")
            desired_parts[e].add("FO")
        desired = {day: "FO/FI" if len(parts) == 2 else next(iter(parts))
                   for day, parts in desired_parts.items()}

        protected = set()
        protected_parts = defaultdict(set)
        owned_parts = defaultdict(set)
        for start, end in remove_trips.get(wk, ()):
            owned_parts[start].add("FI")
            owned_parts[end].add("FO")
        owned_dates = {d for trip in remove_trips.get(wk, ()) for d in trip}
        moved = {d for d in set(desired) | owned_dates if (row, col_by_date.get(d)) in moves}
        cell_marks = {**marks, **{(row, col_by_date[d]): "FO/FI" for d in moved}}
        row_marks = {date_of_col[c]: m for (r, c), m in cell_marks.items() if r == row and c in date_of_col}
        if remove_trips.get(wk):
            written = texts_by_row.get(row, {})
            tasks = {d: task_key(text) for d, text in written.items() if not read_mark(text) and d not in moved}
            pairs, _n = pair_fifo_repaired(row_marks, list(written), window, tasks=tasks)
            old = set(remove_trips[wk])
            for s, e in pairs:
                if (s, e) not in old:
                    protected.update((s, e))
                    protected_parts[s].add("FI")
                    protected_parts[e].add("FO")
        freed = set()
        for s, e in sorted(set(remove_trips.get(wk, ()))):
            for d in (s, e):
                col = col_by_date.get(d)
                if col is None or d < from_date or d in desired:
                    continue
                if cell_marks.get((row, col)) == "FO/FI":
                    remaining = {"FO", "FI"} - (owned_parts[d] - protected_parts[d])
                    if len(remaining) == 1:
                        replacement = (row, col, next(iter(remaining)))
                        if replacement not in sets:
                            sets.append(replacement)
                        continue
                    if remaining:
                        continue
                elif d in protected:
                    continue
                if (row, col) in cell_marks and (row, col) not in freed:
                    clears.append((row, col))
                    freed.add((row, col))
        for d, mark in sorted(desired.items()):
            col = col_by_date.get(d)
            if col is None:
                report.append(Note(f"CONFLICT: {mark} of {wk} on {d} cannot be placed, the date is outside the sheet",
                                   Problem("outside", worker=wk, date=d, lost=mark)))
                continue
            if d < from_date:
                continue
            where = {"worker": wk, "date": d, "cell": f"{col_letters(col)}{row}"}
            if (row, col) in (planned or {}):
                report.append(Note(f"CONFLICT: {mark} of {wk} on {d}: the cell is used by {planned[(row, col)]}, not written",
                                   Problem("dropped", kept=planned[(row, col)], lost=mark, **where)))
                continue
            if (row, col) in cell_marks and (row, col) not in freed:
                current = set(cell_marks[(row, col)].split("/"))
                kept = set(current)                  # what the cell holds that does not belong to a trip being removed
                if d in owned_dates and current == {"FO", "FI"}:
                    kept -= owned_parts[d] - protected_parts[d]
                elif d in owned_dates and d not in protected:
                    kept = set()
                final = kept | set(mark.split("/"))
                if final == current:
                    continue                         # the cell already says it
                mark = "FO/FI" if len(final) == 2 else next(iter(final))
            elif (row, col) not in cell_marks and d in texts_by_row.get(row, {}):
                over = Problem("overwritten", kept=mark, lost=texts_by_row[row][d], **where)
                if blocked(row, col):
                    report.append(Note(f"WARN: {mark} of {wk} on {d}: written over {texts_by_row[row][d]!r} on a red / grey cell", over))
                else:
                    report.append(Note(f"CONFLICT: {mark} of {wk} on {d}: written over {texts_by_row[row][d]!r}", over))
            if blocked(row, col):
                report.append(f"INFO: {mark} of {wk} on {d}: written on a red / grey (unavailable) cell")
            sets.append((row, col, mark))
    sets_set = {(r, c) for r, c, _m in sets}
    clears = [(r, c) for r, c in clears if (r, c) not in sets_set]       # a cleared cell that is written again is just replaced
    return clears, sets, report


# ----------------------------------------------------------------------------- reading the sheet

def sheet_part_name(zin, sheet_name):
    wb = zin.read("xl/workbook.xml").decode("utf-8")
    rels = zin.read("xl/_rels/workbook.xml.rels").decode("utf-8")
    m = re.search(r'<sheet [^>]*?name="%s"[^>]*?r:id="(rId\d+)"' % re.escape(sheet_name), wb)
    if not m:
        names = re.findall(r'<sheet [^>]*?name="([^"]+)"', wb)
        raise ValueError(f"sheet {sheet_name!r} not found; available: {names}")
    t = re.search(r'<Relationship [^>]*?Id="%s"[^>]*?Target="([^"]+)"' % m.group(1), rels) or \
        re.search(r'<Relationship [^>]*?Target="([^"]+)"[^>]*?Id="%s"' % m.group(1), rels)
    return "xl/" + t.group(1).lstrip("/").replace("xl/", "", 1)


def read_layout(su_path, sheet_name, extend_to=None):
    """Day cells, worker rows and module cells of the sheet, read the way the SU_Others parser reads them.
    extend_to ('YYYY/MM/DD'): the plan runs up to that day; when the sheet ends earlier, the day columns that will be added are
    read as day columns too (cells that already sit there, e.g. bars, are part of the layout)."""
    from openpyxl import load_workbook
    wb = load_workbook(su_path, data_only=True, read_only=False)
    ws = wb[sheet_name]
    date_row_idx, date_cols, dt_by_col = su_others.find_date_header_ws(ws)
    cols = su_others.detect_su_columns(ws, date_row_idx + 1, stamp_row_idx=date_row_idx)
    col_by_date = {ymd(dt_by_col[c]): c for c in date_cols}
    extended = extra_columns(col_by_date, extend_to)
    for day, c in extended.items():
        col_by_date[day] = c
        dt_by_col[c] = datetime.strptime(day, "%Y/%m/%d")
    date_cols = sorted(list(date_cols) + list(extended.values()))
    rows_by_worker, old_cells, texts, red_grey = defaultdict(list), defaultdict(set), {}, set()
    marks, texts_by_row, moves = {}, defaultdict(dict), set()
    for r in range(date_row_idx + 2, ws.max_row + 1):
        name = ws.cell(r, cols["name"] + 1).value
        company = ws.cell(r, cols["company"] + 1).value
        if name is None or not str(name).strip() or not str(company or "").strip():
            continue
        rows_by_worker[name_key(name)].append(r)
        for c in date_cols:
            cell = ws.cell(r, c)
            v = cell.value
            has_value = v is not None and str(v).strip() != ""
            if has_value:
                texts[(r, c)] = str(v)          # numbers count as "something written" too: never overwritten
                texts_by_row[r][ymd(dt_by_col[c])] = str(v)
                if isinstance(v, str) and read_mark(v):
                    marks[(r, c)] = read_mark(v)
                elif is_move(v):
                    moves.add((r, c))
            # SU_Others parser: a red cell is an unavailable day whatever it says; a grey cell is personal business unless it
            # carries a module code, then it is a module cell like any other
            if is_red_cell(cell):
                red_grey.add((r, c))
            elif has_value and isinstance(v, str) and extract_tool_code(normalize_tool_code_in_text(v.strip())):
                old_cells[extract_tool_code(normalize_tool_code_in_text(v.strip()))].add((r, c))
            elif is_grey_cell(cell) and not has_value:
                red_grey.add((r, c))
    return {"col_by_date": col_by_date, "rows_by_worker": dict(rows_by_worker), "old_cells": dict(old_cells),
            "texts": texts, "red_grey": red_grey, "date_cols": sorted(date_cols), "marks": marks, "moves": moves,
            "texts_by_row": dict(texts_by_row), "date_row": date_row_idx, "extended": extended}


# ----------------------------------------------------------------------------- write

def inline_string_cell(text, style):
    """(attrs, inner) of a cell with an inline string: no change of sharedStrings.xml is needed for a new text."""
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    space = ' xml:space="preserve"' if esc != esc.strip() else ""
    return f' s="{style}" t="inlineStr"', f"<is><t{space}>{esc}</t></is>"


def rewrite(su_path, out_path, sheet_name, layout, clears, sets, sheet_xml, rows, cells, blank_style, extension=None):
    """Writes the new workbook: every zip member copied unchanged except the sheet and the shared-string counter.
    clears: [(code, row, col)];  sets: [(code, row, col, donor)] with donor = (row, col) of a real cell, ("named", text, (row, col))
    or ("new", text, style).
    extension: {"cells": {(row, col): (attrs, inner)}, "old_last": col, "last": col} when day columns are added (plan_extension)."""
    new_cells = dict(extension["cells"]) if extension else {}
    red_grey = layout["red_grey"] if layout else ()
    for _code, r, c in clears:
        keep = (r, c) in red_grey and (r, c) in cells and cells[(r, c)][0]   # an emptied red cell stays red
        new_cells[(r, c)] = (f' s="{cells[(r, c)][0] if keep else blank_style}"', "")
    for _code, r, c, donor in sets:
        if donor[0] == "new":
            attrs, inner = inline_string_cell(donor[1], donor[2])
        elif donor[0] == "named":
            attrs, inner = inline_string_cell(donor[1], cells[donor[2]][0])
        else:
            _s, attrs, inner = cells[donor]
        new_cells[(r, c)] = (attrs, inner)
    # the count of references to shared strings follows the cells that now point to one
    d_text = sum((1 if 't="s"' in attrs else 0) - (1 if 't="s"' in cells.get(k, (None, "", ""))[1] else 0)
                 for k, (attrs, _inner) in new_cells.items())
    new_xml = patch_sheet_xml(sheet_xml, rows, new_cells)
    if extension:
        body = new_xml.index("<sheetData>")
        new_xml = extend_head(new_xml[:body], extension["old_last"], extension["last"]) + new_xml[body:]
    with zipfile.ZipFile(su_path) as zin, zipfile.ZipFile(out_path, "w") as zout:
        part = sheet_part_name(zin, sheet_name)
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == part:
                data = new_xml.encode("utf-8")
            elif info.filename == "xl/sharedStrings.xml" and d_text:
                s = data.decode("utf-8")
                s = re.sub(r'(<sst [^>]*?\bcount=")(\d+)(")', lambda m: f"{m.group(1)}{int(m.group(2)) + d_text}{m.group(3)}", s, count=1)
                data = s.encode("utf-8")
            zout.writestr(info, data, compress_type=info.compress_type)
    return new_cells


def verify(su_path, out_path, sheet_name, new_cells, extension=None):
    """XML level check: only the sheet (and the shared-string counter) differ, and only the planned cells changed.
    With extension the head of the sheet (used area, width of the day columns) must be the planned one."""
    problems = []
    with zipfile.ZipFile(su_path) as a, zipfile.ZipFile(out_path) as b:
        if [i.filename for i in a.infolist()] != [i.filename for i in b.infolist()]:
            problems.append("the list of zip members differs")
        part = sheet_part_name(a, sheet_name)
        for info in a.infolist():
            if info.filename in (part, "xl/sharedStrings.xml"):
                continue
            if hashlib.sha1(a.read(info.filename)).digest() != hashlib.sha1(b.read(info.filename)).digest():
                problems.append(f"{info.filename} changed")
        xa, xb = a.read(part).decode("utf-8"), b.read(part).decode("utf-8")
        _ra, ca = index_sheet(xa)
        _rb, cb = index_sheet(xb)
        diff = {k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k)}
        if diff - set(new_cells):
            problems.append(f"{len(diff - set(new_cells))} cells changed that were not planned")
        for k, (attrs, inner) in new_cells.items():
            if k not in cb or cb[k][1] != attrs or cb[k][2] != inner:
                problems.append(f"cell {col_letters(k[1])}{k[0]} was not written as planned")
        head_a, head_b = xa[:xa.index("<sheetData>")], xb[:xb.index("<sheetData>")]
        tail_a, tail_b = xa[xa.index("</sheetData>"):], xb[xb.index("</sheetData>"):]
        if extension:
            head_a = extend_head(head_a, extension["old_last"], extension["last"])
        if head_a != head_b or tail_a != tail_b:
            problems.append("the sheet outside <sheetData> changed")
    return problems


# ----------------------------------------------------------------------------- main

def wanted_cells(schedule_doc, env_doc, only_modules=None, fill_assignment_gaps=True, gap_allowed=None,
                 implicit_assignments=None):
    """({code: {(worker_key, date)}}, warnings, {code: {"fab", "customer", "description"}}, {worker_key: [(start, end)]},
    {code: {(worker_key, date): cell_name}}).
    Only Flexible workflow assignments are wanted (only_modules, if given, limits them); trips are the Flexible ones.
    When filling gaps, every calendar date inside each assignment's start/end range is wanted."""
    env = env_doc.get("environment", env_doc)
    names = {w["id"]: w["name"] for w in env.get("worker_list") or []}
    schedule = schedule_doc.get("schedule", schedule_doc)
    flexible_schedule = dict(schedule)
    assignments = []
    for row in schedule.get("assignment_list") or []:
        if str(row.get("plan_flexibility") or "Flexible").casefold() != "flexible":
            continue
        if fill_assignment_gaps:
            work_dates = row.get("work_date_list") or []
            dates = {ymd(item.get("date")) for item in work_dates if isinstance(item, dict)}
            dates.discard(None)
            start, end = ymd(row.get("start_date")), ymd(row.get("end_date"))
            if not (start and end and start <= end):
                start, end = (min(dates), max(dates)) if dates else (None, None)
            if start and end:
                first = datetime.strptime(start, "%Y/%m/%d").date()
                last = datetime.strptime(end, "%Y/%m/%d").date()
                present = {ymd(item.get("date")) for item in work_dates if isinstance(item, dict)}
                missing, inferred_days = [], []
                for offset in range((last - first).days + 1):
                    day = (first + timedelta(days=offset)).strftime("%Y/%m/%d")
                    worker = name_key(names.get(row.get("worker"), row.get("worker")))
                    if day not in present and (gap_allowed is None or gap_allowed(worker, day)):
                        missing.append({"date": day})
                        inferred_days.append(day)
                row = dict(row)
                row["work_date_list"] = list(work_dates) + missing
                if implicit_assignments is not None:
                    row["_range_filled_dates"] = inferred_days
        assignments.append(row)
    flexible_schedule["assignment_list"] = assignments
    prev = read_prev_flexible(flexible_schedule, names)
    if implicit_assignments is not None:
        for code, module in prev["modules"].items():
            for assignment in module["rows"]:
                worker_id = assignment.get("worker")
                worker = name_key(names.get(worker_id, worker_id))
                implicit_assignments.setdefault(code, set()).update(
                    (worker, day) for day in assignment.get("_range_filled_dates", ())
                )
    want, info, cell_names = {}, {}, {}
    for code, m in prev["modules"].items():
        if not m["assign"]:
            continue                      # a module without any assignment is not rewritten (nothing says where it is)
        if only_modules is not None and code not in only_modules:
            continue
        want[code] = set(m["assign"])
        info[code] = module_name_info(m["task"], env)
        cell_names[code] = dict(m["names"])
    trips = defaultdict(list)
    for t in prev["trips"]:
        if t["flex"].lower() == "flexible":
            trips[t["worker_key"]].append((t["start"], t["end"]))
    return want, prev["warnings"], info, dict(trips), cell_names


def same_day_names(schedule_doc, env_doc, from_date):
    """A day cell holds one text: report lines for the other texts of the same module, worker and day."""
    env = env_doc.get("environment", env_doc)
    names = {w["id"]: w["name"] for w in env.get("worker_list") or []}
    schedule = dict(schedule_doc.get("schedule", schedule_doc))
    schedule["assignment_list"] = [row for row in schedule.get("assignment_list") or []
                                   if str(row.get("plan_flexibility") or "Flexible").casefold() == "flexible"]
    report = []
    for _code, module in sorted(read_prev_flexible(schedule, names)["modules"].items()):
        found = defaultdict(dict)                        # (worker, date) -> {cell name key: cell name}, the last one wins
        for row in module["rows"]:
            text = str(row.get("cell_name") or "").strip()
            worker = name_key(names.get(row.get("worker"), row.get("worker")))
            for item in row.get("work_date_list") or []:
                day = ymd(item.get("date"))
                if text and day and day >= from_date:
                    found[(worker, day)].pop(cell_name_key(text), None)
                    found[(worker, day)][cell_name_key(text)] = text
        for (worker, day), texts in sorted(found.items()):
            *others, kept = texts.values()
            report += [Note(f"CONFLICT: {worker} {day}: two tasks on one day, {kept!r} is written and {lost!r} is not",
                            Problem("dropped", worker=worker, date=day, kept=kept, lost=lost)) for lost in others]
    return report


def drop_filled_days(want, explicit, want_trips, layout, free):
    """A day that is only filled in between the start and end of an assignment is left out of want when the plan has no real
    work there to show: every row of the worker holds something else (free: cells that are about to be emptied), it is the
    first or last day of a flexible trip (FI / FO goes there), or another module has the day in its work dates."""
    listed = {day for days in explicit.values() for day in days}
    travel = {(worker, day) for worker, trips in want_trips.items() for trip in trips for day in trip}
    for code, days in want.items():
        own = layout["old_cells"].get(code, set())
        for worker, day in sorted(days - explicit.get(code, set())):
            col, rows = layout["col_by_date"].get(day), layout["rows_by_worker"].get(worker, ())
            used = bool(col and rows) and all(
                (row, col) in layout["red_grey"]
                or ((row, col) in layout["texts"] and (row, col) not in own and (row, col) not in free) for row in rows)
            if used or (worker, day) in travel or (worker, day) in listed:
                days.discard((worker, day))


def previous_cells(previous_want, previous_names, layout, from_date, implicit_assignments=None):
    """Resolve only the old flexible worker/date cells, never all cells sharing a module code."""
    removable, report = {}, []
    for code, assignments in previous_want.items():
        owned = removable.setdefault(code, set())
        for worker, day in sorted(assignments):
            if day < from_date:
                continue
            col = layout["col_by_date"].get(day)
            rows = layout["rows_by_worker"].get(worker, ())
            expected_name = previous_names.get(code, {}).get((worker, day))
            def is_old(cell):
                named = bool(expected_name) and cell_name_key(layout["texts"].get(cell, "")) == cell_name_key(expected_name)
                if cell in layout["red_grey"]:
                    return named                 # written on a red cell by an earlier run
                return cell in layout["old_cells"].get(code, ()) and (named or not expected_name)

            matches = [(row, col) for row in rows if is_old((row, col))]
            if len(matches) != 1:
                if not matches and (worker, day) in (implicit_assignments or {}).get(code, ()):
                    continue
                report.append(Note(
                    f"CONFLICT: old flexible module {code}, worker {worker}, {day}: "
                    f"expected one unchanged cell, found {len(matches)}",
                    Problem("old_not_found", worker=worker, date=day, lost=code,
                            cell=f"{col_letters(col)}{rows[0]}" if col and rows else "")))
                continue
            owned.add(matches[0])
    return removable, report


def deleted_cells(entries, layout, worker_keys, from_date):
    """Cells of the sheet that still show work that tool 2-4 deleted: {code: {(row, col)}} and report lines.
    entries: assignment entries of 02_DeletedItems.yaml; worker_keys: {worker id: worker key}.  A cell is meant when it is on a
    row of that worker, on one of the deleted days (today or later) and its text still holds the seiban: what the planner wrote
    over meanwhile stays.  Fixed work counts like Flexible work."""
    found, report, gone, unknown = defaultdict(set), [], 0, set()
    for e in entries:
        key = worker_keys.get(e["worker"])
        if key is None:
            unknown.add(e["worker"])
            continue
        holding = layout["old_cells"].get(e["code"], ())
        for day in e["dates"]:
            col = layout["col_by_date"].get(day)
            if col is None or day < from_date:
                continue
            hit = [(row, col) for row in layout["rows_by_worker"].get(key, ()) if (row, col) in holding]
            if hit:
                found[e["code"]].update(hit)
            else:
                gone += 1
    for worker in sorted(unknown, key=str):
        report.append(f"WARN: deleted work of worker id {worker!r}: the worker is not in the EnvConfig, its cells are not emptied")
    if gone:
        report.append(f"INFO: {gone} deleted worker-days no longer hold the seiban in the sheet (already empty or written over): left as they are")
    return dict(found), report


def add_deleted_trips(remove_trips, trips, worker_keys):
    """remove_trips {worker_key: [(start, end)]} plus the trips tool 2-4 deleted (each once; 2-4 lists Flexible trips only); report lines."""
    merged = {k: list(v) for k, v in remove_trips.items()}
    report = []
    for t in trips:
        key = worker_keys.get(t["worker"])
        if key is None:
            report.append(f"WARN: deleted trip of worker id {t['worker']!r} {t['start_date']}..{t['end_date']}: the worker is not in the EnvConfig, "
                          f"its FI / FO are not emptied")
            continue
        pair = (t["start_date"], t["end_date"])
        if pair not in merged.setdefault(key, []):
            merged[key].append(pair)
    return merged, report


def new_module_text(template, code, info):
    """Name written into the cells of a new module, e.g. '{customer}{fab}_{code}_新規' -> 'CustAFabA_530N00000A_新規'."""
    return module_cell_name(code, info, template)


def most_common_module_style(old_cells, cells, style_from=None):
    """Style id of the module bars: the style of module `style_from`, or the most common one among all module cells."""
    pool = old_cells.get(style_from) if style_from else None
    if style_from and not pool:
        raise ValueError(f"--new-module-style-from {style_from}: that module has no cell in the sheet")
    pool = pool or {rc for cs in old_cells.values() for rc in cs}
    styles = Counter(cells[rc][0] for rc in pool if rc in cells and cells[rc][0])
    return styles.most_common(1)[0][0] if styles else DEFAULT_BLANK_STYLE


def mark_donors(layout, cells):
    """{'FI': (row, col), 'FO': (row, col)}: a real FI / FO cell with the most common style (text exactly FI / FO)."""
    out = {}
    for mark in ("FI", "FO"):
        pool = [rc for rc, t in layout["texts"].items() if t.strip().upper() == mark and rc in cells and rc not in layout["red_grey"]]
        if not pool:
            continue
        top = Counter(cells[rc][0] for rc in pool).most_common(1)[0][0]
        out[mark] = next(rc for rc in sorted(pool) if cells[rc][0] == top)
    return out


def _run_write(
    schedule_path: Path,
    env_path: Path,
    su_others_path: Path,
    output_dir: Path,
    flexible_work_path: Path | None,
    *,
    sheet: str,
    from_date: date | None,
    write_report: bool,
    new_module_text_template: str,
    new_module_style_from: str | None,
    write_trips: bool,
    previous_flexible_path: Path | None = None,
    previous_env_path: Path | None = None,
    dry_run: bool = False,
    verbose: bool = False,
    deleted_path: Path | None = None,
    output_name: str | None = None,
) -> WriteResult:
    src = Path(su_others_path)
    out = Path(output_dir) / (output_name or f"{src.stem}_rewritten{src.suffix}")
    if out.resolve() == src.resolve():
        raise ValueError("the output would overwrite the input")
    from_date_text = ymd(from_date) if from_date else date.today().strftime("%Y/%m/%d")
    if from_date_text is None:
        raise ValueError("from_date must be a date")

    env_doc = load_yaml(env_path)
    want_names = [w["name"] for w in env_doc.get("environment", env_doc).get("worker_list") or []]
    schedule_doc = load_yaml(schedule_path)
    want, warns, info, want_trips, cell_names = wanted_cells(schedule_doc, env_doc)
    previous_doc = load_yaml(previous_flexible_path) if previous_flexible_path is not None else {}
    previous_env = load_yaml(previous_env_path) if previous_env_path is not None else env_doc
    fw = None
    listed_modules = set()
    if flexible_work_path:
        fw = load_yaml(flexible_work_path).get("flexible_work") or {}
        listed_modules = set(fw.get("modules") or [])
    old_want, old_warns, _old_info, old_trips, old_names = wanted_cells(
        previous_doc, previous_env, only_modules=listed_modules if fw is not None else None,
        fill_assignment_gaps=False,
    )
    remove_trips = old_trips
    if fw is not None:
        names = {w["id"]: w["name"] for w in env_doc.get("environment", env_doc).get("worker_list") or []}
        allowed_trips = set()
        for trip in fw.get("trips") or []:
            worker = trip.get("worker")
            start, end = ymd(trip.get("start_date")), ymd(trip.get("end_date"))
            if worker not in names or not start or not end:
                raise ValueError(f"Invalid flexible trip removal entry: {trip}")
            allowed_trips.add((name_key(names[worker]), start, end))
        remove_trips = {
            worker: [(start, end) for start, end in trips if (worker, start, end) in allowed_trips]
            for worker, trips in old_trips.items()
            if any((worker, start, end) in allowed_trips for start, end in trips)
        }
    deleted_doc = {"assignments": [], "trips": [], "problems": []}
    deleted_file = Path(deleted_path) if deleted_path else deleted_items.beside(flexible_work_path)
    deleted_report = []
    if deleted_file:
        deleted_doc = deleted_items.read(deleted_file)
        worker_keys = {w["id"]: name_key(w["name"]) for w in env_doc.get("environment", env_doc).get("worker_list") or []}
        remove_trips, trip_notes = add_deleted_trips(remove_trips, deleted_doc["trips"], worker_keys)
        deleted_report = ([f"INFO: {deleted_file.name}: {len(deleted_doc['assignments'])} deleted assignment rows and "
                           f"{len(deleted_doc['trips'])} deleted trips (tool 2-4)"]
                          + [f"WARN: {deleted_file.name}: {problem}" for problem in deleted_doc["problems"]] + trip_notes)
    if verbose:
        print(f"{len(want)} modules with assignments and {sum(len(v) for v in want_trips.values())} "
              "flexible trips in the schedule; reading SU_Others (this takes a while) ...", flush=True)
    plan_days = [d for assignments in (want, old_want) for cells_ in assignments.values() for _wk, d in cells_]
    plan_days += [d for trips in (want_trips, remove_trips) for pairs in trips.values() for pair in pairs for d in pair]
    layout = read_layout(str(src), sheet, extend_to=max(plan_days) if plan_days else None)

    def gap_allowed(worker, day):
        col = layout["col_by_date"].get(day)
        rows = layout["rows_by_worker"].get(worker, ())
        return col is None or not rows or any((row, col) not in layout["red_grey"] for row in rows)

    want, warns, info, want_trips, cell_names = wanted_cells(
        schedule_doc, env_doc, gap_allowed=gap_allowed
    )
    implicit_old_assignments = {}
    old_want, old_warns, _old_info, old_trips, old_names = wanted_cells(
        previous_doc, previous_env, only_modules=listed_modules if fw is not None else None,
        gap_allowed=gap_allowed, implicit_assignments=implicit_old_assignments,
    )
    removable, previous_report = previous_cells(
        old_want, old_names, layout, from_date_text, implicit_assignments=implicit_old_assignments
    )
    if deleted_file:
        gone_cells, gone_report = deleted_cells(deleted_doc["assignments"], layout, worker_keys, from_date_text)
        for code, cells_ in gone_cells.items():
            removable.setdefault(code, set()).update(cells_)
        deleted_report += gone_report

    def blocked(r, c):
        return (r, c) in layout["red_grey"]

    old_trip_cells = set()
    if write_trips and remove_trips:
        old_trip_clears, _old_sets, _old_trip_report = plan_trips(   # its problems are reported by the pass below
            {}, remove_trips, layout["rows_by_worker"], layout["col_by_date"], layout["marks"],
            layout["texts_by_row"], blocked, from_date_text, moves=layout["moves"],
        )
        desired_trip_cells = {
            (row, layout["col_by_date"][day])
            for worker, trips in want_trips.items()
            for trip in trips for day in trip
            if day in layout["col_by_date"]
            for row in layout["rows_by_worker"].get(worker, ())
        }
        old_trip_cells = set(old_trip_clears) - desired_trip_cells
    drop_filled_days(want, wanted_cells(schedule_doc, env_doc, fill_assignment_gaps=False)[0],
                     want_trips if write_trips else {}, layout,
                     free={cell for cells_ in removable.values() for cell in cells_} | old_trip_cells)

    with zipfile.ZipFile(src) as z:
        part = sheet_part_name(z, sheet)
        sheet_xml = z.read(part).decode("utf-8")
    rows, cells = index_sheet(sheet_xml)
    extension, extension_report = None, []
    if layout["extended"]:
        old_columns = {d: c for d, c in layout["col_by_date"].items() if d not in layout["extended"]}
        new_columns, extra_cells = plan_extension(cells, old_columns, layout["date_row"], max(layout["extended"]))
        extension = {"cells": extra_cells, "old_last": max(old_columns.values()), "last": max(new_columns.values())}
        first, last = min(new_columns), max(new_columns)
        extension_report.append(
            f"INFO: the plan runs past the last day of the sheet: {len(new_columns)} day columns added ({first} to {last}, "
            f"{col_letters(new_columns[first])} to {col_letters(new_columns[last])})")
    blank = Counter(cells[(r, c)][0] for rs in layout["rows_by_worker"].values() for r in rs for c in layout["date_cols"]
                    if (r, c) in cells and cells[(r, c)][0] and (r, c) not in layout["texts"] and (r, c) not in layout["red_grey"])
    blank_style = blank.most_common(1)[0][0] if blank else DEFAULT_BLANK_STYLE

    new_style = most_common_module_style(layout["old_cells"], cells, new_module_style_from)
    new_modules = {code: (new_module_text(new_module_text_template, code, info.get(code, {})), new_style)
                   for code in want if not layout["old_cells"].get(code)}
    clears, sets, report = plan_changes(
        layout["old_cells"], want, layout["rows_by_worker"], layout["col_by_date"],
        empty=lambda r, c: (r, c) not in layout["texts"] or (r, c) in old_trip_cells,
        blocked=blocked, from_date=from_date_text,
        new_modules=new_modules, names=cell_names, text_of=lambda r, c: layout["texts"].get((r, c)),
        removable_cells=removable)
    no_name = sorted(code for code in want if not cell_names.get(code))
    if no_name:
        report.append(f"INFO: no cell_name in the schedule rows of {', '.join(no_name)}: the text of a real cell of the module is "
                      f"copied (or the name is made from fab and customer for a new module)")
    report = ([f"WARN: {warning}" for warning in warns]
              + [Note(f"CONFLICT: previous flexible schedule: {warning}; check --prev-env",
                      Problem("previous_warning", lost=warning)) for warning in old_warns]
              + deleted_report + previous_report + extension_report + same_day_names(schedule_doc, env_doc, from_date_text)
              + report)
    if listed_modules:
        for code in sorted(listed_modules - set(want)):
            report.append(f"INFO: module {code} is in FlexibleWork but has no new assignment: only its previous flexible cells are removed")
        for code in sorted(set(want) - listed_modules):
            report.append(f"INFO: module {code} is in the schedule but not in FlexibleWork (new this week)")
    trip_clears, trip_sets, trip_report = [], [], []
    donors = {}
    if write_trips and (want_trips or remove_trips):
        donors = mark_donors(layout, cells)
        if len(donors) < 2:
            trip_report.append(Note("CONFLICT: the sheet has no plain FI / FO cell to copy the style from",
                                    Problem("no_style", lost="FI/FO", count=sum(len(v) for v in want_trips.values()))))
        else:
            cleared_modules = {(r, c) for _code, r, c in clears}
            date_columns = layout["col_by_date"]
            trip_texts = {
                row: {day: text for day, text in texts.items() if (row, date_columns[day]) not in cleared_modules}
                for row, texts in layout["texts_by_row"].items()
            }
            planned = {(r, c): code for code, r, c, _donor in sets}
            for code, assignments in want.items():
                kept = (layout["old_cells"].get(code, set()) | removable.get(code, set())) - cleared_modules
                for worker, day in assignments:
                    for row in layout["rows_by_worker"].get(worker, ()):
                        if day >= from_date_text and (row, date_columns.get(day)) in kept:
                            planned.setdefault((row, date_columns[day]), code)
            trip_clears, trip_sets, trip_report = plan_trips(
                want_trips, remove_trips, layout["rows_by_worker"], layout["col_by_date"], layout["marks"],
                trip_texts, blocked, from_date_text, moves=layout["moves"], planned=planned)
    report += trip_report
    clears = clears + [("FI/FO", r, c) for r, c in trip_clears]
    for r, c, mark in trip_sets:
        text = MOVE_TEXT if mark == "FO/FI" else mark
        own_style = (r, c) in layout["marks"] or (r, c) in layout["moves"] or (r, c) in layout["red_grey"]
        if own_style and (r, c) in cells and cells[(r, c)][0]:
            donor = ("named", text, (r, c))             # the cell keeps its look; a red / grey cell stays red / grey
        elif mark == "FO/FI":
            donor = ("named", text, donors["FO"])
        else:
            donor = donors[mark]
        sets.append(("FI/FO", r, c, donor))
    first_sets = {}                              # one text per cell: the module rows come first
    for change in sets:
        holder = first_sets.setdefault(change[1:3], change)
        if holder is not change:
            code, r, c, _donor = change
            report.append(Note(f"CONFLICT: {col_letters(c)}{r}: {holder[0]} and {code} target the same cell, {holder[0]} is written",
                               Problem("dropped", cell=f"{col_letters(c)}{r}", kept=holder[0], lost=code)))
    sets = list(first_sets.values())
    per = defaultdict(lambda: [0, 0])
    for code, _r, _c in clears:
        per[code][0] += 1
    for code, _r, _c, _dn in sets:
        per[code][1] += 1
    per_trip = per.pop("FI/FO", [0, 0])
    lines = [f"write_su_others report (from {from_date_text}, sheet {sheet})",
             f"{len(clears) - per_trip[0]} module cells emptied, {len(sets) - per_trip[1]} module cells filled, "
             f"{sum(1 for r in report if r.startswith('CONFLICT'))} conflicts "
             f"(FI/FO: {per_trip[0]} emptied, {per_trip[1]} written)", ""]
    lines += [f"module {code}: {a} cells emptied, {b} cells filled" for code, (a, b) in sorted(per.items())]
    lines += [""] + report
    # every cell that is written or emptied, with the worker and the date, to find the changes in Excel (Ctrl+G, cell address)
    name_of_row = {r: wk for wk, rs in layout["rows_by_worker"].items() for r in rs}
    date_of_col = {c: dt for dt, c in layout["col_by_date"].items()}
    display = {name_key(n): n for n in want_names}
    lines += ["", "CELLS (cell, worker, date, what)"]
    for code, r, c in clears:
        lines.append(f"EMPTIED {col_letters(c)}{r}\t{display.get(name_of_row.get(r), name_of_row.get(r))}\t{date_of_col.get(c)}\t{code}")
    for code, r, c, dn in sets:
        what = dn[1] if dn[0] in ("new", "named") else layout["texts"].get(dn, "")
        lines.append(f"WRITTEN {col_letters(c)}{r}\t{display.get(name_of_row.get(r), name_of_row.get(r))}\t{date_of_col.get(c)}\t{what}")
    if verbose:
        print("\n".join(lines[:2]))

    report_path = out.with_suffix(".txt") if write_report and not dry_run else None
    result = WriteResult(
        output_path=out,
        report_path=report_path,
        warning_count=sum(line.startswith("WARN:") for line in report),
        conflict_count=sum(line.startswith("CONFLICT") for line in report),
        problems=tuple(dict.fromkeys(
            replace(line.problem, worker=display.get(line.problem.worker, line.problem.worker))
            for line in report if isinstance(line, Note))),
    )
    if dry_run:
        return result

    out.parent.mkdir(parents=True, exist_ok=True)
    new_cells = rewrite(str(src), str(out), sheet, layout, clears, sets, sheet_xml, rows, cells, blank_style, extension)
    problems = verify(str(src), str(out), sheet, new_cells, extension)
    if problems:
        raise WriteVerificationError("; ".join(problems[:5]))
    if report_path:
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def write_su_others(
    schedule_path: Path,
    env_path: Path,
    su_others_path: Path,
    output_dir: Path,
    flexible_work_path: Path | None,
    *,
    sheet: str = "予定表_2026",
    from_date: date | None = None,
    write_report: bool = False,
    previous_flexible_path: Path | None = None,
    previous_env_path: Path | None = None,
    deleted_path: Path | None = None,
    output_name: str | None = None,
) -> WriteResult:
    """Excelへ計画を反映し、出力先と警告・競合数を返す。
    deleted_path: 02_DeletedItems.yaml of tool 2-4; omitted, it is taken from the folder of flexible_work_path when it is there.
    output_name: file name of the new workbook (with extension); omitted it is <input name>_rewritten<extension>."""
    return _run_write(
        schedule_path,
        env_path,
        su_others_path,
        output_dir,
        flexible_work_path,
        sheet=sheet,
        from_date=from_date,
        write_report=write_report,
        new_module_text_template=DEFAULT_CELL_NAME_TEMPLATE,
        new_module_style_from=None,
        write_trips=True,
        previous_flexible_path=previous_flexible_path,
        previous_env_path=previous_env_path,
        deleted_path=deleted_path,
        output_name=output_name,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Weekly planning 3-3: write the flexible schedule back into a copy of SU_Others.")
    ap.add_argument("--schedule", required=True, help="schedule of the flexible modules (FlexibleSchedule / Timefold result Schedule.yaml)")
    ap.add_argument("--env", required=True, help="EnvConfig.yaml that belongs to the schedule (worker names)")
    ap.add_argument("--prev-flexible", default=None,
                    help="previous FlexibleSchedule.yaml; omitted or empty means no old cells may be removed")
    ap.add_argument("--prev-env", default=None,
                    help="previous EnvConfig for old worker IDs (default: --env)")
    ap.add_argument("--su-others", required=True, help="old SU_Others workbook (.xlsm) (only read)")
    ap.add_argument("--out-dir", required=True, help="folder for the new workbook")
    ap.add_argument("--flexible-work", default=None,
                    help="FlexibleWork.yaml: limits which previous flexible modules/trips may be removed; "
                         "does not limit newly placed modules")
    ap.add_argument("--deleted", default=None,
                    help=f"{deleted_items.FILE_NAME} of tool 2-4: the work and trips deleted for the pink rows are emptied in the sheet "
                         f"(default: the file of that name in the folder of --flexible-work, if there is one)")
    ap.add_argument("--new-module-text", default=DEFAULT_CELL_NAME_TEMPLATE,
                    help="text of the cells of a module that has no cell in the sheet and no cell_name in the schedule rows; "
                         "{customer} {fab} {code} {description} (default '{customer}{fab}_{code}_新規')")
    ap.add_argument("--new-module-style-from", default=None,
                    help="module code whose cell style is used for new modules (default: the most common module style of the sheet)")
    ap.add_argument("--no-trips", action="store_true", help="do not write FI/FO")
    ap.add_argument("--sheet", default="予定表_2026", help="task sheet of SU_Others")
    ap.add_argument("--from-date", default=None, help="YYYY/MM/DD; cells before it are never touched (default: today)")
    ap.add_argument("--report", action="store_true", help="also write <name>_rewritten.txt with every change and conflict")
    ap.add_argument("--dry-run", action="store_true", help="only print the plan, write nothing")
    args = ap.parse_args(argv)
    src = Path(args.su_others)
    out = Path(args.out_dir) / f"{src.stem}_rewritten{src.suffix}"
    if out.resolve() == src.resolve():
        ap.error("the output would overwrite the input")
    from_date = ymd(args.from_date) if args.from_date else None
    if args.from_date and from_date is None:
        ap.error("--from-date must look like 2026/10/01")
    parsed_from_date = date.fromisoformat(from_date.replace("/", "-")) if from_date else None

    try:
        outcome = _run_write(
            Path(args.schedule),
            Path(args.env),
            Path(args.su_others),
            Path(args.out_dir),
            Path(args.flexible_work) if args.flexible_work else None,
            sheet=args.sheet,
            from_date=parsed_from_date,
            write_report=args.report,
            new_module_text_template=args.new_module_text,
            new_module_style_from=args.new_module_style_from,
            write_trips=not args.no_trips,
            previous_flexible_path=Path(args.prev_flexible) if args.prev_flexible else None,
            previous_env_path=Path(args.prev_env) if args.prev_env else None,
            dry_run=args.dry_run,
            deleted_path=Path(args.deleted) if args.deleted else None,
            verbose=True,
        )
    except WriteVerificationError as exc:
        print(f"VERIFY FAILED: {exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    print(f"written {outcome.output_path}")
    if outcome.conflict_count:
        print(f"{outcome.conflict_count} conflicts: cells were written over or left out (--report lists them)")
    print("check: only the sheet cells listed in the plan differ; all other parts of the file are byte-identical")
    if outcome.report_path:
        print(f"report {outcome.report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())