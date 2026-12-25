"""Tests of the decisions and the assembly of prepare_schedule.py (no Excel files needed).

Run from the tool folder:   python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # weekly_planning/ (common)
import prepare_schedule as ps   # noqa: E402
from common.cell_names import module_cell_name, module_name_info   # noqa: E402
from common.seiban_list import Template, TemplateOp   # noqa: E402
from common.flexible_schedule import read_prev_flexible   # noqa: E402
from common.text import name_key, tool_code   # noqa: E402
from common.yaml_io import dump_yaml, load_yaml   # noqa: E402

CODE_A = "530N00001A"   # stays flexible
CODE_B = "530N00002A"   # planner moved a bar
CODE_C = "530N00003A"   # finished before today
CODE_D = "530N00004A"   # not a module of last week (new in the sheet)


def module(mid, code, fab="f1", ops=("p2o1",)):
    return {"id": mid, "name": code, "workflow": "wf_tool", "fab": fab, "description": None,
            "phase_task_list": [{"id": f"{mid}p2", "name": "HW", "phase": "p2", "start_date": "2026/10/01",
                                 "end_date": "2026/12/31",
                                 "operation_task_list": [{"id": f"{mid}{op}", "operation": op, "name": op,
                                                          "workload_hours": 100} for op in ops]}]}


def row(worker, op_task, days, flex="Flexible"):
    return {"worker": worker, "operation_task": op_task, "start_date": days[0], "end_date": days[-1],
            "work_date_list": [{"date": d, "hour": 10} for d in days], "plan_flexibility": flex}


def prev_env():
    return {"environment": {
        "workflow_list": [{"id": "wf_tool", "name": "Tool", "phase_list": [
            {"id": "p2", "name": "HW", "operation_list": [
                {"id": "p2o1", "name": "Mech", "work_hours": [10], "min_worker_num": 1, "max_worker_num": 8}]}]},
            {"id": "wf1", "name": "wf1", "phase_list": [        # a workflow made by tool 2-4: skills follow the work NAME
                {"id": "wf1p1", "name": "p1", "operation_list": [
                    {"id": "wf1p1o1", "name": "Mech", "work_hours": [10], "min_worker_num": 2, "max_worker_num": 4},
                    {"id": "wf1p1o2", "name": "QC", "work_hours": [10], "min_worker_num": 1, "max_worker_num": 2}]}]}],
        "fab_list": [{"id": "f1", "name": "FabA", "region": "r1", "customer_company": "c1", "unavailable_dates": []}],
        "region_list": [{"id": "r1", "name": "RegionA", "max_stay_on": 80, "max_annual_stay": 240,
                         "stay_off_interval": 3, "unavailable_dates": []}],
        "customer_company_list": [{"id": "c1", "name": "CustA", "unavailable_dates": []}],
        "worker_company_list": [{"id": "wc1", "name": "CompanyA", "annual_overtime_limit": 10000,
                                 "monthly_overtime_limit": 10000, "unavailable_dates": []}],
        "transite_day_map": [], "affinity_tag": [{"id": "wct1", "weight": 2}],
        "worker_list": [
            {"id": "w007", "name": "山田 太郎", "worker_company": "wc1", "is_manager": True, "skill_map": {"p2o1": 3},
             "worker_type_by_operation": {"p2o1": "regular"}, "fab_suitability_map": [{"kind": "region", "suitability": {"r1": 2}}],
             "unavailable_dates": [], "affinity": ["wct1"]},
            {"id": "w008", "name": "佐藤 花子", "worker_company": "wc1", "is_manager": False, "skill_map": {"p2o1": 2},
             "worker_type_by_operation": {"p2o1": "spot"}, "fab_suitability_map": [], "unavailable_dates": [],
             "affinity": ["wct1"]}]}}


def prev_flexible():
    return {"schedule": {
        "plan_range": {"start_date": "2026/10/01", "end_date": "2026/12/31"},
        "workflow_task_list": [module("e1", CODE_A), module("e2", CODE_B), module("e3", CODE_C)],
        "assignment_list": [
            row("w007", "e1p2o1", ["2026/10/20", "2026/10/21", "2026/10/22"]),
            row("w008", "e2p2o1", ["2026/10/20", "2026/10/21"]),
            row("w007", "e3p2o1", ["2026/09/01", "2026/09/02"]),
            {"worker": "w007", "operation_task": "misc_other_1", "start_date": "2026/10/01", "end_date": "2026/10/01",
             "work_date_list": [{"date": "2026/10/01", "hour": 10}], "plan_flexibility": "Fixed"}],
        "trip_list": [{"worker": "w007", "trips": [
            {"start_date": "2026/10/19", "end_date": "2026/10/23", "region": "r1", "plan_flexibility": "Flexible", "description": None},
            {"start_date": "2026/11/10", "end_date": "2026/11/14", "region": "r1", "plan_flexibility": "Flexible", "description": None}]}]}}


def sheet(**over):
    k1, k2 = name_key("山田 太郎"), name_key("佐藤 花子")
    s = {
        "workers": [
            {"name": "山田 太郎", "company_name": "CompanyA", "is_manager": True, "work_skills": {"Mech": 3, "Elec": 2, "QC": 1},
             "worker_type": "regular", "unavailable": ["2026/10/30"], "description": None},
            {"name": "佐藤 花子", "company_name": "CompanyA", "is_manager": False, "work_skills": {"Mech": 2},
             "worker_type": "spot", "unavailable": [], "description": None},
            {"name": "鈴木 一郎", "company_name": "CompanyB", "is_manager": False, "work_skills": {}, "worker_type": "spot",
             "unavailable": [], "description": None}],
        "date_map": {
            (k1, "2026/10/20"): CODE_A, (k1, "2026/10/21"): CODE_A, (k1, "2026/10/22"): CODE_A,   # unchanged
            (k2, "2026/10/20"): CODE_B, (k2, "2026/10/22"): CODE_B,                                  # moved (21 -> 22)
            (k1, "2026/09/01"): CODE_C, (k1, "2026/09/02"): CODE_C,                                  # finished
            (k2, "2026/10/05"): "training",
            (k2, "2026/10/06"): "training",
            (k1, "2026/12/01"): CODE_D + " new tool"},
        "personal_map": {(k2, "2026/10/07"): "PB"},
        "color_map": {(k2, "2026/10/05"): "FFFF00"},
        "fifo": {k1: {"2026/10/19": "FI", "2026/10/23": "FO",       # same as the flexible trip -> stays flexible
                      "2026/11/09": "FI", "2026/11/15": "FO",       # FO moved -> Fixed trip
                      "2026/12/01": "FI", "2026/12/03": "FO"}},     # new -> Fixed trip
        "plan_range": {"start_date": "2026/01/01", "end_date": "2027/03/31"},
    }
    s.update(over)
    return s


SEIBAN = {CODE_A: {"customer": "CustA", "fab": "FabA", "region": "RegionA"},
          CODE_D: {"customer": "CustB", "fab": "FabB", "region": "RegionB"}}


class MiscRowsSplit(unittest.TestCase):
    """A misc bar is cut into several assignment rows where the same worker has another task in between."""

    K1, K2 = name_key("山田 太郎"), name_key("佐藤 花子")

    def rows_of(self, name, date_map=None, personal_map=None):
        data = sheet()
        data["date_map"].update(date_map or {})
        data["personal_map"].update(personal_map or {})
        sch = ps.prepare(prev_flexible(), prev_env(), data, SEIBAN, "2026/10/10",
                         default_trip_region=ps.NEUTRAL_REGION_ID)["schedule"]["schedule"]
        ids = [t["id"] for t in sch["misc_task_list"] if t["name"] == name]
        self.assertEqual(1, len(ids), f"one misc task named {name}")
        rows = [r for r in sch["assignment_list"] if r["operation_task"] == ids[0]]
        for r in rows:
            worked = [d["date"] for d in r["work_date_list"]]
            self.assertEqual((worked[0], worked[-1], "Fixed"), (r["start_date"], r["end_date"], r["plan_flexibility"]))
        return [[d["date"][5:] for d in r["work_date_list"]] for r in rows]

    def cells(self, worker, text, *dates):
        return {(worker, f"2026/{d}"): text for d in dates}

    def test_another_misc_task_in_between_cuts_the_bar(self):
        date_map = {**self.cells(self.K2, "audit", "11/02", "11/03", "11/05", "11/06"),
                    **self.cells(self.K2, "meeting", "11/04")}
        self.assertEqual([["11/02", "11/03"], ["11/05", "11/06"]], self.rows_of("audit", date_map))

    def test_personal_business_in_between_cuts_the_bar(self):
        self.assertEqual([["11/02"], ["11/06"]],
                         self.rows_of("audit", self.cells(self.K2, "audit", "11/02", "11/06"),
                                      self.cells(self.K2, "leave", "11/04")))

    def test_a_personal_business_bar_is_cut_by_a_task_too(self):
        self.assertEqual([["11/02"], ["11/06"]],
                         self.rows_of("leave", self.cells(self.K2, "meeting", "11/04"),
                                      self.cells(self.K2, "leave", "11/02", "11/06")))

    def test_work_of_a_flexible_module_in_between_cuts_the_bar(self):
        # CODE_A stays flexible: 山田 works on it 10/20 - 10/22
        self.assertEqual([["10/19"], ["10/23"]], self.rows_of("audit", self.cells(self.K1, "audit", "10/19", "10/23")))

    def test_empty_days_alone_do_not_cut_the_bar(self):
        self.assertEqual([["11/02", "12/15"]], self.rows_of("audit", self.cells(self.K2, "audit", "11/02", "12/15")))

    def test_the_task_of_another_worker_does_not_cut_the_bar(self):
        date_map = {**self.cells(self.K2, "audit", "11/02", "11/06"), **self.cells(self.K1, "meeting", "11/04")}
        self.assertEqual([["11/02", "11/06"]], self.rows_of("audit", date_map))


class Decisions(unittest.TestCase):
    def test_unchanged_module_stays_flexible_changed_and_finished_become_fixed(self):
        prev = read_prev_flexible(prev_flexible(), {"w007": "山田 太郎", "w008": "佐藤 花子"})
        cells = {}
        for (wk, d), t in sheet()["date_map"].items():
            c = tool_code(t)
            if c:
                cells.setdefault(c, set()).add((wk, d))
        flexible, fixed = ps.decide_modules(prev["modules"], cells, "2026/10/10")
        self.assertEqual([CODE_A], flexible)
        self.assertIn("assignment changed", fixed[CODE_B])
        self.assertIn("1 worker-days", fixed[CODE_B])
        self.assertNotIn(CODE_A, fixed)
        # C is unchanged in the sheet but all its work ended before today
        self.assertIn("finished before today", fixed[CODE_C])

    def test_module_removed_from_the_sheet_is_fixed(self):
        prev = read_prev_flexible(prev_flexible(), {"w007": "山田 太郎", "w008": "佐藤 花子"})
        flexible, fixed = ps.decide_modules(prev["modules"], {}, "2026/10/10")
        self.assertEqual([], flexible)
        self.assertEqual({CODE_A, CODE_B, CODE_C}, set(fixed))

    def test_a_module_without_assignments_and_without_bars_stays_flexible(self):
        flexible, fixed = ps.decide_modules({CODE_A: {"assign": set(), "last": None}}, {}, "2026/10/10")
        self.assertEqual(([CODE_A], {}), (flexible, fixed))

    def test_a_module_without_assignments_but_with_bars_is_fixed(self):
        flexible, fixed = ps.decide_modules({CODE_A: {"assign": set(), "last": None}},
                                            {CODE_A: {("k", "2026/10/20")}}, "2026/10/10")
        self.assertEqual([], flexible)
        self.assertIn(CODE_A, fixed)

    def test_sheet_cells_already_held_as_misc_task_of_the_module_are_not_a_change(self):
        # decoder7 turns outlier cells of a module into a misc task named after the module: same data must stay flexible
        cell = {(name_key("山田 太郎"), "2026/10/20")}
        prev = {CODE_A: {"assign": set(), "last": None}}
        flexible, fixed = ps.decide_modules(prev, {CODE_A: cell}, "2026/10/10", {CODE_A: cell})
        self.assertEqual([CODE_A], flexible)
        flexible, fixed = ps.decide_modules(prev, {CODE_A: cell}, "2026/10/10", {CODE_A: set()})
        self.assertIn(CODE_A, fixed)

    def test_read_prev_flexible_collects_misc_cells_by_module_code(self):
        doc = prev_flexible()
        doc["schedule"]["misc_task_list"] = [{"id": "misc_other_9", "name": f"CustAFabA_ModelA_{CODE_D}_新規", "region": "r_other"}]
        doc["schedule"]["assignment_list"].append(
            {"worker": "w007", "operation_task": "misc_other_9", "start_date": "2026/10/02", "end_date": "2026/10/02",
             "work_date_list": [{"date": "2026/10/02", "hour": 10}], "plan_flexibility": "Fixed"})
        prev = read_prev_flexible(doc, {"w007": "山田 太郎", "w008": "佐藤 花子"})
        self.assertEqual({CODE_D: {(name_key("山田 太郎"), "2026/10/02")}}, prev["misc_cover"])

    def test_trips_kept_changed_and_fixed(self):
        prev = read_prev_flexible(prev_flexible(), {"w007": "山田 太郎", "w008": "佐藤 花子"})
        k1 = name_key("山田 太郎")
        dec = ps.decide_trips(prev["trips"], {k1: [("2026/10/19", "2026/10/23"), ("2026/11/09", "2026/11/15"),
                                                   ("2026/12/01", "2026/12/03")]})
        self.assertEqual([("2026/10/19", "2026/10/23")], [(t["start"], t["end"]) for t in dec["kept"]])
        self.assertEqual([("2026/11/10", "2026/11/14")], [(t["start"], t["end"]) for t in dec["changed"]])
        self.assertEqual([("2026/11/09", "2026/11/15"), ("2026/12/01", "2026/12/03")], [(s, e) for _, s, e, _ in dec["fixed"]])

    def test_prev_fixed_trip_whose_cells_are_still_there_stays_fixed_with_its_region(self):
        prev_trips = [{"worker_key": "k", "worker_id": "w1", "start": "2026/10/01", "end": "2026/10/05",
                       "region": "r9", "flex": "Fixed"}]
        dec = ps.decide_trips(prev_trips, {"k": [("2026/10/01", "2026/10/05")]})
        self.assertEqual([("k", "2026/10/01", "2026/10/05", "r9")], dec["fixed"])
        self.assertEqual([], dec["kept"] + dec["changed"])

    def test_trip_region_from_the_modules_between_fi_and_fo(self):
        days = {"k": {"2026/10/02": "M1", "2026/10/03": "M1", "2026/10/04": "M2", "2026/10/09": "M3"}}
        self.assertEqual(("r1", None), ps.infer_trip_region("k", "2026/10/01", "2026/10/05", {"k": {"2026/10/02": "M1"}}, {"M1": "r1"}))
        region, note = ps.infer_trip_region("k", "2026/10/01", "2026/10/05", days, {"M1": "r1", "M2": "r2"})
        self.assertEqual("r1", region)
        self.assertIn("several regions", note)
        self.assertEqual(None, ps.infer_trip_region("k", "2026/10/01", "2026/10/05", days, {})[0])

    def test_trip_region_falls_back_to_a_fab_name_in_the_label_and_never_guesses_between_regions(self):
        texts = {"k": {"2026/10/02": "CustAFabC_P3A_新規", "2026/10/09": "FabB other"}}
        fab_region = {"FABC": "r2", "FABB": "r3", "F2": "r9"}
        region, note = ps.infer_trip_region("k", "2026/10/01", "2026/10/05", {}, {}, texts, fab_region)
        self.assertEqual("r2", region)
        self.assertIn("fab name in the bar label", note)
        # both FabC (r2) and FabB (r3) inside -> no guess
        region, note = ps.infer_trip_region("k", "2026/10/01", "2026/10/12", {}, {}, texts, fab_region)
        self.assertIsNone(region)
        self.assertIn("several regions", note)
        # a module code of a known region wins over the label
        region, _ = ps.infer_trip_region("k", "2026/10/01", "2026/10/05", {"k": {"2026/10/03": "M1"}}, {"M1": "r7"}, texts, fab_region)
        self.assertEqual("r7", region)

    def test_fab_name_regions_skips_short_ambiguous_and_neutral_names(self):
        env = {"fab_list": [{"name": "FabC", "region": "r2"}, {"name": "FabC", "region": "r3"}, {"name": "FabA", "region": "r1"},
                            {"name": "S3", "region": "r1"}, {"name": "Other", "region": "r_other"}, {"name": "FabD", "region": "r1"}]}
        self.assertEqual({"FABA": "r1", "FABD": "r1"}, ps.fab_name_regions(env))


class ContinuedBars(unittest.TestCase):
    def test_the_number_of_blank_cells_read_as_part_of_a_bar_is_reported(self):
        out = ps.prepare(prev_flexible(), prev_env(), sheet(continued_cells=7), SEIBAN, "2026/10/10")
        self.assertIn("INFO: 7 blank cells with the same fill colour as the cell before them were read as part of that bar "
                      "(a bar written in its first cell only)", out["report"])
        quiet = ps.prepare(prev_flexible(), prev_env(), sheet(), SEIBAN, "2026/10/10")
        self.assertFalse([line for line in quiet["report"] if "blank cells" in line])


class PaintedCellsAfterFi(unittest.TestCase):
    """FI followed by painted cells without text: the cells are a misc task, and the trip lasts as long as the bar."""

    def setUp(self):
        k1 = name_key("山田 太郎")
        bar = {(k1, d): "FCA2A2" for d in days("2026/12/14", "2026/12/18")}
        self.out = ps.prepare(prev_flexible(), prev_env(),
                              sheet(date_map=bar, color_map=dict(bar), personal_map={}, fifo={k1: {"2026/12/13": "FI"}},
                                    fi_bar_cells=5, blank_bar_cells=set(bar)),
                              SEIBAN, "2026/10/10", default_trip_region=ps.NEUTRAL_REGION_ID)
        self.sch = self.out["schedule"]["schedule"]

    def test_the_cells_are_a_misc_task_named_by_the_colour_with_a_fixed_row(self):
        task = next(t for t in self.sch["misc_task_list"] if t["name"] == "FCA2A2")
        self.assertEqual(("misc_other_1", "r_other", "FCA2A2"), (task["id"], task["region"], task["color_code"]))
        row_ = next(r for r in self.sch["assignment_list"] if r["operation_task"] == task["id"])
        self.assertEqual(("w007", "2026/12/14", "2026/12/18", "Fixed"),
                         (row_["worker"], row_["start_date"], row_["end_date"], row_["plan_flexibility"]))
        self.assertEqual(days("2026/12/14", "2026/12/18"), [d["date"] for d in row_["work_date_list"]])

    def test_the_trip_ends_with_the_bar_instead_of_on_its_first_day(self):
        trips = next(t for t in self.sch["trip_list"] if t["worker"] == "w007")["trips"]
        self.assertIn(("2026/12/13", "2026/12/18"), [(t["start_date"], t["end_date"]) for t in trips])

    def test_it_is_reported(self):
        self.assertTrue([line for line in self.out["report"] if "5 painted cells without any text after an FI" in line])


class PaintedCellsBeforeFo(unittest.TestCase):
    """Painted cells without text followed by FO: the cells are a misc task, and the trip starts with the bar."""

    def setUp(self):
        k1 = name_key("山田 太郎")
        bar = {(k1, d): "FCA2A2" for d in days("2026/12/14", "2026/12/18")}
        self.out = ps.prepare(prev_flexible(), prev_env(),
                              sheet(date_map=bar, color_map=dict(bar), personal_map={}, fifo={k1: {"2026/12/19": "FO"}},
                                    fo_bar_cells=5, blank_bar_cells=set(bar)),
                              SEIBAN, "2026/10/10", default_trip_region=ps.NEUTRAL_REGION_ID)
        self.sch = self.out["schedule"]["schedule"]

    def test_the_trip_starts_with_the_bar_instead_of_on_the_fo_day(self):
        trips = next(t for t in self.sch["trip_list"] if t["worker"] == "w007")["trips"]
        self.assertIn(("2026/12/14", "2026/12/19"), [(t["start_date"], t["end_date"]) for t in trips])

    def test_it_is_reported(self):
        self.assertTrue([line for line in self.out["report"] if "5 painted cells without any text before an FO" in line])


class ColourCodeNames(unittest.TestCase):
    """The name of a bar without text is a colour code, so no fab name may be found in it."""

    def trip_region(self, label, blank):
        k1 = name_key("山田 太郎")
        env = prev_env()
        env["environment"]["fab_list"].append({"id": "f9", "name": "F15", "region": "r1", "customer_company": "c1",
                                               "unavailable_dates": []})
        cells = {(k1, d): label for d in days("2026/12/14", "2026/12/18")}
        out = ps.prepare(prev_flexible(), env,
                         sheet(date_map=cells, personal_map={}, fifo={k1: {"2026/12/13": "FI", "2026/12/19": "FO"}},
                               blank_bar_cells=set(cells) if blank else set()),
                         SEIBAN, "2026/10/10", default_trip_region=ps.NEUTRAL_REGION_ID)
        trips = next(t for t in out["schedule"]["schedule"]["trip_list"] if t["worker"] == "w007")["trips"]
        return next(t["region"] for t in trips if t["start_date"] == "2026/12/13")

    def test_a_colour_code_that_contains_a_fab_name_does_not_give_the_trip_a_region(self):
        self.assertEqual(ps.NEUTRAL_REGION_ID, self.trip_region("FF15A0", blank=True))

    def test_a_fab_name_written_by_the_planner_still_does(self):
        self.assertEqual("r1", self.trip_region("F15 work", blank=False))


class BarsOfTheWorkbook(unittest.TestCase):
    def test_read_sheet_books_the_bar_before_fo_and_counts_it(self):
        import tempfile
        import warnings
        from datetime import datetime, timedelta
        from openpyxl import Workbook
        from openpyxl.styles import PatternFill

        wb = Workbook()
        ws = wb.active
        ws.title = "予定表_2026"
        ws.cell(2, 1, "企業名")
        ws.cell(2, 2, "姓名")
        ws.cell(3, 1, "CompanyA")
        ws.cell(3, 2, "山田 太郎")
        for n in range(4):
            ws.cell(1, 3 + n, datetime(2026, 12, 14) + timedelta(n))
        for column in (4, 5):
            ws.cell(3, column).fill = PatternFill(fill_type="solid", fgColor="FFFCA2A2")
        ws.cell(3, 6, "FO")
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "su.xlsx")
            wb.save(path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                read = ps.read_sheet(path, ["予定表_2026"], None)
        k1 = name_key("山田 太郎")
        self.assertEqual({(k1, "2026/12/15"): "FCA2A2", (k1, "2026/12/16"): "FCA2A2"}, read["date_map"])
        self.assertEqual({(k1, "2026/12/15"), (k1, "2026/12/16")}, read["blank_bar_cells"])
        self.assertEqual(2, read["fo_bar_cells"])
        self.assertEqual({k1: {"2026/12/17": "FO"}}, read["fifo"])


def days(first, last):
    from datetime import date, timedelta
    a, b = date(*map(int, first.split("/"))), date(*map(int, last.split("/")))
    return [(a + timedelta(n)).strftime("%Y/%m/%d") for n in range((b - a).days + 1)]


class CellsPastTheLastDate(unittest.TestCase):
    def test_read_sheet_reads_the_columns_after_the_last_date_as_the_following_days(self):
        import tempfile
        import warnings
        from datetime import datetime, timedelta
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.title = "予定表_2026"
        ws.cell(2, 1, "企業名")
        ws.cell(2, 2, "姓名")
        ws.cell(3, 1, "CompanyA")
        ws.cell(3, 2, "山田 太郎")
        for n in range(2):
            ws.cell(1, 3 + n, datetime(2026, 12, 14) + timedelta(n))     # dates for 12/14 and 12/15 only
        for column in (3, 4, 5, 6):
            ws.cell(3, column, "work")                                   # the bar goes on to 12/17
        ws.cell(3, 8, "FO")                                              # 12/19
        ws.cell(2, 10, "備考")                                           # a headed column is not a day
        ws.cell(3, 10, "note")
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "su.xlsx")
            wb.save(path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                read = ps.read_sheet(path, ["予定表_2026"], None)
        k1 = name_key("山田 太郎")
        self.assertEqual([(k1, f"2026/12/{n}") for n in (14, 15, 16, 17)], sorted(read["date_map"]))
        self.assertEqual({k1: {"2026/12/19": "FO"}}, read["fifo"])
        self.assertEqual("2026/12/15", read["plan_range"]["end_date"])   # the calendar itself still ends on its last date


class MoveCells(unittest.TestCase):
    """移動 is a day of travel. It is read as FO + FI only where one trip really ends and the next one starts."""

    def prepare(self, cells, fifo, moves):
        k1 = name_key("山田 太郎")
        s = sheet(date_map={(k1, d): text for d, text in cells.items()}, personal_map={}, fifo={k1: fifo},
                  moves={k1: set(moves)})
        out = ps.prepare(prev_flexible(), prev_env(), s, SEIBAN, "2026/10/10", default_trip_region=ps.NEUTRAL_REGION_ID)
        schedule = out["schedule"]["schedule"]
        found = next(t for t in schedule["trip_list"] if t["worker"] == "w007")["trips"]
        move_tasks = [t for t in schedule["misc_task_list"] if t["name"] == "移動"]
        return [(t["start_date"], t["end_date"]) for t in found], move_tasks

    def test_the_start_of_a_flexible_trip_of_last_week_splits_the_trip(self):
        trips, move_tasks = self.prepare({"2026/10/19": "移動"}, {"2026/10/12": "FI", "2026/10/23": "FO"}, ["2026/10/19"])
        self.assertEqual([("2026/10/12", "2026/10/19"), ("2026/10/19", "2026/10/23")], trips)
        self.assertEqual([], move_tasks)

    def test_work_in_another_region_on_each_side_splits_the_trip(self):
        cells = {"2026/11/03": CODE_A, "2026/11/05": "移動", "2026/11/07": CODE_D}
        trips, move_tasks = self.prepare(cells, {"2026/11/02": "FI", "2026/11/09": "FO"}, ["2026/11/05"])
        self.assertEqual([("2026/11/02", "2026/11/05"), ("2026/11/05", "2026/11/09")], trips)
        self.assertEqual([], move_tasks)

    def test_an_ordinary_move_day_stays_inside_its_trip(self):
        cells = {"2026/11/03": CODE_A, "2026/11/05": "移動", "2026/11/07": CODE_A}
        trips, move_tasks = self.prepare(cells, {"2026/11/02": "FI", "2026/11/09": "FO"}, ["2026/11/05"])
        self.assertEqual([("2026/11/02", "2026/11/09")], trips)
        self.assertEqual(1, len(move_tasks))


class FiFoRepairInPrepare(unittest.TestCase):
    def test_prepare_keeps_every_trip_even_without_a_region_and_repairs_orphans(self):
        s = sheet()
        k1 = name_key("山田 太郎")
        s["fifo"] = {k1: {"2026/12/10": "FI"}}                # no FO at all
        s["date_map"].update({(k1, d): "training" for d in days("2026/12/11", "2026/12/14")})
        out = ps.prepare(prev_flexible(), prev_env(), s, SEIBAN, "2026/10/10", default_trip_region="r_other")
        trips = {t["start_date"]: t for e in out["schedule"]["schedule"]["trip_list"] for t in e["trips"]}
        self.assertEqual("2026/12/14", trips["2026/12/10"]["end_date"])
        self.assertEqual("r_other", trips["2026/12/10"]["region"])
        self.assertEqual(0, out["stats"]["trips_skipped"])
        self.assertEqual(1, out["stats"]["trips_repaired"])


class TripsFilledInFromTheWork(unittest.TestCase):
    """A missing FI / FO is filled in from the work next to the other mark: up to 7 days apart and of the same region."""

    def trips(self, cells, fifo):
        k1 = name_key("山田 太郎")
        s = sheet(date_map={(k1, d): text for d, text in cells.items()}, personal_map={}, fifo={k1: fifo})
        out = ps.prepare(prev_flexible(), prev_env(), s, SEIBAN, "2026/10/10", default_trip_region=ps.NEUTRAL_REGION_ID)
        found = next(t for t in out["schedule"]["schedule"]["trip_list"] if t["worker"] == "w007")["trips"]
        return [(t["start_date"], t["end_date"], t["region"]) for t in found]

    def test_work_7_days_later_belongs_to_the_trip_work_8_days_later_does_not(self):
        self.assertEqual([("2026/12/13", "2026/12/21", "r_other")],
                         self.trips({"2026/12/14": "work", "2026/12/21": "other work"}, {"2026/12/13": "FI"}))
        self.assertEqual([("2026/12/13", "2026/12/14", "r_other")],
                         self.trips({"2026/12/14": "work", "2026/12/22": "other work"}, {"2026/12/13": "FI"}))

    def test_the_same_task_may_go_on_14_days_later_but_not_15(self):
        self.assertEqual([("2026/12/13", "2026/12/28", "r_other")],
                         self.trips({"2026/12/14": "work", "2026/12/28": "work"}, {"2026/12/13": "FI"}))
        self.assertEqual([("2026/12/13", "2026/12/14", "r_other")],
                         self.trips({"2026/12/14": "work", "2026/12/29": "work"}, {"2026/12/13": "FI"}))

    def test_the_same_module_code_is_the_same_task_whatever_else_the_bar_says(self):
        self.assertEqual([("2026/12/13", "2026/12/25", "r1")],
                         self.trips({"2026/12/14": CODE_A + " 新規", "2026/12/25": "CustA " + CODE_A}, {"2026/12/13": "FI"}))

    def test_a_module_of_another_region_is_not_connected(self):
        self.assertEqual([("2026/12/13", "2026/12/14", "r1")],
                         self.trips({"2026/12/14": CODE_A, "2026/12/17": CODE_D}, {"2026/12/13": "FI"}))
        self.assertEqual([("2026/12/17", "2026/12/18", "r1")],
                         self.trips({"2026/12/14": CODE_D, "2026/12/17": CODE_A}, {"2026/12/18": "FO"}))

    def test_a_bar_with_a_fab_name_of_another_region_is_not_connected(self):
        self.assertEqual([("2026/12/13", "2026/12/14", "r1")],
                         self.trips({"2026/12/14": "FabA work", "2026/12/17": "FabB work"}, {"2026/12/13": "FI"}))

    def test_the_same_region_and_work_without_a_region_are_connected(self):
        self.assertEqual([("2026/12/13", "2026/12/20", "r1")],
                         self.trips({"2026/12/14": CODE_A, "2026/12/17": "training", "2026/12/20": "FabA work"},
                                    {"2026/12/13": "FI"}))


class CellNames(unittest.TestCase):
    """The text of a bar: a module whose bar was only renamed in SU_Others is changed too (becomes Fixed / misc)."""
    K1 = name_key("山田 太郎")

    def prev_with_names(self, name="CustA_" + CODE_A):
        doc = prev_flexible()
        doc["schedule"]["assignment_list"][0]["cell_name"] = name          # module A, w007, 10/20-10/22
        return doc

    def sheet_with_text(self, text):
        s = sheet()
        for d in ("2026/10/20", "2026/10/21", "2026/10/22"):
            s["date_map"][(self.K1, d)] = text
        return s

    def test_same_text_keeps_the_module_flexible(self):
        out = ps.prepare(self.prev_with_names(), prev_env(), self.sheet_with_text("CustA_" + CODE_A), SEIBAN, "2026/10/10")
        self.assertIn(CODE_A, out["flexible_work"]["flexible_work"]["modules"])

    def test_only_the_text_changed_makes_the_module_fixed_and_the_misc_task_carries_the_new_text(self):
        out = ps.prepare(self.prev_with_names(), prev_env(), self.sheet_with_text("CustA_" + CODE_A + "_renamed"), SEIBAN, "2026/10/10")
        self.assertNotIn(CODE_A, out["flexible_work"]["flexible_work"]["modules"])
        reason = next(line for line in out["report"] if f"FIXED module {CODE_A}" in line)
        self.assertIn("cell text changed", reason)
        self.assertIn("_renamed", reason)
        self.assertTrue(any(m["name"] == "CustA_" + CODE_A + "_renamed" for m in out["schedule"]["schedule"]["misc_task_list"]))

    def test_text_only_differing_in_case_width_or_spaces_is_not_a_change(self):
        out = ps.prepare(self.prev_with_names("CustA_" + CODE_A), prev_env(), self.sheet_with_text("ＣＵＳＴＡ _ " + CODE_A.lower()), SEIBAN, "2026/10/10")
        self.assertIn(CODE_A, out["flexible_work"]["flexible_work"]["modules"])

    def test_rows_without_a_cell_name_are_not_checked(self):
        out = ps.prepare(prev_flexible(), prev_env(), self.sheet_with_text("anything else " + CODE_A), SEIBAN, "2026/10/10")
        self.assertIn(CODE_A, out["flexible_work"]["flexible_work"]["modules"])

    def test_one_odd_cell_in_a_bar_is_not_a_change_but_the_most_common_text_is_what_counts(self):
        s = self.sheet_with_text("CustA_" + CODE_A)
        s["date_map"][(self.K1, "2026/10/22")] = "CustA_" + CODE_A + " (note)"
        out = ps.prepare(self.prev_with_names(), prev_env(), s, SEIBAN, "2026/10/10")
        self.assertIn(CODE_A, out["flexible_work"]["flexible_work"]["modules"])

    def test_flexible_rows_get_their_cell_name_from_the_sheet_and_it_is_also_kept_in_description(self):
        s = self.sheet_with_text("CustA_" + CODE_A)
        out = ps.prepare(prev_flexible(), prev_env(), s, SEIBAN, "2026/10/10")      # previous rows have no cell_name yet
        row = next(r for r in out["schedule"]["schedule"]["assignment_list"] if r["operation_task"] == "e1p2o1")
        self.assertEqual("CustA_" + CODE_A, row["cell_name"])
        self.assertEqual("CustA_" + CODE_A, row["description"])

    def test_an_existing_description_is_not_overwritten(self):
        doc = prev_flexible()
        doc["schedule"]["assignment_list"][0]["description"] = "planner note"
        out = ps.prepare(doc, prev_env(), self.sheet_with_text("CustA_" + CODE_A), SEIBAN, "2026/10/10")
        row = next(r for r in out["schedule"]["schedule"]["assignment_list"] if r["operation_task"] == "e1p2o1")
        self.assertEqual(("CustA_" + CODE_A, "planner note"), (row["cell_name"], row["description"]))

    def test_read_prev_flexible_collects_the_names_per_worker_and_day(self):
        prev = read_prev_flexible(self.prev_with_names("N1"), {"w007": "山田 太郎", "w008": "佐藤 花子"})
        self.assertEqual({(self.K1, "2026/10/20"): "N1", (self.K1, "2026/10/21"): "N1", (self.K1, "2026/10/22"): "N1"},
                         prev["modules"][CODE_A]["names"])

    def test_default_name_is_made_from_customer_fab_and_code(self):
        info = module_name_info({"fab": "f1", "description": "d"}, prev_env()["environment"])
        self.assertEqual({"fab": "FabA", "customer": "CustA", "description": "d"}, info)
        self.assertEqual("CustAFabA_" + CODE_A + "_新規", module_cell_name(CODE_A, info))
        self.assertEqual(CODE_A + "_新規", module_cell_name(CODE_A, {}))


class FiFoDoesNotFixModules(unittest.TestCase):
    """A moved FI/FO changes the trip only: a module whose work in the sheet did not move stays flexible."""

    def test_moved_fi_fo_makes_a_fixed_trip_but_the_modules_inside_stay_flexible(self):
        s = sheet()
        k1 = name_key("山田 太郎")
        # module A (unchanged work 10/20-10/22) lies inside last week's flexible trip 10/19-10/23; both FI and FO are moved now
        s["fifo"] = {k1: {"2026/10/17": "FI", "2026/10/26": "FO"}}
        out = ps.prepare(prev_flexible(), prev_env(), s, SEIBAN, "2026/10/10")
        fw = out["flexible_work"]["flexible_work"]
        self.assertIn(CODE_A, fw["modules"])                          # the module is still optimised
        self.assertEqual([], [t for t in fw["trips"] if t["start_date"] == "2026/10/19"])    # the moved trip is not flexible any more
        trips = [t for e in out["schedule"]["schedule"]["trip_list"] for t in e["trips"]]
        moved = next(t for t in trips if t["start_date"] == "2026/10/17")
        self.assertEqual(("2026/10/26", "Fixed"), (moved["end_date"], moved["plan_flexibility"]))
        self.assertTrue(any("CHANGED flexible trip" in line and "2026/10/19" in line for line in out["report"]))

    def test_unmoved_fi_fo_keeps_the_trip_flexible_and_the_flexible_work_lists_it(self):
        out = ps.prepare(prev_flexible(), prev_env(), sheet(), SEIBAN, "2026/10/10")
        fw = out["flexible_work"]["flexible_work"]
        self.assertEqual([{"worker": "w007", "start_date": "2026/10/19", "end_date": "2026/10/23", "region": "r1"}], fw["trips"])


class Assembly(unittest.TestCase):
    def setUp(self):
        self.out = ps.prepare(prev_flexible(), prev_env(), sheet(), SEIBAN, "2026/10/10")
        self.env = self.out["env"]["environment"]
        self.sch = self.out["schedule"]["schedule"]

    def test_flexible_work_lists_the_flexible_module_and_the_unchanged_trip(self):
        fw = self.out["flexible_work"]["flexible_work"]
        self.assertEqual([CODE_A], fw["modules"])
        self.assertEqual([{"worker": "w007", "start_date": "2026/10/19", "end_date": "2026/10/23", "region": "r1"}], fw["trips"])

    def test_worker_ids_of_known_workers_are_kept_and_new_workers_get_free_ids(self):
        ids = {w["name"]: w["id"] for w in self.env["worker_list"]}
        self.assertEqual("w007", ids["山田 太郎"])
        self.assertEqual("w008", ids["佐藤 花子"])
        self.assertEqual("w001", ids["鈴木 一郎"])

    def test_a_skill_goes_to_every_operation_with_that_work_name_in_any_workflow(self):
        w = next(w for w in self.env["worker_list"] if w["id"] == "w007")
        # Mech 3 -> both Mech operations (wf_tool and wf1), QC 1 -> the QC operation of wf1
        self.assertEqual({"p2o1": 3, "wf1p1o1": 3, "wf1p1o2": 1}, w["skill_map"])
        self.assertEqual({"p2o1": "regular", "wf1p1o1": "regular", "wf1p1o2": "regular"}, w["worker_type_by_operation"])
        v = next(w for w in self.env["worker_list"] if w["id"] == "w008")
        self.assertEqual({"p2o1": 2, "wf1p1o1": 2}, v["skill_map"])
        self.assertEqual({"p2o1": "spot", "wf1p1o1": "spot"}, v["worker_type_by_operation"])

    def test_a_work_name_without_any_operation_is_reported_once_with_the_worker_count(self):
        lines = [line for line in self.out["report"] if "skill Elec" in line]
        self.assertEqual(1, len(lines))
        self.assertIn("1 workers dropped", lines[0])
        w = next(w for w in self.env["worker_list"] if w["id"] == "w007")
        self.assertNotIn("Elec", str(w["skill_map"]))
        # unavailable dates come from the sheet, fab suitability from last week's EnvConfig
        self.assertEqual([{"single": {"days": ["2026/10/30"]}}], w["unavailable_dates"])
        self.assertEqual([{"kind": "region", "suitability": {"r1": 2}}], w["fab_suitability_map"])

    def test_skills_work_with_a_workflow_that_has_no_name_in_common_with_the_old_ids(self):
        env = prev_env()
        env["environment"]["workflow_list"] = [{"id": "wf7", "name": "wf7", "phase_list": [
            {"id": "wf7p1", "name": "p1", "operation_list": [
                {"id": "wf7p1o1", "name": "elec", "work_hours": [10], "min_worker_num": 1, "max_worker_num": 2}]}]}]
        out = ps.prepare(prev_flexible(), env, sheet(), SEIBAN, "2026/10/10")
        w = next(w for w in out["env"]["environment"]["worker_list"] if w["id"] == "w007")
        self.assertEqual({"wf7p1o1": 2}, w["skill_map"])          # the name is compared without case
        self.assertTrue(any("skill Mech" in line for line in out["report"]))
        # unavailable dates come from the sheet, fab suitability from last week's EnvConfig
        self.assertEqual([{"single": {"days": ["2026/10/30"]}}], w["unavailable_dates"])
        self.assertEqual([{"kind": "region", "suitability": {"r1": 2}}], w["fab_suitability_map"])

    def test_worker_missing_from_the_skill_file_keeps_last_weeks_skills(self):
        s = sheet()
        s["workers"][1].update(work_skills={}, has_skill_ref=False)                                # 佐藤: not in the skill file
        s["workers"][2].update(has_skill_ref=False)                                                # 鈴木: new, no skills anywhere
        out = ps.prepare(prev_flexible(), prev_env(), s, SEIBAN, "2026/10/10")
        by_name = {w["name"]: w for w in out["env"]["environment"]["worker_list"]}
        self.assertEqual({"p2o1": 2, "wf1p1o1": 2}, by_name["佐藤 花子"]["skill_map"])     # wf1p1o1: the other Mech operation
        self.assertEqual({"p2o1": "spot", "wf1p1o1": "spot"}, by_name["佐藤 花子"]["worker_type_by_operation"])
        self.assertEqual({}, by_name["鈴木 一郎"]["skill_map"])
        self.assertTrue(any("not in the skill file" in line and "佐藤 花子" in line for line in out["report"]))

    def test_every_region_old_or_new_has_sunday_off(self):
        self.assertEqual(3, len(self.env["region_list"]))
        for region in self.env["region_list"]:
            self.assertEqual([{"weekly": {"weekdays": ["sun"]}}], region["unavailable_dates"], region["id"])
        # only regions: the day off of a fab or a customer is not touched
        self.assertEqual([[], []], [f["unavailable_dates"] for f in self.env["fab_list"]])

    def test_master_lists_keep_old_ids_and_add_new_ones(self):
        self.assertEqual("r1", next(r["id"] for r in self.env["region_list"] if r["name"] == "RegionA"))
        names = {r["name"]: r["id"] for r in self.env["region_list"]}
        self.assertEqual({"RegionA", "Other", "RegionB"}, set(names))
        self.assertEqual("r_other", names["Other"])
        self.assertEqual("r2", names["RegionB"])
        self.assertEqual({"f1", "f2"}, {f["id"] for f in self.env["fab_list"]})
        self.assertEqual("r2", next(f["region"] for f in self.env["fab_list"] if f["name"] == "FabB"))
        self.assertEqual(["CompanyA", "CompanyB"], [c["name"] for c in self.env["worker_company_list"]])
        self.assertEqual("wc2", next(w["worker_company"] for w in self.env["worker_list"] if w["name"] == "鈴木 一郎"))
        pairs = {(t["from"], t["to"]) for t in self.env["transite_day_map"]}
        self.assertEqual(6, len(pairs))   # 3 regions, every ordered pair
        self.assertEqual(["wct1", "wct2"], [t["id"] for t in self.env["affinity_tag"]])

    def test_only_the_flexible_module_stays_and_its_rows_use_final_worker_ids(self):
        self.assertEqual([CODE_A], [t["name"] for t in self.sch["workflow_task_list"]])
        module_rows = [r for r in self.sch["assignment_list"] if r["operation_task"].startswith("e")]
        self.assertEqual(1, len(module_rows))
        self.assertEqual(("w007", "Flexible"), (module_rows[0]["worker"], module_rows[0]["plan_flexibility"]))

    def test_everything_else_is_misc_with_fixed_rows(self):
        misc = {m["name"]: m for m in self.sch["misc_task_list"]}
        self.assertEqual({CODE_B, CODE_C, "training", CODE_D + " new tool", "PB"}, set(misc))
        self.assertEqual("r_other", misc["training"]["region"])
        self.assertEqual("FFFF00", misc["training"]["color_code"])
        self.assertEqual("r2", misc[CODE_D + " new tool"]["region"])      # region of the module through 製番
        self.assertEqual("wf_personal_business", misc["PB"]["workflow"])
        misc_ids = {m["id"] for m in self.sch["misc_task_list"]}
        misc_rows = [r for r in self.sch["assignment_list"] if r["operation_task"] in misc_ids]
        self.assertTrue(misc_rows and all(r["plan_flexibility"] == "Fixed" for r in misc_rows))
        # a changed module keeps every bar of the sheet (worker-days), not the old plan
        b_id = misc[CODE_B]["id"]
        b_days = sorted(d["date"] for r in misc_rows if r["operation_task"] == b_id for d in r["work_date_list"])
        self.assertEqual(["2026/10/20", "2026/10/22"], b_days)
        # every row refers to a known task and a known worker
        task_ids = misc_ids | {o["id"] for t in self.sch["workflow_task_list"] for p in t["phase_task_list"]
                               for o in p["operation_task_list"]}
        worker_ids = {w["id"] for w in self.env["worker_list"]}
        for r in self.sch["assignment_list"]:
            self.assertIn(r["operation_task"], task_ids)
            self.assertIn(r["worker"], worker_ids)

    def test_trip_list_keeps_flexible_and_adds_fixed_trips_with_regions(self):
        trips = {t["worker"]: t["trips"] for t in self.sch["trip_list"]}
        self.assertEqual(["w007"], list(trips))
        got = [(t["start_date"], t["end_date"], t["region"], t["plan_flexibility"]) for t in trips["w007"]]
        # 11/09..11/15: no module between FI and FO -> no region -> skipped; 12/01..12/03: CODE_D is only on 12/01 (the FI day)
        self.assertEqual([("2026/10/19", "2026/10/23", "r1", "Flexible")], got)
        self.assertEqual(2, self.out["stats"]["trips_skipped"])
        self.assertTrue(any("Fixed trip" in line and "region could not be determined" in line for line in self.out["report"]))

    def test_first_week_without_any_workflow_the_templates_give_the_workflows_and_the_skills_follow(self):
        env = prev_env()
        env["environment"]["workflow_list"] = []
        t1 = Template(1, "工程テンプレート1", [TemplateOp(1, 1, "Mech", 160, 2, 4), TemplateOp(1, 2, "Elec", 40, 1, 1),
                                          TemplateOp(2, 1, "QC", 64, 1, 2)])
        t2 = Template(2, "工程テンプレート2", [TemplateOp(2, 1, "Mech", 576, 2, 4)])
        out = ps.prepare(prev_flexible(), env, sheet(), SEIBAN, "2026/10/10", templates={1: t1, 2: t2})
        e = out["env"]["environment"]
        self.assertEqual(["wf1", "wf2"], [wf["id"] for wf in e["workflow_list"]])
        w = next(w for w in e["worker_list"] if w["id"] == "w007")                    # Mech 3, Elec 2, QC 1
        self.assertEqual({"wf1p1o1": 3, "wf1p1o2": 2, "wf1p2o1": 1, "wf2p2o1": 3}, w["skill_map"])
        self.assertEqual({"regular"}, set(w["worker_type_by_operation"].values()))
        self.assertFalse(any(line.startswith("WARN: skill") for line in out["report"]))
        self.assertTrue(any("new workflow wf1 created" in line for line in out["report"]))

    def test_workflow_list_is_the_first_key_of_the_env_also_when_the_previous_env_had_it_later(self):
        env = prev_env()
        e = env["environment"]
        e["workflow_list"] = e.pop("workflow_list")                     # now after the master lists
        self.assertNotEqual("workflow_list", next(iter(e)))
        out = ps.prepare(prev_flexible(), env, sheet(), SEIBAN, "2026/10/10")
        keys = list(out["env"]["environment"])
        self.assertEqual("workflow_list", keys[0])
        self.assertEqual("worker_list", keys[-1])
        first_week = prev_env()
        first_week["environment"]["workflow_list"] = []
        t = Template(1, "工程テンプレート1", [TemplateOp(1, 1, "Mech", 160, 2, 4)])
        out = ps.prepare(prev_flexible(), first_week, sheet(), SEIBAN, "2026/10/10", templates={1: t})
        self.assertEqual("workflow_list", next(iter(out["env"]["environment"])))

    def test_a_template_that_matches_a_workflow_makes_no_new_one_and_a_second_run_finds_its_own_workflow(self):
        same = Template(2, "工程テンプレート2", [TemplateOp(2, 1, "Mech", 100, 1, 8)])      # = the Mech operation of wf_tool
        out = ps.prepare(prev_flexible(), prev_env(), sheet(), SEIBAN, "2026/10/10", templates={2: same})
        self.assertEqual(["wf_tool", "wf1"], [wf["id"] for wf in out["env"]["environment"]["workflow_list"]])
        self.assertTrue(any("template 2 uses the existing workflow wf_tool" in line for line in out["report"]))
        new = Template(3, "工程テンプレート3", [TemplateOp(3, 1, "QC", 10, 1, 1)])
        first = ps.prepare(prev_flexible(), prev_env(), sheet(), SEIBAN, "2026/10/10", templates={3: new})
        again = ps.prepare(prev_flexible(), first["env"], sheet(), SEIBAN, "2026/10/10", templates={3: new})
        self.assertEqual(3, len(first["env"]["environment"]["workflow_list"]))
        self.assertEqual(3, len(again["env"]["environment"]["workflow_list"]))         # not made twice

    def test_a_template_with_problems_gets_no_workflow_and_a_warning(self):
        bad = Template(4, "工程テンプレート4", [], ["row 2: 工数 is empty or not a number"])
        out = ps.prepare(prev_flexible(), prev_env(), sheet(), SEIBAN, "2026/10/10", templates={4: bad})
        self.assertEqual(2, len(out["env"]["environment"]["workflow_list"]))
        self.assertTrue(any(line.startswith("WARN: template 4") and "工数" in line for line in out["report"]))

    def test_warnings_of_the_seiban_list_go_into_the_report(self):
        out = ps.prepare(prev_flexible(), prev_env(), sheet(), SEIBAN, "2026/10/10",
                         seiban_warnings=["sheet 製番リスト row 9: seiban 'x' is not a module code; row skipped"])
        self.assertIn("WARN: seiban list: sheet 製番リスト row 9: seiban 'x' is not a module code; row skipped", out["report"])
        self.assertFalse(any("seiban list" in line for line in self.out["report"]))

    def test_default_trip_region_keeps_unresolvable_trips(self):
        out = ps.prepare(prev_flexible(), prev_env(), sheet(), SEIBAN, "2026/10/10", default_trip_region="r1")
        trips = out["schedule"]["schedule"]["trip_list"][0]["trips"]
        got = [(t["start_date"], t["end_date"], t["plan_flexibility"]) for t in trips]
        self.assertEqual([("2026/10/19", "2026/10/23", "Flexible"), ("2026/11/09", "2026/11/15", "Fixed"),
                          ("2026/12/01", "2026/12/03", "Fixed")], got)

    def test_fixed_trip_region_is_inferred_from_modules_between_fi_and_fo(self):
        s = sheet()
        k1 = name_key("山田 太郎")
        s["date_map"][(k1, "2026/11/12")] = CODE_A + " site work"   # Fixed trip 11/09..11/15 now has a RegionA module inside
        out = ps.prepare(prev_flexible(), prev_env(), s, SEIBAN, "2026/10/10")
        trips = out["schedule"]["schedule"]["trip_list"][0]["trips"]
        self.assertIn(("2026/11/09", "2026/11/15", "r1", "Fixed"),
                      [(t["start_date"], t["end_date"], t["region"], t["plan_flexibility"]) for t in trips])

    def test_a_timefold_result_with_misc_tasks_is_a_valid_flexible_schedule(self):
        doc = prev_flexible()
        doc["schedule"]["misc_task_list"] = [{"id": "misc_other_1", "name": "x", "region": "r_other"}]
        out = ps.prepare(doc, prev_env(), sheet(), SEIBAN, "2026/10/10")
        self.assertEqual([CODE_A], out["flexible_work"]["flexible_work"]["modules"])

    def test_generated_yaml_round_trips(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "01_Schedule.yaml"
            dump_yaml(p, self.out["schedule"])
            back = load_yaml(p)
            self.assertEqual(self.out["schedule"], back)
            self.assertIn("trip_list", back["schedule"])


def worker(name, **over):
    w = {"name": name, "company_name": "CompanyA", "is_manager": False, "work_skills": {}, "worker_type": "spot",
         "has_skill_ref": False, "role": "", "unavailable": [], "description": None}
    w.update(over)
    return w


class WorkersFollowSuOthers(unittest.TestCase):
    """New workers, workers who left, skills without the skill file (every week except the first)."""

    def run_with(self, workers, env=None, **kw):
        s = sheet()
        s["workers"] = workers
        keys = {name_key(w["name"]) for w in workers}               # the sheet has cells only for workers it lists
        for m in ("date_map", "personal_map", "color_map"):
            s[m] = {k: v for k, v in s[m].items() if k[0] in keys}
        s["fifo"] = {k: v for k, v in s["fifo"].items() if k in keys}
        out = ps.prepare(prev_flexible(), env or prev_env(), s, SEIBAN, "2026/10/10", **kw)
        by_name = {w["name"]: w for w in out["env"]["environment"]["worker_list"]}
        return out, by_name

    YAMADA = ("山田 太郎", "佐藤 花子")

    def test_a_new_worker_gets_the_skills_of_the_role_at_the_default_level_as_spot(self):
        out, by = self.run_with([worker("山田 太郎"), worker("佐藤 花子"), worker("鈴木 一郎", role="M/QC")])
        new = by["鈴木 一郎"]
        self.assertEqual({"p2o1": 1, "wf1p1o1": 1, "wf1p1o2": 1}, new["skill_map"])      # Mech: 2 operations, QC: 1
        self.assertEqual({"spot"}, set(new["worker_type_by_operation"].values()))
        line = next(line for line in out["report"] if "from their 担当職種" in line)
        self.assertIn("level 1", line)
        self.assertIn("鈴木 一郎", line)

    def test_the_default_level_can_be_changed_and_zero_gives_nothing(self):
        _out, by = self.run_with([worker("山田 太郎"), worker("佐藤 花子"), worker("鈴木 一郎", role="E")],
                                 env=self.env_with_elec(), default_skill_level=2)
        self.assertEqual({"wf2p1o1": 2}, by["鈴木 一郎"]["skill_map"])
        _out, by = self.run_with([worker("山田 太郎"), worker("佐藤 花子"), worker("鈴木 一郎", role="M")], default_skill_level=0)
        self.assertEqual({}, by["鈴木 一郎"]["skill_map"])

    @staticmethod
    def env_with_elec():
        env = prev_env()
        env["environment"]["workflow_list"].append({"id": "wf2", "name": "wf2", "phase_list": [
            {"id": "wf2p1", "name": "p1", "operation_list": [
                {"id": "wf2p1o1", "name": "Elec", "work_hours": [10], "min_worker_num": 1, "max_worker_num": 2}]}]})
        return env

    def test_a_role_that_is_no_kind_of_work_or_an_empty_role_gives_no_skill_and_is_counted(self):
        out, by = self.run_with([worker("山田 太郎"), worker("佐藤 花子"), worker("鈴木 一郎", role="搬送"),
                                 worker("高橋 次郎", role="")])
        self.assertEqual({}, by["鈴木 一郎"]["skill_map"])
        self.assertEqual({}, by["高橋 次郎"]["skill_map"])
        self.assertTrue(any("2 workers have no skill" in line for line in out["report"]))
        self.assertFalse(any("from their 担当職種" in line for line in out["report"]))

    def test_the_role_is_not_used_for_a_worker_who_has_skills_or_a_level_in_the_skill_file(self):
        out, by = self.run_with([
            worker("山田 太郎", role="QC"),                                                    # has skills of last week
            worker("佐藤 花子", role="E", work_skills={}, has_skill_ref=True),                  # in the skill file with level 0: on purpose
            worker("鈴木 一郎", role="E", work_skills={"Mech": 3}, has_skill_ref=True, worker_type="regular")])
        self.assertEqual({"p2o1": 3, "wf1p1o1": 3}, by["山田 太郎"]["skill_map"])           # kept, Mech only: nothing from QC
        self.assertEqual({}, by["佐藤 花子"]["skill_map"])
        self.assertEqual({"p2o1": 3, "wf1p1o1": 3}, by["鈴木 一郎"]["skill_map"])
        self.assertEqual({"regular"}, set(by["鈴木 一郎"]["worker_type_by_operation"].values()))

    def test_a_worker_of_last_week_without_any_skill_keeps_none_even_with_a_role(self):
        env = prev_env()
        env["environment"]["worker_list"][1]["skill_map"] = {}                              # 佐藤 had no skill last week
        env["environment"]["worker_list"][1]["worker_type_by_operation"] = {}
        out, by = self.run_with([worker("山田 太郎"), worker("佐藤 花子", role="QC")], env=env)
        self.assertEqual({}, by["佐藤 花子"]["skill_map"])
        self.assertFalse(any("from their 担当職種" in line for line in out["report"]))
        self.assertTrue(any("1 workers have no skill" in line and "佐藤 花子" in line for line in out["report"]))

    def test_last_weeks_skills_that_point_to_no_operation_are_dropped_and_reported(self):
        env = prev_env()
        env["environment"]["worker_list"][1]["skill_map"] = {"other_op": 2}                # an operation that no workflow has
        env["environment"]["worker_list"][1]["worker_type_by_operation"] = {"other_op": "regular"}
        out, by = self.run_with([worker("山田 太郎"), worker("佐藤 花子", role="QC")], env=env)
        self.assertEqual({}, by["佐藤 花子"]["skill_map"])
        self.assertFalse(any("skills of the previous EnvConfig kept" in line and "佐藤 花子" in line for line in out["report"]))
        self.assertTrue(any("other_op" in line for line in out["report"]))

    def test_skills_of_last_week_reach_the_operations_of_a_new_workflow_by_work_name(self):
        env = prev_env()
        env["environment"]["worker_list"][0]["skill_map"] = {"p2o1": 1, "wf1p1o1": 3, "wf1p1o2": 2}
        env["environment"]["worker_list"][0]["worker_type_by_operation"] = {"p2o1": "spot", "wf1p1o1": "regular", "wf1p1o2": "spot"}
        t = Template(5, "工程テンプレート5", [TemplateOp(1, 1, "Mech", 100, 3, 3), TemplateOp(1, 2, "QC", 10, 3, 3),
                                          TemplateOp(2, 1, "Elec", 10, 1, 1)])
        out, by = self.run_with([worker(*self.YAMADA[:1]), worker(self.YAMADA[1])], env=env, templates={5: t})
        self.assertEqual(["wf_tool", "wf1", "wf2"], [wf["id"] for wf in out["env"]["environment"]["workflow_list"]])
        yamada = by["山田 太郎"]
        # the new Mech operation gets the best Mech level (3, from wf1p1o1, so its type regular), the new QC the QC level;
        # nothing for Elec (the worker has no Elec operation); old entries are not changed
        self.assertEqual({"p2o1": 1, "wf1p1o1": 3, "wf1p1o2": 2, "wf2p1o1": 3, "wf2p1o2": 2}, yamada["skill_map"])
        self.assertEqual("regular", yamada["worker_type_by_operation"]["wf2p1o1"])
        self.assertEqual("spot", yamada["worker_type_by_operation"]["wf2p1o2"])
        self.assertEqual({"p2o1": 2, "wf1p1o1": 2, "wf2p1o1": 2}, by["佐藤 花子"]["skill_map"])

    def test_the_skill_file_is_not_needed_after_the_first_week(self):
        # nobody is in a skill file: the second run gives the same skills as the first, also with a new workflow
        first_week = prev_env()
        first_week["environment"]["worker_list"] = []
        first_week["environment"]["workflow_list"] = []
        t = Template(1, "工程テンプレート1", [TemplateOp(1, 1, "Mech", 100, 1, 2)])
        s = sheet()
        s["workers"] = [worker("山田 太郎", work_skills={"Mech": 3}, has_skill_ref=True, worker_type="regular"), worker("佐藤 花子", role="M")]
        week1 = ps.prepare(prev_flexible(), first_week, s, SEIBAN, "2026/10/10", templates={1: t})
        s["workers"] = [worker("山田 太郎"), worker("佐藤 花子"), worker("新人 一郎", role="M")]
        t2 = Template(2, "工程テンプレート2", [TemplateOp(1, 1, "Mech", 100, 5, 6)])
        week2 = ps.prepare(prev_flexible(), week1["env"], s, SEIBAN, "2026/10/17", templates={1: t, 2: t2})
        by2 = {w["name"]: w for w in week2["env"]["environment"]["worker_list"]}
        self.assertEqual(["wf1", "wf2"], [wf["id"] for wf in week2["env"]["environment"]["workflow_list"]])
        self.assertEqual({"wf1p1o1": 3, "wf2p1o1": 3}, by2["山田 太郎"]["skill_map"])
        self.assertEqual({"wf1p1o1": 1, "wf2p1o1": 1}, by2["佐藤 花子"]["skill_map"])
        self.assertEqual({"wf1p1o1": 1, "wf2p1o1": 1}, by2["新人 一郎"]["skill_map"])

    def test_new_and_removed_workers_are_in_the_worker_list_and_the_report(self):
        out, by = self.run_with([worker("山田 太郎"), worker("鈴木 一郎", role="M")])               # 佐藤 left, 鈴木 joined
        self.assertEqual({"山田 太郎", "鈴木 一郎"}, set(by))
        self.assertEqual("w007", by["山田 太郎"]["id"])
        self.assertEqual("w001", by["鈴木 一郎"]["id"])
        self.assertTrue(any(line.startswith("INFO: 1 workers added") and "鈴木 一郎" in line for line in out["report"]))
        self.assertTrue(any("no longer" not in line and "not in SU_Others any more" in line and "佐藤 花子" in line
                            for line in out["report"]))

    def test_nothing_is_said_about_added_workers_when_there_was_no_worker_list_before(self):
        env = prev_env()
        env["environment"]["worker_list"] = []
        out, _by = self.run_with([worker("山田 太郎"), worker("佐藤 花子")], env=env)
        self.assertFalse(any("workers added" in line or "not in SU_Others any more" in line for line in out["report"]))

    def test_a_worker_who_left_leaves_no_reference_behind_and_the_module_turns_into_misc(self):
        env = prev_env()
        env["environment"]["worker_list"].append(
            {"id": "w009", "name": "退職 者", "worker_company": "wc1", "is_manager": False, "skill_map": {"p2o1": 1},
             "worker_type_by_operation": {"p2o1": "spot"}, "fab_suitability_map": [], "unavailable_dates": [],
             "affinity": ["wct1"]})
        flex = prev_flexible()
        flex["schedule"]["assignment_list"].append(row("w009", "e1p2o1", ["2026/10/23"]))      # also on the flexible module A
        flex["schedule"]["trip_list"].append({"worker": "w009", "trips": [
            {"start_date": "2026/10/19", "end_date": "2026/10/23", "region": "r1", "plan_flexibility": "Flexible", "description": None}]})
        out = ps.prepare(flex, env, sheet(), SEIBAN, "2026/10/10")
        e, sch = out["env"]["environment"], out["schedule"]["schedule"]
        worker_ids = {w["id"] for w in e["worker_list"]}
        self.assertNotIn("w009", worker_ids)
        self.assertTrue({r["worker"] for r in sch["assignment_list"]} <= worker_ids)
        self.assertTrue({t["worker"] for t in sch["trip_list"]} <= worker_ids)
        self.assertEqual([], out["flexible_work"]["flexible_work"]["modules"])                  # A's rows changed: Fixed
        self.assertTrue(any(line.startswith("INFO: 1 workers are not in SU_Others any more") and "退職 者" in line
                            for line in out["report"]))


if __name__ == "__main__":
    unittest.main()
