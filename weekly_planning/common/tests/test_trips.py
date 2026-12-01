"""Tests of trips.py: reading FI / FO marks, pairing them and repairing marks that have no partner (no Excel files needed).

Run from the common folder:   python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # weekly_planning/ (the folder of common)
from common.trips import flatten_trips, pair_fifo, pair_fifo_repaired, read_mark, task_key   # noqa: E402


def days(first, last):
    from datetime import date, timedelta
    a, b = date(*map(int, first.split("/"))), date(*map(int, last.split("/")))
    return [(a + timedelta(n)).strftime("%Y/%m/%d") for n in range((b - a).days + 1)]


class Pairing(unittest.TestCase):
    def test_pair_fifo_and_orphans(self):
        pairs, warns = pair_fifo({"2026/10/01": "FI", "2026/10/05": "FO", "2026/10/09": "FI", "2026/10/12": "FI",
                                     "2026/10/15": "FO", "2026/10/20": "FO", "2026/10/25": "FI"})
        self.assertEqual([("2026/10/01", "2026/10/05"), ("2026/10/12", "2026/10/15")], pairs)
        self.assertEqual(3, len(warns))
        self.assertTrue(any("10/09" in w and "next FI" in w for w in warns))
        self.assertTrue(any("FO 2026/10/20" in w for w in warns))
        self.assertTrue(any("FI 2026/10/25" in w for w in warns))



class FiFoPatterns(unittest.TestCase):
    WIN = ("2026/01/01", "2027/03/31")

    def test_read_mark_accepts_typos_case_and_notes_but_not_other_words(self):
        for text, mark in [("FI", "FI"), ("Fi", "FI"), ("ＦＩ", "FI"), (" fi ", "FI"), ("F1", "FI"), ("Fl", "FI"), ("FI(仮)", "FI"),
                           ("FO", "FO"), ("Fo", "FO"), ("F0", "FO"), ("FO（仮）", "FO")]:
            self.assertEqual(mark, read_mark(text), text)
        for text in ["移動", "FabC", "FC", "", None, 5, "FI 530N00009A"]:
            self.assertIsNone(read_mark(text), text)

    def test_complete_pair_is_unchanged(self):
        trips, notes = pair_fifo_repaired({"2026/03/01": "FI", "2026/03/20": "FO"}, [], self.WIN)
        self.assertEqual([("2026/03/01", "2026/03/20")], trips)
        self.assertEqual([], notes)

    def test_fi_without_fo_ends_on_the_last_busy_day_of_the_run(self):
        busy = days("2026/10/20", "2026/12/18") + days("2027/02/01", "2027/02/03")     # a long gap after 12/18
        trips, notes = pair_fifo_repaired({"2026/10/19": "FI"}, busy, self.WIN)
        self.assertEqual([("2026/10/19", "2026/12/18")], trips)
        self.assertTrue(notes[0].startswith("INFERRED end 2026/12/18"))

    def test_fi_without_fo_and_nothing_busy_is_a_one_day_trip(self):
        trips, _ = pair_fifo_repaired({"2026/10/19": "FI"}, [], self.WIN)
        self.assertEqual([("2026/10/19", "2026/10/19")], trips)

    def test_fi_followed_by_another_fi_is_closed_before_the_next_fi(self):
        busy = days("2026/10/21", "2026/11/18") + days("2026/11/26", "2026/12/23")
        marks = {"2026/10/20": "FI", "2026/11/25": "FI", "2026/12/30": "FI"}
        trips, _ = pair_fifo_repaired(marks, busy, self.WIN, max_gap=14)
        self.assertEqual([("2026/10/20", "2026/11/18"), ("2026/11/25", "2026/12/23"), ("2026/12/30", "2026/12/30")], trips)

    def test_fo_without_fi_starts_on_the_first_busy_day_of_the_run(self):
        busy = days("2026/05/02", "2026/06/27")
        trips, notes = pair_fifo_repaired({"2026/06/28": "FO"}, busy, self.WIN)
        self.assertEqual([("2026/05/02", "2026/06/28")], trips)
        self.assertTrue(notes[0].startswith("INFERRED start 2026/05/02"))

    def test_first_fo_of_the_sheet_means_the_trip_began_before_the_sheet(self):
        trips, _ = pair_fifo_repaired({"2026/01/07": "FO"}, days("2026/01/03", "2026/01/06"), self.WIN)
        self.assertEqual([("2026/01/01", "2026/01/07")], trips)

    def test_fo_after_fo_starts_on_the_date_of_the_previous_fo(self):
        busy = days("2026/10/04", "2027/01/27")
        marks = {"2026/10/03": "FO", "2027/01/28": "FO"}
        trips, _ = pair_fifo_repaired(marks, busy, self.WIN)
        # the first FO has nothing busy before it: a one-day trip; the second trip starts on the same date as the first FO
        self.assertEqual([("2026/10/03", "2026/10/03"), ("2026/10/03", "2027/01/28")], trips)

    def test_fi_taska_fo_taskb_fo_chain_shares_the_fo_date(self):
        """FI | TaskA ... | FO | TaskB ... | FO  ->  two trips, the second starts on the date of the first FO (not on the first TaskB day)."""
        busy = days("2026/10/21", "2026/10/29") + days("2026/10/31", "2026/11/09")
        marks = {"2026/10/20": "FI", "2026/10/30": "FO", "2026/11/10": "FO"}
        trips, notes = pair_fifo_repaired(marks, busy, self.WIN)
        self.assertEqual([("2026/10/20", "2026/10/30"), ("2026/10/30", "2026/11/10")], trips)
        self.assertTrue(any("same date as the previous FO" in n for n in notes))

    def test_fo_chain_covers_a_weekend_between_the_fo_and_the_next_work(self):
        busy = days("2026/11/02", "2026/11/09")                      # FO on a Friday, work starts on the Monday (3 days later)
        trips, _ = pair_fifo_repaired({"2026/10/30": "FO", "2026/11/10": "FO"}, busy, self.WIN)
        self.assertEqual(("2026/10/30", "2026/11/10"), trips[-1])

    def test_fo_chain_does_not_apply_when_the_work_starts_long_after_the_previous_fo(self):
        busy = days("2026/11/06", "2026/11/09")                      # 6 days after the first FO
        trips, _ = pair_fifo_repaired({"2026/10/30": "FO", "2026/11/10": "FO"}, busy, self.WIN)
        self.assertEqual(("2026/11/06", "2026/11/10"), trips[-1])

    def test_fi_taska_fi_taskb_fo_chain_shares_the_fi_date(self):
        busy = days("2026/10/21", "2026/10/29") + days("2026/11/01", "2026/11/09")
        marks = {"2026/10/20": "FI", "2026/10/30": "FI", "2026/11/10": "FO"}
        trips, _ = pair_fifo_repaired(marks, busy, self.WIN)
        self.assertEqual([("2026/10/20", "2026/10/30"), ("2026/10/30", "2026/11/10")], trips)

    def test_a_one_day_trip_between_two_fo_is_not_taken_for_a_duplicate_mark(self):
        trips, _ = pair_fifo_repaired({"2026/10/30": "FO", "2026/11/01": "FO"}, ["2026/10/31"], self.WIN)
        self.assertEqual(2, len(trips))

    def test_double_marks_on_neighbouring_days_are_one_mark(self):
        trips, notes = pair_fifo_repaired(
            {"2026/05/01": "FI", "2026/05/02": "FI", "2026/05/22": "FO", "2026/05/23": "FO"}, [], self.WIN)
        self.assertEqual([("2026/05/01", "2026/05/23")], trips)
        self.assertEqual(2, sum(1 for n in notes if n.startswith("duplicate")))

    def test_a_gap_larger_than_max_gap_stops_the_run(self):
        busy = days("2026/10/20", "2026/10/25") + days("2026/12/01", "2026/12/05")
        trips, _ = pair_fifo_repaired({"2026/10/19": "FI"}, busy, self.WIN, max_gap=14)
        self.assertEqual([("2026/10/19", "2026/10/25")], trips)



class RepairLimits(unittest.TestCase):
    """The work that fills in a missing FI / FO: at most 7 days apart and not of another region."""
    WIN = ("2026/01/01", "2027/03/31")

    def trips(self, marks, busy, regions=None, window=WIN):
        return pair_fifo_repaired(marks, busy, window, regions=regions)[0]

    def test_after_fi_a_gap_of_7_days_is_bridged_a_longer_one_is_not(self):
        busy = days("2026/10/20", "2026/10/22")
        self.assertEqual([("2026/10/19", "2026/10/29")], self.trips({"2026/10/19": "FI"}, busy + ["2026/10/29"]))
        self.assertEqual([("2026/10/19", "2026/10/22")], self.trips({"2026/10/19": "FI"}, busy + ["2026/10/30"]))

    def test_before_fo_a_gap_of_7_days_is_bridged_a_longer_one_is_not(self):
        busy = days("2026/11/07", "2026/11/09")
        self.assertEqual([("2026/10/31", "2026/11/10")], self.trips({"2026/11/10": "FO"}, ["2026/10/31"] + busy))
        self.assertEqual([("2026/11/07", "2026/11/10")], self.trips({"2026/11/10": "FO"}, ["2026/10/30"] + busy))

    def test_after_fi_the_trip_stops_before_the_work_of_another_region(self):
        busy = days("2026/10/20", "2026/10/22") + days("2026/10/24", "2026/10/25")
        regions = {"2026/10/20": "r1", "2026/10/24": "r2", "2026/10/25": "r2"}
        self.assertEqual([("2026/10/19", "2026/10/22")], self.trips({"2026/10/19": "FI"}, busy, regions))

    def test_before_fo_the_trip_starts_after_the_work_of_another_region(self):
        busy = days("2026/10/20", "2026/10/22") + days("2026/10/24", "2026/10/25")
        regions = {"2026/10/22": "r2", "2026/10/24": "r1"}
        self.assertEqual([("2026/10/24", "2026/10/26")], self.trips({"2026/10/26": "FO"}, busy, regions))

    def test_work_of_the_same_region_and_work_without_a_region_are_connected(self):
        busy = ["2026/10/20", "2026/10/23", "2026/10/26"]
        regions = {"2026/10/20": "r1", "2026/10/26": "r1"}
        self.assertEqual([("2026/10/19", "2026/10/26")], self.trips({"2026/10/19": "FI"}, busy, regions))
        self.assertEqual([("2026/10/20", "2026/10/27")], self.trips({"2026/10/27": "FO"}, busy, regions))

    def test_the_region_is_the_one_of_the_first_work_that_has_one_counted_from_the_mark(self):
        busy = ["2026/10/20", "2026/10/22", "2026/10/24"]          # the first day has no region
        self.assertEqual([("2026/10/19", "2026/10/22")],
                         self.trips({"2026/10/19": "FI"}, busy, {"2026/10/22": "r1", "2026/10/24": "r2"}))
        self.assertEqual([("2026/10/22", "2026/10/25")],
                         self.trips({"2026/10/25": "FO"}, busy, {"2026/10/22": "r1", "2026/10/20": "r2"}))

    def test_the_first_fo_of_the_sheet_does_not_reach_the_sheet_start_past_another_region(self):
        trips = self.trips({"2026/01/06": "FO"}, ["2026/01/02", "2026/01/04"], {"2026/01/02": "r2", "2026/01/04": "r1"})
        self.assertEqual([("2026/01/04", "2026/01/06")], trips)

    def test_the_end_does_not_jump_to_the_next_fi_over_work_of_another_region(self):
        busy = days("2026/10/20", "2026/10/23")
        regions = {"2026/10/20": "r1", "2026/10/23": "r2"}
        trips = self.trips({"2026/10/19": "FI", "2026/10/24": "FI"}, busy, regions)
        self.assertEqual(("2026/10/19", "2026/10/22"), trips[0])

    def test_the_start_does_not_jump_to_the_previous_fo_over_work_of_another_region(self):
        busy = days("2026/10/20", "2026/10/22")
        regions = {"2026/10/20": "r2", "2026/10/21": "r1"}
        trips = self.trips({"2026/10/19": "FO", "2026/10/23": "FO"}, busy, regions)
        self.assertEqual(("2026/10/21", "2026/10/23"), trips[-1])

    def test_a_trip_with_both_marks_is_kept_whatever_regions_lie_between_them(self):
        trips = self.trips({"2026/10/19": "FI", "2026/10/25": "FO"}, ["2026/10/20", "2026/10/23"],
                           {"2026/10/20": "r1", "2026/10/23": "r2"})
        self.assertEqual([("2026/10/19", "2026/10/25")], trips)


class SameTask(unittest.TestCase):
    """The work that goes on with the same task may be up to 14 days later."""
    WIN = ("2026/01/01", "2027/03/31")

    def trips(self, marks, tasks, busy=()):
        return pair_fifo_repaired(marks, list(tasks) + list(busy), self.WIN, tasks=tasks)[0]

    def test_after_fi_the_same_task_is_connected_up_to_14_days_later(self):
        fi = {"2026/10/19": "FI"}
        self.assertEqual([("2026/10/19", "2026/11/03")], self.trips(fi, {"2026/10/20": "A", "2026/11/03": "A"}))
        self.assertEqual([("2026/10/19", "2026/10/20")], self.trips(fi, {"2026/10/20": "A", "2026/11/04": "A"}))

    def test_before_fo_the_same_task_is_connected_up_to_14_days_earlier(self):
        fo = {"2026/11/10": "FO"}
        self.assertEqual([("2026/10/26", "2026/11/10")], self.trips(fo, {"2026/10/26": "A", "2026/11/09": "A"}))
        self.assertEqual([("2026/11/09", "2026/11/10")], self.trips(fo, {"2026/10/25": "A", "2026/11/09": "A"}))

    def test_another_task_is_connected_up_to_7_days_only(self):
        fi = {"2026/10/19": "FI"}
        self.assertEqual([("2026/10/19", "2026/10/27")], self.trips(fi, {"2026/10/20": "A", "2026/10/27": "B"}))
        self.assertEqual([("2026/10/19", "2026/10/20")], self.trips(fi, {"2026/10/20": "A", "2026/10/28": "B"}))

    def test_the_task_compared_is_the_one_just_before_the_gap(self):
        tasks = {"2026/10/20": "A", "2026/10/22": "B", "2026/11/03": "A"}
        self.assertEqual([("2026/10/19", "2026/10/22")], self.trips({"2026/10/19": "FI"}, tasks))

    def test_a_day_without_a_task_in_between_does_not_hide_the_task(self):
        tasks = {"2026/10/20": "A", "2026/11/04": "A"}
        self.assertEqual([("2026/10/19", "2026/11/04")],
                         self.trips({"2026/10/19": "FI"}, tasks, busy=["2026/10/23"]))

    def test_the_first_work_after_the_mark_may_be_7_days_away_only(self):
        self.assertEqual([("2026/10/19", "2026/10/19")], self.trips({"2026/10/19": "FI"}, {"2026/10/30": "A"}))

    def test_the_task_of_a_bar_is_its_module_code_or_else_its_words(self):
        self.assertEqual(task_key("CustAFabA_530N00001A_新規"), task_key("530N00001A 改造"))
        self.assertEqual(task_key("Fab A 作業"), task_key("ＦＡＢＡ作業"))
        self.assertNotEqual(task_key("530N00001A"), task_key("530N00002A"))
        self.assertNotEqual(task_key("作業A"), task_key("作業B"))


class FlattenTrips(unittest.TestCase):
    def test_nested_and_flat_forms_give_the_same_entries(self):
        nested = [{"worker": "w1", "trips": [{"start_date": "2026/10/01", "end_date": "2026/10/05"}]}]
        flat = [{"worker": "w1", "start_date": "2026/10/01", "end_date": "2026/10/05"}]
        self.assertEqual([{"worker": "w1", "trip": nested[0]["trips"][0]}], flatten_trips(nested))
        self.assertEqual([{"worker": "w1", "trip": flat[0]}], flatten_trips(flat))
        self.assertEqual([], flatten_trips(None))
        self.assertEqual([], flatten_trips([{"trips": []}, "x", {"worker": "w2"}]))


if __name__ == "__main__":
    unittest.main()
