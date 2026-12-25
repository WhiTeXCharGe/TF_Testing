"""Run from the data_generator folder: python -m pytest tests"""
import math
import shutil
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import data_generation as dg  # noqa: E402

SEEDS = range(1, 9)
NAME = "2wf_10seiban"


def config(seed: int) -> dict:
    cfg = dg.load_config("config_" + NAME)
    cfg["SEED"] = seed
    return cfg


def data(seed: int):
    cfg = config(seed)
    flows = dg.workflow_defs(cfg)
    rng = dg.random.Random(seed)
    modules, last_end = dg.modules(cfg, rng, flows, dg.fabs(cfg), dg.parse(cfg["START_DATE"]))
    people = dg.workers(cfg, rng, flows, dg.parse(cfg["START_DATE"]), last_end)
    return cfg, flows, modules, people


def off_days(person: dict) -> list[date]:
    return [dg.parse(d) for u in person["unavailable_dates"] for d in u["single"]["days"]]


def trade_of(flows, person: dict) -> str:
    names = {o["id"]: o["trade"] for f in flows for p in f["phases"] for o in p["ops"]}
    return Counter(names[i] for i in person["skill_map"]).most_common(1)[0][0]


# ---- every set is shaped the same way; only who / where differs ----

def test_every_region_gets_the_same_number_of_seiban():
    for seed in SEEDS:
        cfg, _, modules, _ = data(seed)
        region = {f["id"]: f["region"] for f in dg.fabs(cfg)}
        counts = Counter(region[m["fab"]] for m in modules)
        assert len(counts) == 3 and max(counts.values()) - min(counts.values()) <= 1, (seed, counts)


def test_each_five_seiban_have_the_same_workflow_mix():
    for seed in SEEDS:
        _, _, modules, _ = data(seed)
        for first in range(0, len(modules), 5):
            assert Counter(m["workflow"] for m in modules[first:first + 5]) == {"wf1": 3, "wf2": 2}, seed


def test_workers_able_to_do_each_operation_do_not_depend_on_the_seed():
    counts = []
    for seed in SEEDS:
        _, flows, _, people = data(seed)
        counts.append(Counter(op for p in people for op in p["skill_map"]))
    assert all(c == counts[0] for c in counts)
    by_trade = {}
    for f in flows:
        for p in f["phases"]:
            for o in p["ops"]:
                by_trade.setdefault(o["trade"], []).append(counts[0][o["id"]])
    for trade, found in by_trade.items():
        assert max(found) - min(found) <= 1, (trade, found)


def test_leave_is_the_same_amount_in_every_set_and_is_spread_over_the_period():
    totals = set()
    for seed in SEEDS:
        _, flows, _, people = data(seed)
        totals.add((sum(len(off_days(p)) for p in people),
                    sum(len(off_days(p)) for p in people if p["is_manager"])))
        groups = {}
        for p in people:
            groups.setdefault(trade_of(flows, p), []).extend(off_days(p))
        for trade, days in groups.items():
            busiest = max(Counter(days).values())
            assert busiest <= math.ceil(len(days) / 50) + 2, (seed, trade, busiest)
    assert len(totals) == 1, totals


def test_managers_stay_the_configured_number():
    for seed in SEEDS:
        cfg, _, _, people = data(seed)
        assert sum(p["is_manager"] for p in people) == cfg["MANAGER_NUM"]


def test_same_seed_same_data_and_another_seed_other_data():
    assert data(3)[2:] == data(3)[2:]
    assert data(3)[3] != data(4)[3]


# ---- many sets, each kept only when it solves ----

def judge_all(_folder):
    return True, "0hard"


def test_count_makes_that_many_sets_with_their_own_seed(tmp_path):
    made = dg.make_sets(config(7), NAME, tmp_path, count=3)
    assert [f.name for f in made] == [f"{NAME}_s7", f"{NAME}_s8", f"{NAME}_s9"]
    for folder in made:
        assert sorted(p.name for p in (folder / "input").iterdir()) == ["EnvConfig.yaml", "Schedule.yaml", "SolverParams.yaml"]
    assert (made[0] / "input" / "EnvConfig.yaml").read_bytes() != (made[1] / "input" / "EnvConfig.yaml").read_bytes()


def test_a_set_that_exists_is_left_alone(tmp_path):
    keep = tmp_path / f"{NAME}_s7" / "keep.txt"
    keep.parent.mkdir()
    keep.write_text("mine")
    made = dg.make_sets(config(7), NAME, tmp_path, count=2)
    assert [f.name for f in made] == [f"{NAME}_s8", f"{NAME}_s9"]
    assert keep.read_text() == "mine"
    assert [p.name for p in keep.parent.iterdir()] == ["keep.txt"]


def test_a_set_that_does_not_solve_is_not_kept_and_another_seed_is_tried(tmp_path):
    solved = []

    def judge(folder):
        solved.append(folder)
        return len(solved) != 2, "score"

    made = dg.make_sets(config(7), NAME, tmp_path, count=3, run=lambda folder: None, judge=judge)
    assert [f.name for f in made] == [f"{NAME}_s7", f"{NAME}_s9", f"{NAME}_s10"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f.name for f in made)


def test_gives_up_when_nothing_solves(tmp_path):
    with pytest.raises(SystemExit, match="only 0 of 2"):
        dg.make_sets(config(7), NAME, tmp_path, count=2, run=lambda folder: None, judge=lambda folder: (False, "-5hard"))
    assert list(tmp_path.iterdir()) == []


def test_parallel_jobs_give_the_same_sets(tmp_path):
    ran = []
    made = dg.make_sets(config(7), NAME, tmp_path, count=3, run=ran.append, judge=judge_all, jobs=2)
    assert [f.name for f in made] == [f"{NAME}_s7", f"{NAME}_s8", f"{NAME}_s9"]
    assert len(ran) == 3


# ---- the solver ----

def test_the_delivered_set_passes_the_judge():
    ok, note = dg.judge_set(HERE / "datasets" / NAME)
    assert ok, note
    assert note.startswith("0hard/0medium/")


def test_a_set_with_a_broken_hard_rule_fails_the_judge(tmp_path):
    shutil.copytree(HERE / "datasets" / NAME, tmp_path / "set")
    report = tmp_path / "set" / "output" / "hard_report.txt"
    report.write_text(report.read_text(encoding="utf-8").replace("final score: 0hard/", "final score: -5hard/"), encoding="utf-8")
    ok, note = dg.judge_set(tmp_path / "set")
    assert not ok
    assert note.startswith("-5hard/")


def test_a_solver_that_cannot_run_stops_with_its_message(tmp_path):
    def no_docker(command, **_):
        return subprocess.CompletedProcess(command, 125, stdout="", stderr="Unable to find image 'nope:local'")

    with pytest.raises(SystemExit, match="Unable to find image"):
        dg.solve_with_docker(tmp_path, image="nope:local", minutes=1, cpus=1, runner=no_docker)


def test_an_image_without_the_hard_report_is_called_outdated(tmp_path):
    def old_image(command, **_):
        (tmp_path / "output" / "result_Schedule.yaml").write_text("schedule: {}\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="Done.", stderr="")

    with pytest.raises(SystemExit, match="older than this tool"):
        dg.solve_with_docker(tmp_path, image="old:local", minutes=1, cpus=None, runner=old_image)
