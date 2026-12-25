"""Makes synthetic data sets for the Timefold scheduler and, with --solve, solves them with Docker.

    python data_generation.py --config config_2wf_10seiban --count 5 --solve

Each set is datasets/<name>_s<seed>/ with input/ (EnvConfig.yaml, Schedule.yaml, SolverParams.yaml) and, when solved,
output/. config_base.py holds every setting; --config names a file that overrides some of them.

Every set has the same amount of work, leave and skills, spread evenly; the seed only changes who and where.
"""
import argparse
import contextlib
import importlib
import io
import math
import os
import random
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import yaml

import check_result

WEEKEND = ("sat", "sun")
HERE = Path(__file__).resolve().parent


class NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def load_config(name: str | None) -> dict:
    settings = {}
    for module_name in ["config_base"] + ([name] if name else []):
        module = importlib.import_module(module_name)
        settings.update({k: v for k, v in vars(module).items() if k.isupper()})
    return settings


def fmt(day: date) -> str:
    return day.strftime("%Y/%m/%d")


def parse(text: str) -> date:
    y, m, d = text.split("/")
    return date(int(y), int(m), int(d))


def is_working(day: date) -> bool:
    return day.weekday() < 5


def add_working_days(day: date, count: int) -> date:
    while count > 0:
        day += timedelta(days=1)
        if is_working(day):
            count -= 1
    return day


def workflow_defs(cfg: dict) -> list[dict]:
    """The workflows of the config with their ids filled in."""
    flows = []
    for w, flow in enumerate(cfg["WORKFLOWS"], start=1):
        wid = f"wf{w}"
        phases = []
        for number, name, window, operations in flow["phases"]:
            pid = f"{wid}p{number}"
            ops = [
                {"id": f"{pid}o{o}", "name": op[0], "trade": op[1], "min": op[2], "max": op[3], "hours": op[4]}
                for o, op in enumerate(operations, start=1)
            ]
            phases.append({"id": pid, "number": number, "name": name, "window": window, "ops": ops})
        flows.append({"id": wid, "weight": flow["weight"], "phases": phases})
    return flows


def regions(cfg: dict) -> list[dict]:
    items = [(f"r{i}", name) for i, name in enumerate(cfg["REGIONS"], start=1)]
    items.append(("r_other", "Other"))
    return [
        {
            "id": rid,
            "name": name,
            "max_stay_on": cfg["MAX_STAY_ON"],
            "max_annual_stay": cfg["MAX_ANNUAL_STAY"],
            "stay_off_interval": cfg["STAY_OFF_INTERVAL"],
            "unavailable_dates": [{"weekly": {"weekdays": list(WEEKEND)}}],
        }
        for rid, name in items
    ]


def fabs(cfg: dict) -> list[dict]:
    result = []
    for r in range(1, len(cfg["REGIONS"]) + 1):
        for i in range(cfg["FABS_PER_REGION"]):
            number = len(result) + 1
            result.append({
                "id": f"f{number}",
                "name": f"Fab {number}",
                "region": f"r{r}",
                "customer_company": f"c{i % len(cfg['CUSTOMERS']) + 1}",
                "unavailable_dates": [],
            })
    return result


def share(total: int, weights: dict[str, int]) -> list[str]:
    """`total` trade names in proportion to the weights (largest remainder)."""
    whole = sum(weights.values())
    counts = {k: total * v // whole for k, v in weights.items()}
    rest = sorted(weights, key=lambda k: (total * weights[k]) % whole, reverse=True)
    for k in rest[: total - sum(counts.values())]:
        counts[k] += 1
    return [k for k, n in counts.items() for _ in range(n)]


def spread(weights: dict, total: int) -> list:
    """`total` keys in proportion to the weights, each spread as evenly as possible along the list."""
    whole = sum(weights.values())
    made = dict.fromkeys(weights, 0)
    result = []
    for i in range(1, total + 1):
        key = max(weights, key=lambda k: weights[k] * i / whole - made[k])
        made[key] += 1
        result.append(key)
    return result


def mixed(weights: dict, total: int, rng: random.Random) -> list:
    """Like spread, shuffled inside each smallest repeating part, so every part keeps the proportion."""
    size = sum(weights.values()) // math.gcd(*weights.values())
    result = spread(weights, total)
    for first in range(0, total, size):
        part = result[first: first + size]
        rng.shuffle(part)
        result[first: first + size] = part
    return result


def chance(value: float, total: int) -> list[bool]:
    """Exactly that share of `total` flags is True, spread evenly."""
    yes = round(value * 100)
    return spread({True: yes, False: 100 - yes}, total)


def leave_days(cfg: dict, rng: random.Random, order: list[int], start: date, end: date) -> dict[int, list[date]]:
    """Weeks off and single days for the workers in `order` (workers of one trade are next to each other)."""
    working = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    working = [d for d in working if is_working(d)]
    weeks = chance(cfg["LEAVE_WEEK_CHANCE"], len(order))
    singles = spread(
        {n: round(w * 100) for n, w in zip(cfg["SINGLE_DAY_COUNTS"], cfg["SINGLE_DAY_WEIGHTS"])}, len(order)
    )
    offset, taken, deck, result = rng.random(), 0, [], {}
    for person, has_week, count in zip(order, weeks, singles):
        days = set()
        if has_week:
            # golden-ratio steps: any run of neighbours in `order` gets weeks far apart
            first = int((offset + taken * 0.618) % 1 * max(1, len(working) - 4))
            days.update(working[first: first + 5])
            taken += 1
        wanted = len(days) + count
        while len(days) < wanted:
            if not deck:
                deck = rng.sample(working, len(working))
            days.add(deck.pop())
        result[person] = sorted(days)
    return result


def workers(cfg: dict, rng: random.Random, flows: list[dict], start: date, end: date) -> list[dict]:
    ops = [op for f in flows for p in f["phases"] for op in p["ops"]]
    trades = share(cfg["WORKER_NUM"], cfg["TRADE_WEIGHTS"])
    managers = share(cfg["MANAGER_NUM"], cfg["TRADE_WEIGHTS"])
    is_manager = []
    for trade in trades:
        is_manager.append(trade in managers)
        if is_manager[-1]:
            managers.remove(trade)

    # trade by trade (managers together), random inside: every group gets its even part of what follows
    order = sorted(range(len(trades)), key=lambda i: (trades[i], is_manager[i], rng.random()))
    off_of = leave_days(cfg, rng, order, start, end)
    extra_of, given = {}, dict.fromkeys((op["id"] for op in ops), 0)
    for i, extra in zip(order, chance(cfg["EXTRA_SKILL_CHANCE"], len(order))):
        if extra:
            op = min((op for op in ops if op["trade"] != trades[i]), key=lambda op: (given[op["id"]], op["id"]))
            given[op["id"]] += 1
            extra_of[i] = op

    result = []
    for i, trade in enumerate(trades):
        skills = [op for op in ops if op["trade"] == trade]
        if i in extra_of:
            skills.append(extra_of[i])
        skills.sort(key=lambda op: op["id"])

        off = off_of[i]
        company = rng.randrange(len(cfg["WORKER_COMPANIES"])) + 1
        result.append({
            "id": f"w{i + 1}",
            "name": f"Worker {i + 1:02d}",
            "worker_company": f"wc{company}",
            "is_manager": is_manager[i],
            "skill_map": {op["id"]: rng.choices(cfg["SKILL_LEVELS"], cfg["SKILL_LEVEL_WEIGHTS"])[0] for op in skills},
            "worker_type_by_operation": {
                op["id"]: "regular" if rng.random() < cfg["REGULAR_CHANCE"] else "spot" for op in skills
            },
            "fab_suitability_map": [],
            "unavailable_dates": [{"single": {"days": [fmt(d) for d in off]}}] if off else [],
            "affinity": [f"wct{company}"],
            "description": {
                "業務形態": rng.choice(["社員", "社員", "派遣"]),
                "VISA": rng.choice(["有", "有", "有", "無"]),
                "海外運転": rng.choice(["可", "不可"]),
            },
        })
    return result


def affinity_tags(cfg: dict, rng: random.Random, people: list[dict]) -> list[dict]:
    tags = [{"id": f"wct{i}", "weight": cfg["COMPANY_TAG_WEIGHT"]} for i in range(1, len(cfg["WORKER_COMPANIES"]) + 1)]
    for i in range(1, cfg["AFFINITY_GROUP_NUM"] + 1):
        tags.append({"id": f"a{i}", "weight": rng.choices(cfg["AFFINITY_WEIGHTS"], cfg["AFFINITY_CHANCES"])[0]})
        for person in rng.sample(people, rng.randint(*cfg["AFFINITY_GROUP_SIZE"])):
            person["affinity"].append(f"a{i}")
    return tags


def environment(cfg: dict, flows: list[dict], people: list[dict], tags: list[dict]) -> dict:
    region_list = regions(cfg)
    ids = [r["id"] for r in region_list]
    return {
        "workflow_list": [
            {
                "id": f["id"],
                "name": f["id"],
                "phase_list": [
                    {
                        "id": p["id"],
                        "name": p["name"],
                        "operation_list": [
                            {
                                "id": op["id"],
                                "name": op["name"],
                                "work_hours": list(cfg["WORK_HOURS"]),
                                "min_worker_num": op["min"],
                                "max_worker_num": op["max"],
                            }
                            for op in p["ops"]
                        ],
                    }
                    for p in f["phases"]
                ],
            }
            for f in flows
        ],
        "region_list": region_list,
        "fab_list": fabs(cfg),
        "customer_company_list": [
            {"id": f"c{i}", "name": name, "unavailable_dates": []} for i, name in enumerate(cfg["CUSTOMERS"], start=1)
        ],
        "worker_company_list": [
            {
                "id": f"wc{i}",
                "name": name,
                "annual_overtime_limit": cfg["ANNUAL_OVERTIME_LIMIT"],
                "monthly_overtime_limit": cfg["MONTHLY_OVERTIME_LIMIT"],
                "unavailable_dates": [],
            }
            for i, name in enumerate(cfg["WORKER_COMPANIES"], start=1)
        ],
        "transite_day_map": [
            {"from": a, "to": b, "days": cfg["TRANSIT_DAYS"]} for a in ids for b in ids if a != b
        ],
        "affinity_tag": tags,
        "worker_list": people,
    }


def modules(cfg: dict, rng: random.Random, flows: list[dict], fab_list: list[dict], start: date) -> tuple[list, date]:
    order = mixed({f["id"]: f["weight"] for f in flows}, cfg["EQ_NUM"], rng)
    region_of = mixed({f"r{i}": 1 for i in range(1, len(cfg["REGIONS"]) + 1)}, cfg["EQ_NUM"], rng)
    by_id = {f["id"]: f for f in flows}
    result, last_end = [], start
    for n, wid in enumerate(order, start=1):
        mid = f"e{n}"
        # 2.5 starts 3 and 2 modules on alternate working days
        module_start = add_working_days(start, int((n - 1) / cfg["EQ_PER_DAY"]))
        phase_tasks, total = [], 0
        for p in by_id[wid]["phases"]:
            total += p["window"]
            phase_end = add_working_days(module_start, total - 1)
            last_end = max(last_end, phase_end)
            phase_tasks.append({
                "id": f"{mid}p{p['number']}",
                "name": p["name"],
                "description": None,
                "phase": p["id"],
                "start_date": fmt(module_start),
                "end_date": fmt(phase_end),
                "operation_task_list": [
                    {
                        "id": f"{mid}p{p['number']}o{o}",
                        "name": op["name"],
                        "description": None,
                        "operation": op["id"],
                        "workload_hours": op["hours"],
                        "color_code": None,
                    }
                    for o, op in enumerate(p["ops"], start=1)
                ],
            })
        result.append({
            "id": mid,
            "name": f"SU {1000 + n}A",
            "description": None,
            "workflow": wid,
            "fab": rng.choice([f for f in fab_list if f["region"] == region_of[n - 1]])["id"],
            "phase_task_list": phase_tasks,
        })
    return result, last_end


def fixed_rows(cfg: dict, rng: random.Random, people: list[dict], start: date, end: date):
    """Misc tasks already in the plan: (misc_task_list, assignment_list, trip_list)."""
    misc, rows, trips = [], [], []
    free_workers = [p for p in people if not p["is_manager"]]
    rng.shuffle(free_workers)

    def add(name: str, region: str, color: str, days_long: int):
        person = free_workers.pop()
        off = set(person["unavailable_dates"][0]["single"]["days"]) if person["unavailable_dates"] else set()
        while True:
            first = add_working_days(start, rng.randrange(15, 60))
            # Tuesday to Thursday start: the FI day before and FO day after stay in the same week
            days = [first + timedelta(days=i) for i in range(days_long)]
            around = [days[0] - timedelta(days=1)] + days + [days[-1] + timedelta(days=1)]
            if all(is_working(d) and fmt(d) not in off and d < end for d in around):
                break
        task_id = f"misc_{len(misc) + 1}"
        misc.append({
            "id": task_id, "name": name, "description": None, "workflow": None,
            "region": region, "color_code": color,
        })
        rows.append({
            "worker": person["id"],
            "operation_task": task_id,
            "start_date": fmt(days[0]),
            "end_date": fmt(days[-1]),
            "work_date_list": [{"date": fmt(d), "hour": 8} for d in days],
            "plan_flexibility": "Fixed",
            "description": None,
        })
        return person, around

    for _ in range(cfg["MISC_VISA_NUM"]):
        add("VISA", "r_other", "f4b183", 1)
    for _ in range(cfg["MISC_TRAINING_NUM"]):
        add("Training", "r_other", "a9d18e", 2)
    for _ in range(cfg["MISC_SITE_VISIT_NUM"]):
        region = f"r{rng.randrange(len(cfg['REGIONS'])) + 1}"
        person, around = add("Site visit", region, "9dc3e6", 3)
        trips.append({
            "worker": person["id"],
            "trips": [{
                "start_date": fmt(around[0]),
                "end_date": fmt(around[-1]),
                "region": region,
                "plan_flexibility": "Fixed",
                "description": None,
            }],
        })
    return misc, rows, trips


SOLVER_PARAMS = {
    "stage1_minutes": 10,
    "stage1_unimproved_seconds": 600,
    "stage1_stop_when_feasible": True,
    "stage2_enabled": True,
    "stage2_minutes": 3,
    "stage2_unimproved_seconds": 60,
    "allow_cut_fixed_trip": False,
    "write_score_files": True,
}


def write(path: Path, data: dict):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        yaml.dump(data, f, Dumper=NoAliasDumper, allow_unicode=True, sort_keys=False, width=200)


def generate(cfg: dict, out: Path) -> str:
    rng = random.Random(cfg["SEED"])
    start = parse(cfg["START_DATE"])
    flows = workflow_defs(cfg)
    module_list, last_end = modules(cfg, rng, flows, fabs(cfg), start)
    end = last_end + timedelta(days=4)
    people = workers(cfg, rng, flows, start, end)
    tags = affinity_tags(cfg, rng, people)
    misc, rows, trips = fixed_rows(cfg, rng, people, start, end)

    out.mkdir(parents=True, exist_ok=True)
    write(out / "EnvConfig.yaml", {"environment": environment(cfg, flows, people, tags)})
    write(out / "Schedule.yaml", {"schedule": {
        "plan_range": {"start_date": fmt(start), "end_date": fmt(end)},
        "workflow_task_list": module_list,
        "misc_task_list": misc,
        "assignment_list": rows,
        "trip_list": trips,
    }})
    write(out / "SolverParams.yaml", SOLVER_PARAMS)

    hours = sum(o["workload_hours"] for m in module_list for p in m["phase_task_list"] for o in p["operation_task_list"])
    return (f"workers={len(people)} managers={sum(p['is_manager'] for p in people)} seiban={len(module_list)}, "
            f"{fmt(start)} - {fmt(end)}, {hours} h")


def solve_with_docker(folder: Path, image: str, minutes: int, cpus: int | None, runner=subprocess.run):
    """Runs the scheduler image on folder/input; the results land in folder/output."""
    output = folder / "output"
    (output / "status").mkdir(parents=True, exist_ok=True)
    command = ["docker", "run", "--rm", "-e", "RUN_ID=datagen", "-e", f"TF_STAGE1_MINUTES={minutes}",
               "-v", f"{(folder / 'input').resolve()}:/work/input:ro",
               "-v", f"{output.resolve()}:/work/output",
               "-v", f"{(output / 'status').resolve()}:/work/status"]
    if cpus:
        command += ["--cpus", str(cpus)]
    try:
        done = runner(command + [image], capture_output=True, text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        raise SystemExit("docker was not found: install Docker Desktop, or run without --solve")
    console = done.stdout + done.stderr
    (output / "solver_console.txt").write_text(console, encoding="utf-8")
    if not (output / "hard_report.txt").exists():
        if (output / "result_Schedule.yaml").exists():
            raise SystemExit(f"the image {image} is older than this tool (no hard_report.txt): "
                             "build it again from web/Timefold, or name another one with --image")
        raise SystemExit(f"the solver did not run (exit {done.returncode}):\n{console[-1500:]}")


def judge_set(folder: Path) -> tuple[bool, str]:
    """(kept?, note) of a solved set: 0 hard, 0 medium for the solver and nothing found by check_result."""
    report = (folder / "output" / "hard_report.txt").read_text(encoding="utf-8")
    score = next(line.split(":", 1)[1].strip() for line in report.splitlines() if line.startswith("final score:"))
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        broken = check_result.check(folder)
    note = score
    if broken:
        note += "; " + "; ".join(said.getvalue().splitlines()[2:])
    return score.startswith("0hard/0medium/") and not broken, note


def make_sets(cfg: dict, name: str, root: Path, count: int, run=None, judge=judge_set, jobs: int = 1) -> list[Path]:
    """Writes `count` new sets, one seed each, from cfg["SEED"] on. A set that exists is never touched.

    With `run` (the solver) a set is kept only when `judge` accepts it; otherwise the next seed is tried.
    """
    root.mkdir(parents=True, exist_ok=True)
    made, seed, tried, limit = [], cfg["SEED"], 0, count * 3 + 2
    while len(made) < count and tried < limit:
        batch = []
        while len(batch) < min(jobs, count - len(made), limit - tried):
            if not (root / f"{name}_s{seed}").exists():
                batch.append(seed)
            seed += 1
        tried += len(batch)
        with tempfile.TemporaryDirectory(prefix="datagen-", ignore_cleanup_errors=True) as work:
            folders = [Path(work) / f"{name}_s{n}" for n in batch]
            summaries = [generate(cfg | {"SEED": n}, folder / "input") for n, folder in zip(batch, folders)]
            if run:
                print("solving " + ", ".join(f.name for f in folders) + " ...", flush=True)
                with ThreadPoolExecutor(len(folders)) as pool:
                    list(pool.map(run, folders))
            for folder, summary in zip(folders, summaries):
                ok, note = judge(folder) if run else (True, "")
                if not ok:
                    print(f"{folder.name}: not kept, {note}")
                    continue
                made.append(Path(shutil.move(folder, root / folder.name)))
                print(f"{folder.name}: {summary}" + (f", solved {note}" if note else ""), flush=True)
    if len(made) < count:
        raise SystemExit(f"only {len(made)} of {count} sets solved after {tried} seeds: try a higher --minutes, "
                         "or more workers or managers in the config")
    return made


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="config module that overrides config_base, e.g. config_2wf_10seiban")
    parser.add_argument("--count", type=int, default=1, help="how many sets (default 1)")
    parser.add_argument("--seed", type=int, help="first seed (default SEED of the config)")
    parser.add_argument("--solve", action="store_true", help="solve each set with Docker; keep only those at 0 hard")
    parser.add_argument("--minutes", type=int, default=3, help="solver time limit per set to reach 0 hard (default 3)")
    parser.add_argument("--jobs", type=int, default=1, help="sets solved at the same time (default 1)")
    parser.add_argument("--image", default="timefold-scheduler:local", help="scheduler image (default %(default)s)")
    parser.add_argument("--out", help="folder that gets the sets (default datasets)")
    args = parser.parse_args()
    module = args.config.removesuffix(".py") if args.config else None
    cfg = load_config(module)
    if args.seed is not None:
        cfg["SEED"] = args.seed

    run = None
    if args.solve:
        cpus = max(1, os.cpu_count() // args.jobs) if args.jobs > 1 else None
        def run(folder):
            solve_with_docker(folder, args.image, args.minutes, cpus)

    root = Path(args.out) if args.out else HERE / "datasets"
    made = make_sets(cfg, (module or "config_base").removeprefix("config_"), root, args.count, run=run, jobs=args.jobs)
    print(f"{len(made)} set(s) in {root}")


if __name__ == "__main__":
    main()
