"""Checks a solved schedule against the main hard rules, independently of the solver.

    python check_result.py datasets/<name>
"""
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import yaml


def parse(text: str) -> date:
    y, m, d = str(text).split("/")
    return date(int(y), int(m), int(d))


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check(folder: Path) -> int:
    env = load(folder / "input" / "EnvConfig.yaml")["environment"]
    before = load(folder / "input" / "Schedule.yaml")["schedule"]
    after = load(folder / "output" / "result_Schedule.yaml")["schedule"]

    workers = {w["id"]: w for w in env["worker_list"]}
    operations = {o["id"]: o for f in env["workflow_list"] for p in f["phase_list"] for o in p["operation_list"]}
    tasks, phases, modules = {}, {}, []
    for module in after["workflow_task_list"]:
        order = []
        for phase in module["phase_task_list"]:
            order.append(phase["id"])
            phases[phase["id"]] = phase
            for task in phase["operation_task_list"]:
                tasks[task["id"]] = (task, phase)
        modules.append(order)

    problems = defaultdict(list)
    worker_days = defaultdict(list)          # (worker, day) -> task ids
    task_hours = defaultdict(int)
    task_workers = defaultdict(set)
    phase_days = defaultdict(set)            # (phase, day) -> workers
    planned_phase_days = set()
    for row in after["assignment_list"]:
        worker, task_id = row["worker"], row["operation_task"]
        flexible = row["plan_flexibility"] != "Fixed"
        off = {d for u in workers[worker]["unavailable_dates"] for d in u.get("single", {}).get("days", [])}
        for item in row["work_date_list"]:
            day, hours = parse(item["date"]), item["hour"]
            if hours <= 0:
                continue
            worker_days[(worker, day)].append(task_id)
            if task_id not in tasks:
                continue
            task, phase = tasks[task_id]
            task_hours[task_id] += hours
            task_workers[task_id].add(worker)
            phase_days[(phase["id"], day)].add(worker)
            if not flexible:
                continue
            planned_phase_days.add((phase["id"], day))
            if task["operation"] not in workers[worker]["skill_map"]:
                problems["worker without the skill"].append(f"{worker} on {task_id}")
            if item["date"] in off:
                problems["work on a leave day"].append(f"{worker} {item['date']}")
            if day.weekday() >= 5:
                problems["work on a weekend"].append(f"{task_id} {item['date']}")
            if not parse(phase["start_date"]) <= day <= parse(phase["end_date"]):
                problems["outside the phase window"].append(f"{task_id} {item['date']}")

    for key, ids in worker_days.items():
        if len(ids) > 1:
            problems["two tasks on one day"].append(f"{key[0]} {key[1]} {ids}")
    for task_id, (task, _) in tasks.items():
        if task_hours[task_id] < task["workload_hours"]:
            problems["hours short"].append(f"{task_id} {task_hours[task_id]}/{task['workload_hours']}")
        operation = operations[task["operation"]]
        if len(task_workers[task_id]) > operation["max_worker_num"]:
            problems["too many workers"].append(task_id)
    for key in planned_phase_days:
        if not any(workers[w]["is_manager"] for w in phase_days[key]):
            problems["phase day without a manager"].append(f"{key[0]} {key[1]}")
    for order in modules:
        spans = []
        for phase_id in order:
            days = [d for (p, d) in phase_days if p == phase_id]
            if days:
                spans.append((phase_id, min(days), max(days)))
        for first, second in zip(spans, spans[1:]):
            if second[1] <= first[2]:
                problems["phase starts before the previous one ends"].append(f"{first[0]} -> {second[0]}")

    short_heads = [
        task_id for task_id, (task, _) in tasks.items()
        if len(task_workers[task_id]) < operations[task["operation"]]["min_worker_num"]
    ]
    used_days = sum(len(ids) for ids in worker_days.values())
    print(f"tasks={len(tasks)} rows={len(after['assignment_list'])} (input had {len(before['assignment_list'])})")
    print(f"worked worker-days={used_days}, tasks below min workers={len(short_heads)} {short_heads[:8]}")
    if not problems:
        print("OK: no broken rule found")
    for name, items in problems.items():
        print(f"{name}: {len(items)}  e.g. {items[:4]}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[1])))
