# 2-4 apply_seiban_list

Adds the new seiban of the week to the plan. It reads the seiban list workbook and changes both the EnvConfig and the Schedule. The full design is in [Design.md](Design.md) ([設計書.md](設計書.md) in Japanese).

**In** `01_Schedule.yaml`, `01_EnvConfig.yaml` and the seiban list workbook (sheet `計画対象`). **Out** `02_Schedule.yaml`, `02_EnvConfig.yaml`, `02_DeletedItems.yaml` and, with `report = true` / `--report`, `02_apply_report.txt`. The input files are never changed.

## Run
Fill in the `config.txt` in this folder (see below), then:
```
python apply_seiban_list.py
```
`--config <file>` uses another settings file. Any option replaces the same setting of `config.txt` for that run; `--help` lists them, `--dry-run` reads and checks everything and writes nothing.

## config.txt
`key = value` lines, `#` starts a comment, an empty value means "not set", relative paths are relative to the folder of the file. Priority: command line, then `config.txt`, then the built-in default.

| Setting | Option | Meaning |
|---|---|---|
| `schedule`, `env` | `--schedule`, `--env` | the two input files of tool 2-2-3 |
| `seiban_list` | `--seiban-list` | the seiban list workbook |
| `sheet` | `--sheet` | sheet with the rows to handle (default `計画対象`) |
| `out_dir` | `--out-dir` | folder for the output (default: the folder of the schedule file) |
| `report` | `--report` / `--no-report` | write `02_apply_report.txt` (default: no) |

The tool stops with a message when an output file would overwrite an input file (for example when the inputs are already called `02_*` and `out_dir` is the same folder).

## What it does
The colour of the seiban cell tells what to do with a row:

| Colour | Meaning | What 2-4 does |
|---|---|---|
| white | new seiban | adds a workflow task to the Schedule (see below) |
| grey | already planned | nothing (2-2-3 handles changes of these) |
| pink | to be deleted | removes everything of that seiban from the Schedule, Fixed or not, and every Flexible trip that held that work (see below) |
| yellow | already planned, data edited | removes everything of that seiban, Fixed or not, and adds it again from the row (see below) |
| other | unknown | skipped, listed in the report |

For a pink row:
1. The workflow task of the seiban and every misc task whose name holds it (also next to another number) are removed, with all their assignment rows, past days included.
2. Every Flexible trip of the Schedule that holds removed work is deleted whole: the worker had removed work on a day from the start to the end of the trip. A Fixed trip stays (the report says "kept"). The work of other seiban that is left in a deleted trip stays and simply has no trip any more.
3. `02_DeletedItems.yaml` lists what was deleted: the modules, the misc tasks, every removed assignment row (worker, days, Fixed or Flexible) and every deleted (Flexible) trip. It is written on every run, empty when nothing was deleted, so an old list never stays behind. Tool 3-3 reads it and empties the matching cells and FI / FO in SU_Others.

For a yellow row (the macro colours a row yellow when its data differs from the master list):
- The row is checked like a white row first. If it cannot be added, nothing of the seiban is touched.
- If the seiban is one flexible module that the row would add unchanged (for example only the device name was edited), it stays as it is.
- Otherwise it is removed as for a pink row (so `02_DeletedItems.yaml` lists it and tool 3-3 empties its cells from today on) and added as for a white row. Work that was Fixed becomes flexible again. The full man-hours of the template are planned, also when a part is already done.

For every valid white row:
1. The customer, fab and region are found or added in the EnvConfig (matched by name; the same fab name under another customer is another fab). The region is the column `エリア` of the seiban list (older workbooks: `Region`). An empty one is taken from `搬入先テーブル` (its `Area` column; older workbooks: `Region`). A new region gets Sunday off (`unavailable_dates`, weekly `sun`).
2. The process template (`工程選択`) is matched to a workflow with the same operations and minimum / maximum workers. If there is none, a new workflow `wf<n>` (`wf<n>p<P>`, `wf<n>p<P>o<K>`) is created and the workers get skills for its operations (the highest level of the operations with the same work name).
3. One workflow task is added with the next free id `e<n>`: a phase task per process of the template (every phase starts on the first process's start date, so a later one can begin as soon as the one before is finished; each keeps its own end date from the row) and an operation task per work (man-hours from the template).

A white row is skipped, and nothing is created for it, when its seiban is not a module code, the template is missing or unusable, a process of the template has no start or end date (or the end is before the start), or the seiban already is a workflow task of the Schedule. A seiban on rows of two different colours (white, pink, yellow) is skipped on all of them.

Nothing is deleted from the EnvConfig, and existing workflows are never changed (a changed template creates a new workflow).

## Output
- The terminal shows counts only (modules added, changed and deleted, rows skipped, grey rows ignored, misc tasks deleted, trips deleted, entries added to the EnvConfig, number of warnings).
- The report has every change (`INFO`) and every doubt (`WARN`): skipped rows with the reason and the Excel row number, new customers, fabs, regions and workflows, skills, and the template of a new workflow that has the same works as an old one but other minimum / maximum workers.
- A file that did not change is copied unchanged.

## Notes
- The workbook is only read; recolouring the rows afterwards is done by the workbook's own macro.
- The output numbers (`02_*`) may change when the flow changes.
- Not handled yet: changing or swapping the template of a seiban that is already planned (to be decided with the team), the device name column, the available-from and desired due date columns.
- Tests: `python -m unittest discover -s tests` in this folder (they use small generated workbooks only).
