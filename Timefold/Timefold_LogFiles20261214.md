# Timefold log files

What the solver writes during a run, and which file to open for which question.

## Where to find them

| Run | Place |
|---|---|
| Azure Batch | Blob `output/<runId>/`, after the task ends. Only the files marked "yes" below |
| Local (MockServer) | the run's output folder, all files |
| Docker by hand | the folder mounted as `/work/output`, all files |

## Which file to open

| Question | Open |
|---|---|
| Hard score is not 0. Why? | `hard_report.txt`, then `score_progress.txt` |
| Was some input skipped or changed? | `load_log.txt` |
| FI/FO is missing or looks wrong | `trip_warnings.txt` |
| Did the score still improve when the time ran out? | `score_progress.txt` |
| Hard is 0 but the plan looks odd | `final_score.txt` |
| The run failed and there is no result | `status/<runId>.json` (`error`), then the task's `stderr.txt` in Azure Batch |

## All files

| File | What it holds | Written | In Azure Blob |
|---|---|---|---|
| `hard_report.txt` | broken hard rules and their causes | after stage 1, again at the end | yes |
| `score_progress.txt` | one entry per better score found | during the search | yes |
| `load_log.txt` | what was read, skipped or changed | at load, a few lines after the solve | yes |
| `trip_warnings.txt` | trip_list problems | with the result, **only if there are any** | yes |
| `initial_score.txt` | score of the plan before solving | before stage 1 | no |
| `stage1_score.txt` | score after stage 1, rule by rule | after stage 1 | no |
| `final_score.txt` | score of the result, rule by rule | at the end | no |
| `solver_log.txt` | short summary of the run | at the end | no |

`write_score_files: false` turns off `hard_report.txt`, `score_progress.txt` and the three `*_score.txt` files.

Times inside the files are the container's clock (UTC unless the machine is set otherwise).

## Reading a score

`0hard/0medium/-1200soft`

- **hard**: broken rules. 0 is required.
- **medium**: important shortages, for example fewer workers than the minimum. Should be 0.
- **soft**: preferences (balance, early start, affinity). A negative number is normal. Compare it only between runs of the
  same input.

## hard_report.txt

The first file for a hard score that is not 0. Workers and tasks appear by their ids.

| Section | Content |
|---|---|
| top | final score and how it was solved (number of searches, time limits, processors, memory) |
| 1 | each broken rule, its penalty, and how much of it the Fixed rows cause by themselves |
| 2 | problems caused by Fixed data alone: **solving longer will not help**, change the data or the limit |
| 3 | workers with a double booking, no travel time, or over an overtime or stay limit |
| 4 | tasks short of hours or workers: hours needed and planned, date window, candidates and why they are busy |
| 5 | what to try |

## score_progress.txt

    Stage1.2 | t+   21s | total=-150hard/0medium/-275327soft
              block-no-underfill          score=-150hard/0medium/0soft     matches=2

- `Stage1.1`, `Stage1.2`, ...: searches running at the same time. `Stage2` is the polish stage.
- `t+   21s`: seconds since that search started.
- The indented lines list only the hard and medium rules still broken. `matches` is how many cases there are.
- If better scores still appear at the very end, a longer `stage1_minutes` may help. If nothing changes for a long time,
  read `hard_report.txt`.

## load_log.txt

It starts with a summary (number of workers, tasks, Fixed rows, date range), then tagged lines:

| Tag | Meaning |
|---|---|
| `[W0001]` | one task: allowed date window, min/max workers, allowed hours per day |
| `[INIT-BLOCK]` | start and length taken from the previous plan |
| `[INIT-BLOCK-PHASE1-CLAMP]`, `[INIT-BLOCK-SKIP]` | that previous value was moved or not used |
| `[NORMALIZE-INITIAL]` | count of previous values dropped because they are no longer allowed |
| `[manager] WARN` | no manager can work on any task of a phase |
| `[trips] WARN` | a trip_list problem, or a Fixed task that conflicts with a Fixed trip |
| `[trips] ERROR` | a trip could not be created: **no FI/FO is written for it** |
| `[VALIDATE]` | a worker with two tasks, or too many hours, on one day in the result. `(FIXED)` marks rows from the input |
| `[WARN]` | a note about the input, for example task windows outside the plan range |
| `[SCORE-FILE-FAILED]` | a score file or report could not be written (the result itself is not affected) |

The file can be large. Search for `ERROR`, `WARN` or a worker id.

## trip_warnings.txt

One line per problem. No file means no problem.

| Line starts with | Meaning |
|---|---|
| `fixed task conflicts with fixed trip` | a Fixed row is on a travel day of a Fixed trip, or inside it in another region. Both are kept |
| `fixed_trip_conflict` | the same kind of clash, found while the output trips are built. Nothing is changed |
| `trip_skipped` | a trip was not created. `reason=work_on_fi_day` or `work_on_fo_day`: other work on the travel day |
| `region_conflict_day` | work in two regions on the same day |
| `cut_fixed_trip` | a Fixed trip was removed because no work in its region falls inside it |
| `trip_list ...` | an entry of the input `trip_list` is wrong or incomplete |

With `trip_validation: strict`, a problem in the input `trip_list` stops the run (`InvalidInputData`).

## Score files

- `initial_score.txt`, `stage1_score.txt`, `final_score.txt`: every rule with its total and number of cases, followed by up
  to 100 examples (200 in the initial one). `...` means there are more.
- The headers inside all three mention "pre-solve" and "initial score"; go by the file name for the moment it shows.
- `solver_log.txt`: duration of each stage, final score, date range, module lists and one total per rule. Good for comparing
  runs.
