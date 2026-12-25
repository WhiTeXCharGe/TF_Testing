# Test data generator

Makes synthetic data sets for the Timefold scheduler and solves them. Needs Python with PyYAML, and Docker for `--solve`.

```
python data_generation.py --config config_2wf_10seiban --count 5 --solve
```

Each set is a folder `datasets/2wf_10seiban_s<seed>`:

- `input/` – `EnvConfig.yaml`, `Schedule.yaml`, `SolverParams.yaml`
- `output/` – the solved result (only with `--solve`)

With `--solve` a set is kept only when it reaches 0 hard and passes `check_result.py`; otherwise the next seed is tried.
An existing folder is never overwritten. A set takes a few minutes to solve.

| Option | Meaning |
|---|---|
| `--count 5` | number of sets (default 1) |
| `--seed 20` | first seed (default: `SEED` of the config) |
| `--solve` | solve and check each set |
| `--minutes 3` | time limit per set to reach 0 hard |
| `--jobs 4` | sets solved at the same time (needs more memory) |
| `--image NAME` | scheduler image (default `timefold-scheduler:local`) |

Build the image from `web/Timefold` first, and again after the scheduler changes:

```
docker build -t timefold-scheduler:local ../../Timefold
```

## Settings

`config_base.py` holds every setting. A config file only lists what it changes. `EQ_PER_DAY` is how many seiban start on
each working day (default 2.5). Every set of a config has the same amount of work, leave and skills; the seed changes who
has them and where each seiban is.

| Config | Size |
|---|---|
| `config_2wf_10seiban` | 2 workflows, 10 seiban, 72 workers, 19 managers |
| `config_400w_300seiban` | 400 workers, 300 seiban (not solve-tested) |
| `config_20250626` | 1,500 workers, 365 seiban (not solve-tested) |

`datasets/2wf_10seiban` is a solved example. To check any solved set again:

```
python check_result.py datasets/2wf_10seiban
```
