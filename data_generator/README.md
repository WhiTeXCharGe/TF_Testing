# Test data generator

Makes synthetic `EnvConfig.yaml`, `Schedule.yaml` and `SolverParams.yaml` for the Timefold scheduler. Needs Python with PyYAML.

```
python data_generation.py --config config_2wf_10seiban
python check_result.py datasets/2wf_10seiban
```

The first command writes `datasets/2wf_10seiban/input`. Put the solver result in `datasets/2wf_10seiban/output`, then run the
second command to check it.

`config_base.py` holds every setting. A config file only lists what it changes. `EQ_PER_DAY` is how many seiban start on
each working day (default 2.5).

| Config | Size |
|---|---|
| `config_2wf_10seiban` | 2 workflows, 10 seiban, 72 workers, 19 managers |
| `config_400w_300seiban` | 400 workers, 300 seiban (not solve-tested) |
| `config_20250626` | 1,500 workers, 365 seiban (not solve-tested) |

## Solving with Docker

From this folder, with a scheduler image built from `web/Timefold`:

```
docker run --rm -e RUN_ID=datagen -v "${PWD}/datasets/2wf_10seiban/input:/work/input:ro" -v "${PWD}/datasets/2wf_10seiban/output:/work/output" -v "${PWD}/datasets/2wf_10seiban/output/status:/work/status" timefold-scheduler:local
```

## How tight `2wf_10seiban` is

With the default random seed it reaches 0 hard in under a minute (4 searches). With 18 managers or 70 workers it did not reach
0 hard in 3 minutes. It depends on the seed: with another one it stayed above 0 hard for 10 minutes, with one or two tasks
short of hours.
