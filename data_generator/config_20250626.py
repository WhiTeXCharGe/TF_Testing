"""Large size: 1,500 workers, 365 seiban (not solve-tested)."""

WORKER_NUM = 1500
MANAGER_NUM = 225
EQ_NUM = 365
EQ_PER_DAY = 3.7
WORKER_COMPANIES = [f"Company {c}" for c in "ABCDEFGH"]
AFFINITY_GROUP_NUM = 86
AFFINITY_GROUP_SIZE = (2, 5)
