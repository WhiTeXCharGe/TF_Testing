"""Middle size: 400 workers, 300 seiban (not solve-tested)."""

WORKER_NUM = 400
MANAGER_NUM = 60
EQ_NUM = 300
WORKER_COMPANIES = [f"Company {c}" for c in "ABCDEFGH"]
AFFINITY_GROUP_NUM = 25
AFFINITY_GROUP_SIZE = (2, 5)
