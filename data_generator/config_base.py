"""Default settings of data_generation.py. Another config file only needs the values it changes."""

SEED = 0

# --- size ---
WORKER_NUM = 80
MANAGER_NUM = 20          # exact number of managers, spread over the trades
EQ_NUM = 30               # number of seiban (modules)
START_DATE = "2027/01/11"
EQ_PER_DAY = 2.5           # modules that start on each working day

# --- workflows ---
# Each phase: (number, name, window in working days, operations)
# Each operation: (name, trade, min_worker_num, max_worker_num, workload_hours)
# Ids are built as wf1p1o1 (workflow 1, phase 1, operation 1).
WORKFLOWS = [
    {
        "weight": 6,
        "phases": [
            (1, "p1", 15, [("Mech", "mech", 2, 4, 360), ("Elec", "elec", 1, 1, 80)]),
            (2, "p2", 15, [("Mech", "mech", 2, 4, 360), ("Elec", "elec", 1, 1, 80)]),
            (3, "p3", 10, [("Check", "qc", 1, 1, 80), ("Adjust", "adj", 1, 2, 160)]),
            (4, "p4", 6, [("Check", "qc", 1, 2, 80)]),
        ],
    },
    {
        "weight": 4,
        "phases": [
            (2, "p2", 15, [("Mech", "mech", 2, 4, 360), ("Elec", "elec", 1, 1, 80)]),
            (3, "p3", 10, [("Check", "qc", 1, 1, 80), ("Adjust", "adj", 1, 2, 160)]),
            (4, "p4", 6, [("Check", "qc", 1, 2, 80)]),
        ],
    },
]
WORK_HOURS = [10]          # hours per day an operation can be worked

# --- trades: share of the workers; a worker knows every operation of the trade ---
TRADE_WEIGHTS = {"mech": 12, "elec": 4, "adj": 5, "qc": 7}
EXTRA_SKILL_CHANCE = 0.25  # chance of one operation from another trade
SKILL_LEVELS = (1, 2, 3)
SKILL_LEVEL_WEIGHTS = (0.25, 0.33, 0.42)
REGULAR_CHANCE = 0.8       # worker_type_by_operation: regular, else spot

# --- regions, customers, worker companies ---
REGIONS = ["America", "Germany", "Taiwan"]
FABS_PER_REGION = 2
MAX_STAY_ON = 10000
MAX_ANNUAL_STAY = 10000
STAY_OFF_INTERVAL = 3
TRANSIT_DAYS = 1
CUSTOMERS = ["Customer A", "Customer B"]
WORKER_COMPANIES = ["Company A", "Company B", "Company C"]
MONTHLY_OVERTIME_LIMIT = 10000
ANNUAL_OVERTIME_LIMIT = 10000

# --- affinity ---
COMPANY_TAG_WEIGHT = 2
AFFINITY_GROUP_NUM = 6
AFFINITY_WEIGHTS = (-2, -1, 1, 2)
AFFINITY_CHANCES = (0.15, 0.25, 0.40, 0.20)
AFFINITY_GROUP_SIZE = (2, 4)

# --- leave: chance of a week off, and of a few single days ---
LEAVE_WEEK_CHANCE = 0.25
SINGLE_DAY_COUNTS = (0, 1, 2, 3)
SINGLE_DAY_WEIGHTS = (0.45, 0.30, 0.15, 0.10)

# --- Fixed rows that are already in the plan ---
MISC_VISA_NUM = 2          # visa days (neutral region r_other)
MISC_TRAINING_NUM = 2      # training days (neutral region r_other)
MISC_SITE_VISIT_NUM = 1    # work visit in a real region, with a Fixed trip_list entry
