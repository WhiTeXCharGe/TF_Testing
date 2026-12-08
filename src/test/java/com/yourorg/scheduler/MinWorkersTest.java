package com.yourorg.scheduler;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.util.HashSet;
import java.util.Set;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.yourorg.scheduler.Characterization.ConstraintTotal;
import com.yourorg.scheduler.Characterization.Snapshot;
import com.yourorg.scheduler.calendar.SolveContext;
import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.SinglePassPlan;
import com.yourorg.scheduler.model.WorkerRules;

/**
 * {@code min_worker_num}: an operation task wants at least this many different workers (its own value in Schedule.yaml,
 * else the EnvConfig operation's). {@code block-min-workers} is a medium penalty, so it never breaks a hard rule and
 * never empties another block.
 *
 * <p>One module with one task of {@code workload} hours in a 20 day window; every worker is a manager with the skill.
 */
class MinWorkersTest {

    static final String MIN = "block-min-workers";
    static final LocalDate DAY0 = LocalDate.of(2027, 1, 11);
    static final int PLAN_END = 20;
    static final int STEPS = 3000;
    static final ConstraintTotal ZERO = new ConstraintTotal("0hard/0medium/0soft", 0);

    @TempDir
    Path tmp;

    @BeforeEach
    @AfterEach
    void resetContext() {
        SolveContext.clear();
    }

    // ------------------------------------------------------------------ scenario builder

    static final class Scenario {
        int workers = 5;
        int envMin = 1, envMax = 5;
        int workload = 80;
        String taskExtra = "";
        final StringBuilder rows = new StringBuilder();

        Scenario workers(int n) { workers = n; return this; }
        Scenario env(int min, int max) { envMin = min; envMax = max; return this; }
        Scenario workload(int hours) { workload = hours; return this; }
        Scenario task(String yaml) { taskExtra += "            " + yaml + "\n"; return this; }
        Scenario row(String worker, String flexibility, int start, int days) {
            rows.append("  - worker: ").append(worker).append("\n    operation_task: m1p1o1\n    start_date: ")
                .append(date(start)).append("\n    end_date: ").append(date(start + days - 1))
                .append("\n    work_date_list:\n");
            for (int d = start; d < start + days; d++) {
                rows.append("    - {date: ").append(date(d)).append(", hour: 8}\n");
            }
            rows.append("    plan_flexibility: ").append(flexibility).append('\n');
            return this;
        }
    }

    private SinglePassPlan build(Scenario s) throws Exception {
        StringBuilder workers = new StringBuilder();
        for (int i = 1; i <= s.workers; i++) {
            workers.append("  - {id: W").append(i).append(", name: Worker ").append(i)
                .append(", worker_company: wc, is_manager: true, skill_map: {p1o1: 3}, worker_type_by_operation: {}, ")
                .append("fab_suitability_map: [], unavailable_dates: [], affinity: []}\n");
        }
        String env = """
                environment:
                  workflow_list:
                  - id: wf1
                    name: Tool
                    phase_list:
                    - id: p1
                      name: Move In
                      operation_list:
                      - id: p1o1
                        name: Mech
                        work_hours: [8]
                        min_worker_num: %d
                        max_worker_num: %d
                  fab_list:
                  - {id: f1, name: Fab One, region: r1, customer_company: c1, unavailable_dates: []}
                  region_list:
                  - {id: r_other, name: Other, max_stay_on: 10000, max_annual_stay: 10000, stay_off_interval: 3, unavailable_dates: []}
                  - {id: r1, name: R1, max_stay_on: 10000, max_annual_stay: 10000, stay_off_interval: 3, unavailable_dates: []}
                  customer_company_list:
                  - {id: c1, name: C1, unavailable_dates: []}
                  worker_company_list:
                  - {id: wc, name: WC, annual_overtime_limit: 10000, monthly_overtime_limit: 10000, unavailable_dates: []}
                  transite_day_map: []
                  affinity_tag: []
                  worker_list:
                """.formatted(s.envMin, s.envMax) + workers;

        String sched = "schedule:\n  plan_range:\n    start_date: " + date(0) + "\n    end_date: " + date(PLAN_END)
                + "\n  workflow_task_list:\n  - id: m1\n    name: Module 1\n    workflow: wf1\n    fab: f1\n"
                + "    phase_task_list:\n    - id: m1p1\n      name: Move In\n      phase: p1\n      start_date: "
                + date(0) + "\n      end_date: " + date(PLAN_END - 1) + "\n      operation_task_list:\n"
                + "          - id: m1p1o1\n            name: Mech\n            operation: p1o1\n"
                + "            workload_hours: " + s.workload + "\n" + s.taskExtra
                + "  misc_task_list: []\n  assignment_list:" + (s.rows.isEmpty() ? " []\n" : "\n" + s.rows);

        Path dir = Files.createTempDirectory(tmp, "in");
        Files.writeString(dir.resolve("EnvConfig.yaml"), env);
        Files.writeString(dir.resolve("Schedule.yaml"), sched);
        return Characterization.buildFrom(dir, dir.resolve("work"));
    }

    private static String date(int dayId) {
        return DAY0.plusDays(dayId).toString().replace('-', '/');
    }

    private static ConstraintTotal missing(int workers) {
        return new ConstraintTotal("0hard/-" + (workers * 10000) + "medium/0soft", 1);
    }

    private ConstraintTotal initial(Scenario s) throws Exception {
        SolveContext.clear();
        return Characterization.initialTotals(build(s)).get(MIN);
    }

    // ------------------------------------------------------------------ what counts (no solving, exact totals)

    @Test
    void each_missing_worker_is_penalised() throws Exception {
        assertEquals(missing(2), initial(new Scenario().env(3, 5).row("W1", "Flexible", 0, 10)));
        assertEquals(ZERO, initial(new Scenario().env(2, 5).row("W1", "Flexible", 0, 10)
                .row("W2", "Flexible", 0, 10)));
    }

    @Test
    void the_task_value_wins_over_env_config() throws Exception {
        assertEquals(missing(2), initial(new Scenario().env(1, 5).task("min_worker_num: 3")
                .row("W1", "Flexible", 0, 10)));
        assertEquals(ZERO, initial(new Scenario().env(3, 5).task("min_worker_num: 1")
                .row("W1", "Flexible", 0, 10)));
    }

    @Test
    void the_recommended_range_is_a_separate_rule() throws Exception {
        assertEquals(ZERO, initial(new Scenario().env(1, 5)
                .task("recommends_worker_min: 3").task("recommends_worker_max: 3").row("W1", "Flexible", 0, 10)));
    }

    @Test
    void the_same_worker_twice_counts_once() throws Exception {
        assertEquals(missing(1), initial(new Scenario().env(2, 5).row("W1", "Flexible", 0, 10)
                .row("W1", "Flexible", 0, 10)));
    }

    @Test
    void a_fixed_worker_of_the_task_counts_while_the_block_overlaps_it() throws Exception {
        // W2 is fixed on days 0..1 (16 h of the 80 h); the block of W1 starts on day 0
        assertEquals(ZERO, initial(new Scenario().env(2, 5).row("W2", "Fixed", 0, 2)
                .row("W1", "Flexible", 0, 8)));
        // fixed on days 15..16, after the block (days 0..7) has ended
        SolveContext.clear();
        assertEquals(missing(1), initial(new Scenario().env(2, 5).row("W2", "Fixed", 15, 2)
                .row("W1", "Flexible", 0, 8)));
    }

    // ------------------------------------------------------------------ the solver reaches the minimum

    private record Solved(Snapshot snapshot, Set<String> workers, BlockDecision block) {}

    private Solved solve(Scenario s) throws Exception {
        SinglePassPlan best = Characterization.solveSeeded(build(s), STEPS, 42L);
        BlockDecision block = best.blocks.stream().filter(b -> b.id != 0).findFirst().orElseThrow();
        Set<String> workers = new HashSet<>();
        for (CrewSeat seat : best.seats) {
            if (seat.blockId == block.id && !WorkerRules.isUnassigned(seat.employee)) workers.add(seat.employee.wid);
        }
        return new Solved(Characterization.analyze(best), workers, block);
    }

    @Test
    void adds_workers_to_a_long_one_worker_plan_and_shortens_it() throws Exception {
        // warm start: one worker for 10 days. Three workers need 4 days (3 x 3 days x 8 h = 72 < 80 <= 96)
        Solved r = solve(new Scenario().env(3, 5).row("W1", "Flexible", 0, 10));
        assertEquals(3, r.workers().size(), r.snapshot().score());
        assertTrue(r.snapshot().score().startsWith("0hard/0medium/"), r.snapshot().score());
        assertTrue(3 * (r.block().days - 1) * 8 <= 80, "block is longer than needed: " + r.block().days + " days");
    }

    @Test
    void a_minimum_that_cannot_be_reached_still_fills_the_work() throws Exception {
        // only two workers exist: one is missing, but no hard rule is broken and the work is done
        Solved r = solve(new Scenario().workers(2).env(3, 5).row("W1", "Flexible", 0, 10));
        assertEquals(2, r.workers().size(), r.snapshot().score());
        assertEquals(missing(1), r.snapshot().constraints().get(MIN));
        assertTrue(r.snapshot().score().startsWith("0hard/"), r.snapshot().score());
    }
}
