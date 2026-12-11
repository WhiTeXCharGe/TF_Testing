package com.yourorg.scheduler;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.yourorg.scheduler.Characterization.ConstraintTotal;
import com.yourorg.scheduler.Characterization.Snapshot;
import com.yourorg.scheduler.calendar.SolveContext;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.EmployeeFact;
import com.yourorg.scheduler.model.SinglePassPlan;

/**
 * Manager rule: on every day on which work is planned for a phase of a module, at least one of the workers of that phase
 * that day is a manager ({@code phase-manager-every-day}, a hard penalty per day without one). A single task needs none.
 *
 * <p>Two modules (m1, m2), phase p1 with the tasks o1 and o2, phase p2 with the task o3. M is a manager, W1 and W2 are
 * not.
 */
class PhaseManagerTest {

    static final String RULE = "phase-manager-every-day";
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
        final StringBuilder rows = new StringBuilder();
        final List<String> workers = new ArrayList<>();
        int workload = 40;

        Scenario worker(String id, boolean manager, String skills, int... offDays) {
            StringBuilder off = new StringBuilder();
            for (int d : offDays) off.append(off.isEmpty() ? "" : ", ").append(date(d));
            StringBuilder map = new StringBuilder();
            for (String op : skills.split(" ")) map.append(map.isEmpty() ? "" : ", ").append(op).append(": 3");
            workers.add("  - {id: " + id + ", name: " + id + ", worker_company: wc, is_manager: " + manager
                    + ", skill_map: {" + map + "}, worker_type_by_operation: {}, fab_suitability_map: [], "
                    + "unavailable_dates: [" + off + "], affinity: []}\n");
            return this;
        }

        /** M (manager), W1 and W2, all skilled in every operation. */
        Scenario team() {
            return worker("M", true, "p1o1 p1o2 p2o1").worker("W1", false, "p1o1 p1o2 p2o1")
                    .worker("W2", false, "p1o1 p1o2 p2o1");
        }

        /** task: e.g. m1p1o1. */
        Scenario row(String worker, String task, String flexibility, int start, int days) {
            rows.append("  - worker: ").append(worker).append("\n    operation_task: ").append(task)
                .append("\n    start_date: ").append(date(start)).append("\n    end_date: ")
                .append(date(start + days - 1)).append("\n    work_date_list:\n");
            for (int d = start; d < start + days; d++) {
                rows.append("    - {date: ").append(date(d)).append(", hour: 8}\n");
            }
            rows.append("    plan_flexibility: ").append(flexibility).append('\n');
            return this;
        }
    }

    private static String module(String m, int workload) {
        return "  - id: " + m + "\n    name: Module " + m + "\n    workflow: wf1\n    fab: f1\n    phase_task_list:\n"
                + phase(m, "p1", 0, 9, workload, "o1", "o2") + phase(m, "p2", 10, PLAN_END - 1, workload, "o1");
    }

    private static String phase(String m, String p, int from, int to, int workload, String... ops) {
        StringBuilder sb = new StringBuilder("    - id: " + m + p + "\n      name: " + p + "\n      phase: " + p
                + "\n      start_date: " + date(from) + "\n      end_date: " + date(to) + "\n      operation_task_list:\n");
        for (String o : ops) {
            sb.append("          - id: ").append(m).append(p).append(o).append("\n            name: ").append(o)
              .append("\n            operation: ").append(p).append(o)
              .append("\n            workload_hours: ").append(workload).append('\n');
        }
        return sb.toString();
    }

    private SinglePassPlan build(Scenario s) throws Exception {
        String env = """
                environment:
                  workflow_list:
                  - id: wf1
                    name: Tool
                    phase_list:
                    - id: p1
                      name: Move In
                      operation_list:
                      - {id: p1o1, name: Mech, work_hours: [8], min_worker_num: 1, max_worker_num: 2}
                      - {id: p1o2, name: Elec, work_hours: [8], min_worker_num: 1, max_worker_num: 2}
                    - id: p2
                      name: Start Up
                      operation_list:
                      - {id: p2o1, name: Test, work_hours: [8], min_worker_num: 1, max_worker_num: 2}
                  fab_list:
                  - {id: f1, name: Fab One, region: r1, customer_company: c1, unavailable_dates: []}
                  region_list:
                  - {id: r1, name: R1, max_stay_on: 10000, max_annual_stay: 10000, stay_off_interval: 3, unavailable_dates: []}
                  customer_company_list:
                  - {id: c1, name: C1, unavailable_dates: []}
                  worker_company_list:
                  - {id: wc, name: WC, annual_overtime_limit: 10000, monthly_overtime_limit: 10000, unavailable_dates: []}
                  transite_day_map: []
                  affinity_tag: []
                  worker_list:
                """ + String.join("", s.workers);

        String sched = "schedule:\n  plan_range:\n    start_date: " + date(0) + "\n    end_date: " + date(PLAN_END)
                + "\n  workflow_task_list:\n" + module("m1", s.workload) + module("m2", s.workload)
                + "  misc_task_list: []\n  assignment_list:" + (s.rows.isEmpty() ? " []\n" : "\n" + s.rows);

        Path dir = Files.createTempDirectory(tmp, "in");
        Files.writeString(dir.resolve("EnvConfig.yaml"), env);
        Files.writeString(dir.resolve("Schedule.yaml"), sched);
        return Characterization.buildFrom(dir, dir.resolve("work"));
    }

    private static String date(int dayId) {
        return DAY0.plusDays(dayId).toString().replace('-', '/');
    }

    /** The rule's total when this many phase days have no manager. */
    private static ConstraintTotal uncovered(int days) {
        return days == 0 ? ZERO : new ConstraintTotal("-" + (days * 3) + "hard/0medium/0soft", days);
    }

    private ConstraintTotal initial(Scenario s) throws Exception {
        SolveContext.clear();
        return Characterization.initialTotals(build(s)).get(RULE);
    }

    // ------------------------------------------------------------------ what counts (no solving, exact totals)

    @Test
    void every_worked_day_of_a_phase_without_a_manager_is_penalised() throws Exception {
        assertEquals(uncovered(5), initial(new Scenario().team().row("W1", "m1p1o1", "Flexible", 0, 5)));
        // two tasks of the same phase on the same days: still one phase day each
        assertEquals(uncovered(5), initial(new Scenario().team()
                .row("W1", "m1p1o1", "Flexible", 0, 5).row("W2", "m1p1o2", "Flexible", 0, 5)));
    }

    @Test
    void one_manager_covers_all_tasks_of_the_phase() throws Exception {
        assertEquals(ZERO, initial(new Scenario().team()
                .row("W1", "m1p1o1", "Flexible", 0, 5).row("M", "m1p1o2", "Flexible", 0, 5)));
    }

    @Test
    void only_the_days_the_manager_works_are_covered() throws Exception {
        assertEquals(uncovered(2), initial(new Scenario().team()
                .row("W1", "m1p1o1", "Flexible", 0, 5).row("M", "m1p1o2", "Flexible", 0, 3)));
    }

    @Test
    void a_manager_of_another_phase_or_module_does_not_count() throws Exception {
        assertEquals(uncovered(5), initial(new Scenario().team()
                .row("W1", "m1p1o1", "Flexible", 0, 5).row("M", "m2p1o1", "Flexible", 0, 5)));
        assertEquals(uncovered(5), initial(new Scenario().team()
                .row("W1", "m1p1o1", "Flexible", 0, 5).row("M", "m1p2o1", "Flexible", 10, 5)));
    }

    @Test
    void a_fixed_manager_of_the_phase_counts() throws Exception {
        assertEquals(ZERO, initial(new Scenario().team()
                .row("W1", "m1p1o1", "Flexible", 0, 5).row("M", "m1p1o2", "Fixed", 0, 5)));
    }

    @Test
    void days_with_only_fixed_work_need_no_manager() throws Exception {
        // the planner fixed them: the solver cannot change who works there
        assertEquals(ZERO, initial(new Scenario().team().row("W1", "m1p1o1", "Fixed", 0, 3)));
    }

    @Test
    void a_manager_on_a_day_off_does_not_cover_it() throws Exception {
        Scenario s = new Scenario().worker("M", true, "p1o2", 2).worker("W1", false, "p1o1")
                .row("W1", "m1p1o1", "Flexible", 0, 5).row("M", "m1p1o2", "Flexible", 0, 5);
        assertEquals(uncovered(1), initial(s));
    }

    // ------------------------------------------------------------------ no task needs a manager of its own

    @Test
    void every_seat_can_take_a_non_manager_or_stay_empty() throws Exception {
        SinglePassPlan p = build(new Scenario().team());
        for (CrewSeat seat : p.seats) {
            if (seat.pinnedFixed) continue;
            List<EmployeeFact> range = seat.eligibleEmployeesForSeat();
            assertTrue(range.contains(CrewSeat.UNASSIGNED), "seat " + seat.id);
            assertTrue(range.stream().anyMatch(e -> e.id != 0 && !e.isManager), "seat " + seat.id);
        }
    }

    @Test
    void a_task_without_a_skilled_manager_is_accepted() throws Exception {
        // no manager has p1o1: before, this stopped the run with "No manager candidates"
        SinglePassPlan p = build(new Scenario().worker("M", true, "p1o2 p2o1").worker("W1", false, "p1o1"));
        assertTrue(!p.seats.isEmpty());
    }

    // ------------------------------------------------------------------ the solver keeps the rule

    @Test
    void the_solver_puts_a_manager_on_every_phase_day() throws Exception {
        // two managers (the first phase of both modules starts on day 0) and enough workers for two seats per task
        Scenario s = new Scenario().team().worker("M2", true, "p1o1 p1o2 p2o1");
        for (int i = 3; i <= 8; i++) s.worker("W" + i, false, "p1o1 p1o2 p2o1");
        Snapshot r = Characterization.analyze(Characterization.solveSeeded(build(s), STEPS, 42L));
        assertEquals(ZERO, r.constraints().get(RULE), r.score());
        assertTrue(r.score().startsWith("0hard/"), r.score());
    }

    @Test
    void with_too_few_managers_every_block_is_still_staffed() throws Exception {
        // one manager, but the first phase of both modules runs from day 0. The manager rule has the lowest hard weight:
        // it never takes hours from a block. (How many clashes the search leaves in this tight scenario depends on the
        // search path, so only the staffing is checked.)
        Scenario s = new Scenario().team().worker("W3", false, "p1o1 p1o2 p2o1").worker("W4", false, "p1o1 p1o2 p2o1")
                .worker("W5", false, "p1o1 p1o2 p2o1");
        Snapshot r = Characterization.analyze(Characterization.solveSeeded(build(s), STEPS, 42L));
        assertEquals(ZERO, r.constraints().get("block-no-underfill"), r.score());
    }

    @Test
    void without_any_manager_the_work_is_still_filled() throws Exception {
        Scenario s = new Scenario().worker("W1", false, "p1o1 p1o2 p2o1").worker("W2", false, "p1o1 p1o2 p2o1")
                .worker("W3", false, "p1o1 p1o2 p2o1");
        Snapshot r = Characterization.analyze(Characterization.solveSeeded(build(s), STEPS, 42L));
        // underfill costs 1 per missing hour since 2026-12-11 (it was 10): with no manager at all the search may leave
        // one block-day short (8 h here, the same at 3000 and 30000 steps) instead of paying for it with clash and
        // manager penalties, but the work is still mostly staffed
        String underfill = r.constraints().get("block-no-underfill").score();
        int missing = -Integer.parseInt(underfill.substring(0, underfill.indexOf("hard")));
        assertTrue(missing <= 16, "at most two block-days short: " + r.score());
        assertTrue(r.constraints().get(RULE).matches() > 0, r.score());
    }
}
