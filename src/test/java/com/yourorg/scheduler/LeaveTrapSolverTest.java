package com.yourorg.scheduler;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.DayOfWeek;
import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.util.List;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.yourorg.scheduler.build.PlanBuilder;
import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.SinglePassPlan;
import com.yourorg.scheduler.solver.SolverFactories;
import com.yourorg.scheduler.calendar.SolveContext;

/**
 * A task held by a worker with a long leave in the middle of it: the task runs on after the phase's manager has left, and
 * no change of one variable helps. Another worker on the same block works through the leave days (far too many hours); a
 * shorter block with the same worker is short of hours. Worker and length have to change in one move.
 */
class LeaveTrapSolverTest {

    private static final DateTimeFormatter DAY = DateTimeFormatter.ofPattern("yyyy/MM/dd");

    private static final String ENV = """
            environment:
              workflow_list:
              - id: wf1
                name: Tool
                phase_list:
                - id: p1
                  name: Setup
                  operation_list:
                  - {id: p1o1, name: Mech, work_hours: [10], min_worker_num: 1, max_worker_num: 1}
                  - {id: p1o2, name: Elec, work_hours: [10], min_worker_num: 1, max_worker_num: 1}
              fab_list:
              - {id: f1, name: Fab, region: r1, customer_company: c1, unavailable_dates: []}
              region_list:
              - {id: r_other, name: Other, max_stay_on: 10000, max_annual_stay: 10000, stay_off_interval: 3, unavailable_dates: []}
              - {id: r1, name: Region, max_stay_on: 10000, max_annual_stay: 10000, stay_off_interval: 3, unavailable_dates: [{weekly: {weekdays: [sun]}}]}
              customer_company_list:
              - {id: c1, name: Customer, unavailable_dates: []}
              worker_company_list:
              - {id: wc1, name: Company, annual_overtime_limit: 10000, monthly_overtime_limit: 10000, unavailable_dates: []}
              transite_day_map: []
              affinity_tag: []
              worker_list:
              - {id: m1, name: Manager, worker_company: wc1, is_manager: true, skill_map: {p1o1: 3}, worker_type_by_operation: {}, fab_suitability_map: [], unavailable_dates: [], affinity: []}
              - {id: a, name: OnLeave, worker_company: wc1, is_manager: false, skill_map: {p1o2: 3}, worker_type_by_operation: {}, fab_suitability_map: [], unavailable_dates: [{single: {days: [LEAVE]}}], affinity: []}
              - {id: b, name: Free, worker_company: wc1, is_manager: false, skill_map: {p1o2: 2}, worker_type_by_operation: {}, fab_suitability_map: [], unavailable_dates: [], affinity: []}
            """;

    private static final String SCHEDULE = """
            schedule:
              plan_range: {start_date: 2027/02/01, end_date: 2027/03/31}
              workflow_task_list:
              - id: e1
                name: Module
                workflow: wf1
                fab: f1
                phase_task_list:
                - id: e1p1
                  name: Setup
                  phase: p1
                  start_date: 2027/02/01
                  end_date: 2027/03/31
                  operation_task_list:
                  - {id: e1p1o1, name: Mech, operation: p1o1, workload_hours: 160}
                  - {id: e1p1o2, name: Elec, operation: p1o2, workload_hours: 150}
              misc_task_list: []
              assignment_list:
            MECH
            ELEC
            """;

    @TempDir
    Path tmp;

    @BeforeEach
    @AfterEach
    void resetContext() {
        SolveContext.clear();
    }

    private static List<LocalDate> days(LocalDate from, LocalDate to) {
        return from.datesUntil(to.plusDays(1)).toList();
    }

    private static String row(String worker, String task, List<LocalDate> worked) {
        StringBuilder sb = new StringBuilder("  - worker: " + worker + "\n    operation_task: " + task
                + "\n    plan_flexibility: Flexible\n    start_date: " + DAY.format(worked.get(0))
                + "\n    end_date: " + DAY.format(worked.get(worked.size() - 1)) + "\n    work_date_list:\n");
        for (LocalDate d : worked) sb.append("    - {date: ").append(DAY.format(d)).append(", hour: 10}\n");
        return sb.toString().stripTrailing();
    }

    @Test
    void one_search_hands_the_task_to_a_free_worker_and_shortens_it() throws Exception {
        List<LocalDate> leave = days(LocalDate.of(2027, 2, 13), LocalDate.of(2027, 2, 28));
        List<LocalDate> mech = days(LocalDate.of(2027, 2, 1), LocalDate.of(2027, 2, 18)).stream()
                .filter(d -> d.getDayOfWeek() != DayOfWeek.SUNDAY).toList();                    // 16 days
        List<LocalDate> elec = days(LocalDate.of(2027, 2, 1), LocalDate.of(2027, 3, 4)).stream()
                .filter(d -> d.getDayOfWeek() != DayOfWeek.SUNDAY && !leave.contains(d)).toList(); // 15 days
        Path env = tmp.resolve("EnvConfig.yaml");
        Path schedule = tmp.resolve("Schedule.yaml");
        Files.writeString(env, ENV.replace("LEAVE", String.join(", ", leave.stream().map(DAY::format).toList())),
                StandardCharsets.UTF_8);
        Files.writeString(schedule, SCHEDULE.replace("MECH", row("m1", "e1p1o1", mech))
                .replace("ELEC", row("a", "e1p1o2", elec)), StandardCharsets.UTF_8);

        SinglePassPlan plan = PlanBuilder.buildProblem(env.toString(), schedule.toString()).plan;
        // time limits, not a step limit: in the trap no move is accepted, so a step would never end
        SinglePassPlan best = SolverFactories.build(new Class<?>[] {BlockDecision.class, CrewSeat.class},
                1, 10, "0hard/*medium/*soft", 1L).buildSolver().solve(plan);

        assertEquals(0, best.getScore().hardScore(), best.getScore().toString());
    }
}
