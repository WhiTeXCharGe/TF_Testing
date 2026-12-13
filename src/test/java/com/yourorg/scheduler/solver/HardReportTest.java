package com.yourorg.scheduler.solver;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.yourorg.scheduler.build.PlanBuilder;
import com.yourorg.scheduler.calendar.SolveContext;
import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.SinglePassPlan;

/** hard_report.txt: what it says about a plan that breaks rules. */
class HardReportTest {

    private static final Path SMALL = Paths.get("src/test/resources/fixtures/small");

    @TempDir
    Path tmp;

    @BeforeEach
    @AfterEach
    void resetContext() {
        SolveContext.clear();
    }

    private PlanBuilder.BuiltProblem build(String monthlyLimit) throws Exception {
        String env = Files.readString(SMALL.resolve("EnvConfig.yaml"), StandardCharsets.UTF_8);
        if (monthlyLimit != null) {
            env = env.replaceAll("monthly_overtime_limit: *\\d+", "monthly_overtime_limit: " + monthlyLimit);
        }
        Files.writeString(tmp.resolve("EnvConfig.yaml"), env, StandardCharsets.UTF_8);
        Files.copy(SMALL.resolve("Schedule.yaml"), tmp.resolve("Schedule.yaml"));
        return PlanBuilder.buildProblem(tmp.resolve("EnvConfig.yaml").toString(),
                tmp.resolve("Schedule.yaml").toString());
    }

    private static String report(PlanBuilder.BuiltProblem bp) {
        SinglePassPlan p = bp.plan;
        for (BlockDecision b : p.blocks) {
            if (b.startDay == null) b.startDay = b.windowStart;
            if (b.days == null) b.days = 1;
        }
        for (CrewSeat s : p.seats) if (s.employee == null) s.employee = CrewSeat.UNASSIGNED;
        return HardReport.render(SolverFactories.forTests(1, 1L), p, bp.sch, "solver: test");
    }

    @Test
    void lists_short_blocks_with_their_candidates() throws Exception {
        String text = report(build(null));
        assertTrue(text.contains("final score: -"), text);
        assertTrue(text.contains("block-no-underfill"), text);
        assertTrue(text.contains("== 4. Blocks (tasks) with a problem =="), text);
        assertTrue(text.contains("hours: needed "), text);
        assertTrue(text.contains("candidates "), text);
    }

    @Test
    void names_what_the_fixed_rows_break_on_their_own() throws Exception {
        String text = report(build("1"));
        String fixedPart = text.substring(text.indexOf("== 2."), text.indexOf("== 3."));
        assertTrue(fixedPart.contains("emp-monthly-overtime-limit: w"), text);
        assertTrue(fixedPart.contains("over the monthly limit of 1 h (Fixed rows alone: "), text);
    }
}
