package com.yourorg.scheduler.solver.moves;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.SinglePassPlan;

/** A phase that grows takes the later phases of its module with it. */
class PushLaterTest {

    private static BlockDecision block(int id, String module, int phase, int start, int days) {
        BlockDecision b = new BlockDecision();
        b.id = id;
        b.module = module;
        b.phaseNum = phase;
        b.windowStart = 0;
        b.windowEnd = 60;
        b.startDay = start;
        b.days = days;
        return b;
    }

    private static List<String> push(BlockDecision grown, int days, BlockDecision... blocks) {
        SinglePassPlan plan = new SinglePassPlan();
        plan.blocks = new ArrayList<>(List.of(blocks));
        plan.seats = new ArrayList<>();
        List<String> out = new ArrayList<>();
        for (CompoundMove.Change c : new PlanIndex(plan).pushLater(grown, grown.startDay, days)) {
            out.add(((BlockDecision) c.entity()).id + " " + c.variable() + "=" + c.value());
        }
        return out;
    }

    @Test
    void moves_each_later_phase_just_far_enough() {
        BlockDecision p1 = block(1, "e1", 1, 0, 1);
        BlockDecision p2 = block(2, "e1", 2, 1, 5);
        BlockDecision p3 = block(3, "e1", 3, 6, 3);
        BlockDecision other = block(4, "e2", 2, 1, 5);
        // p1 grows from one day to four (days 0..3): p2 starts on day 4 (ends 8), p3 on day 9
        assertEquals(List.of("2 startDay=4", "3 startDay=9"), push(p1, 4, p1, p2, p3, other));
    }

    @Test
    void leaves_a_later_phase_that_already_has_room() {
        BlockDecision p1 = block(1, "e1", 1, 0, 1);
        BlockDecision p2 = block(2, "e1", 2, 10, 5);
        assertEquals(List.of(), push(p1, 4, p1, p2));
    }
}
