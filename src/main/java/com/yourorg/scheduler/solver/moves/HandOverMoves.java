package com.yourorg.scheduler.solver.moves;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;

import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.EmployeeFact;
import com.yourorg.scheduler.model.WorkerRules;
import com.yourorg.scheduler.solver.moves.CompoundMove.Change;

/**
 * A seat handed to another worker, with the block's length set to what the crew then needs for its hours, in one step.
 * A block held by a worker with a long leave is stretched over the leave; changing only the worker gives it far too many
 * hours and changing only the length leaves it short, so neither step is ever taken on its own.
 */
public class HandOverMoves extends AimedMoves {

    @Override
    CompoundMove draw(RandomGenerator random) {
        CrewSeat s = pick(index.seats, random);
        if (s == null || WorkerRules.isUnassigned(s.employee)) return null;
        BlockDecision b = index.blockOf(s);
        if (!PlanIndex.ready(b)) return null;
        EmployeeFact to = pick(index.range(s), random);
        if (to == null || to == s.employee || WorkerRules.isUnassigned(to)) return null;
        int days = index.daysNeeded(b, s, to);
        // the same length is the plain change move's work; a busy worker would only trade one broken rule for another
        if (days == 0 || days == b.days || days > b.maxDaysValue() || !index.freeFor(to, s, b, days)) return null;
        List<Change> changes = new ArrayList<>();
        changes.add(new Change(s, "employee", to));
        changes.addAll(reshapeAndPush(b, b.startDay, days, b.chosenHours()));
        return move("handOver", changes);
    }
}
