package com.yourorg.scheduler.solver.moves;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;

import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.EmployeeFact;
import com.yourorg.scheduler.model.WorkerRules;
import com.yourorg.scheduler.solver.moves.CompoundMove.Change;

/**
 * Workers change places: two seats of the same operation in different blocks, or everything one worker holds handed to
 * or exchanged with another (a pillar move limited to the workers each seat accepts).
 */
public class WorkerSwapMoves extends AimedMoves {

    @Override
    CompoundMove draw(RandomGenerator random) {
        CrewSeat a = pick(index.seats, random);
        if (a == null || WorkerRules.isUnassigned(a.employee)) return null;
        EmployeeFact from = a.employee;
        int kind = random.nextInt(4);
        if (kind <= 1) { // same operation, two blocks
            CrewSeat b = pick(index.seats, random);
            if (b == null || b.blockId == a.blockId || !b.opId.equals(a.opId) || b.employee == from
                    || WorkerRules.isUnassigned(b.employee)
                    || !index.allows(a, b.employee) || !index.allows(b, from)) {
                return null;
            }
            return move("swapSameOp", List.of(new Change(a, "employee", b.employee), new Change(b, "employee", from)));
        }
        EmployeeFact to = pick(index.range(a), random);
        if (to == null || to == from || WorkerRules.isUnassigned(to)) return null;
        List<Change> changes = new ArrayList<>();
        for (CrewSeat s : index.seats) {
            if (s.employee == from) {
                if (!index.allows(s, to)) return null;
                changes.add(new Change(s, "employee", to));
            } else if (kind == 3 && s.employee == to) {
                if (!index.allows(s, from)) return null;
                changes.add(new Change(s, "employee", from));
            }
        }
        return changes.size() < 2 || changes.size() > 12 ? null : move("pillar", changes);
    }
}
