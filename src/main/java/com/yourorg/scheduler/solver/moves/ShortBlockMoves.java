package com.yourorg.scheduler.solver.moves;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;

import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.EmployeeFact;
import com.yourorg.scheduler.model.WorkerRules;
import com.yourorg.scheduler.solver.moves.CompoundMove.Change;

/** For a block short of hours: a free worker on an empty seat, a longer block, or both. */
public class ShortBlockMoves extends AimedMoves {

    @Override
    CompoundMove draw(RandomGenerator random) {
        BlockDecision b = pick(index.shortBlocks(), random);
        if (!PlanIndex.ready(b)) return null;
        int kind = random.nextInt(3);
        List<Change> changes = new ArrayList<>(2);
        if (kind != 1) { // staff one empty seat
            List<CrewSeat> empty = new ArrayList<>();
            for (CrewSeat s : index.seatsOf(b)) if (WorkerRules.isUnassigned(s.employee)) empty.add(s);
            CrewSeat s = pick(empty, random);
            EmployeeFact e = s == null ? null : index.freeWorker(s, b, random);
            if (e != null) changes.add(new Change(s, "employee", e));
        }
        if (kind != 0) { // one to five more working days
            int working = b.coveredWorkingDays.size() + 1 + random.nextInt(5);
            int days = PlanIndex.spanFor(b, b.startDay, working);
            changes.addAll(random.nextBoolean()
                    ? reshape(b, b.startDay, days, b.chosenHours())
                    : reshapeAndPush(b, b.startDay, days, b.chosenHours()));
        }
        return move("staffShort", changes);
    }
}
