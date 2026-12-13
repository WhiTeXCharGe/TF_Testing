package com.yourorg.scheduler.solver.moves;

import java.util.List;
import java.util.random.RandomGenerator;

import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.EmployeeFact;
import com.yourorg.scheduler.solver.moves.CompoundMove.Change;

/** For a worker with two tasks (or over the daily cap) on a day: hand the seat to a free worker, or move the block. */
public class ClashMoves extends AimedMoves {

    @Override
    CompoundMove draw(RandomGenerator random) {
        CrewSeat s = pick(index.clashSeats(), random);
        if (s == null) return null;
        BlockDecision b = index.blockOf(s);
        if (!PlanIndex.ready(b)) return null;
        switch (random.nextInt(4)) {
            case 0:
            case 1: {
                EmployeeFact e = index.freeWorker(s, b, random);
                return e == null ? null : move("handToFree", List.of(new Change(s, "employee", e)));
            }
            case 2:
                return move("shiftOffClash", reshape(b, b.startDay + step(random), b.days, b.chosenHours()));
            default:
                return move("shortenClash", reshape(b, b.startDay, b.days - 1 - random.nextInt(5), b.chosenHours()));
        }
    }
}
