package com.yourorg.scheduler.solver.moves;

import java.util.List;
import java.util.random.RandomGenerator;

import com.yourorg.scheduler.model.BlockDecision;

/**
 * A whole block at once (its crew stays on it): shifted in time, start moved with the end kept, or other hours per day
 * with the length changed so that the total stays about the same.
 */
public class BlockShapeMoves extends AimedMoves {

    @Override
    CompoundMove draw(RandomGenerator random) {
        BlockDecision b = pick(index.blocks, random);
        if (!PlanIndex.ready(b)) return null;
        int start = b.startDay;
        int days = b.days;
        int hours = b.chosenHours();
        switch (random.nextInt(4)) {
            case 0:
                return move("shift", reshape(b, start + step(random), days, hours));
            case 3: // later, or longer, with the later phases of the module pushed along
                return random.nextBoolean()
                        ? move("shiftPush", reshapeAndPush(b, start + step(random), days, hours))
                        : move("growPush", reshapeAndPush(b, start, days + step(random), hours));
            case 1: {
                int maxStart = b.phaseNum == 1 ? b.windowStart : b.windowEnd;
                int to = Math.max(b.windowStart, Math.min(maxStart, start + step(random)));
                return move("shiftKeepEnd", reshape(b, to, days - (to - start), hours));
            }
            default: {
                List<Integer> allowed = b.vrAllowedHours();
                int other = pick(allowed, random);
                if (other == hours) return null;
                int working = (b.coveredWorkingDays.size() * hours + other - 1) / other;
                return move("resizeHours", reshape(b, start, PlanIndex.spanFor(b, start, working), other));
            }
        }
    }
}
