package com.yourorg.scheduler.solver.moves;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.random.RandomGenerator;

import ai.timefold.solver.core.impl.heuristic.selector.move.factory.MoveIteratorFactory;
import ai.timefold.solver.core.impl.score.director.ScoreDirector;
import ai.timefold.solver.core.preview.api.move.Move;

import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.SinglePassPlan;

import com.yourorg.scheduler.solver.moves.CompoundMove.Change;

/** Base of the custom move sources: each draws random moves of one kind from the working plan. */
abstract class AimedMoves implements MoveIteratorFactory<SinglePassPlan, Move<SinglePassPlan>> {

    PlanIndex index;

    @Override
    public void phaseStarted(ScoreDirector<SinglePassPlan> scoreDirector) {
        index = new PlanIndex(scoreDirector.getWorkingSolution());
    }

    @Override
    public void phaseEnded(ScoreDirector<SinglePassPlan> scoreDirector) {
        index = null;
    }

    @Override
    public long getSize(ScoreDirector<SinglePassPlan> scoreDirector) {
        SinglePassPlan plan = scoreDirector.getWorkingSolution();
        return Math.max(1, plan.seats == null ? 1 : plan.seats.size());
    }

    @Override
    public Iterator<Move<SinglePassPlan>> createOriginalMoveIterator(ScoreDirector<SinglePassPlan> scoreDirector) {
        throw new UnsupportedOperationException("these moves are drawn at random only");
    }

    /** One move, or null when this draw found nothing to do. */
    abstract CompoundMove draw(RandomGenerator random);

    @Override
    public Iterator<Move<SinglePassPlan>> createRandomMoveIterator(ScoreDirector<SinglePassPlan> scoreDirector,
                                                                   RandomGenerator random) {
        return new Iterator<>() {
            private CompoundMove next;

            @Override
            public boolean hasNext() {
                for (int i = 0; next == null && i < 16; i++) {
                    index.tick();
                    next = draw(random);
                }
                return next != null;
            }

            @Override
            public Move<SinglePassPlan> next() {
                if (!hasNext()) throw new NoSuchElementException();
                CompoundMove m = next;
                next = null;
                return m;
            }
        };
    }

    static <T> T pick(List<T> list, RandomGenerator random) {
        return list.isEmpty() ? null : list.get(random.nextInt(list.size()));
    }

    /** -10..-1 or 1..10. */
    static int step(RandomGenerator random) {
        int d = 1 + random.nextInt(10);
        return random.nextBoolean() ? d : -d;
    }

    /** The changes that give the block this start, length and hours, kept inside its value ranges. */
    static List<Change> reshape(BlockDecision b, int start, int days, int hours) {
        int maxStart = b.phaseNum == 1 ? b.windowStart : b.windowEnd;
        start = Math.max(b.windowStart, Math.min(maxStart, start));
        days = Math.max(1, Math.min(b.maxDaysValue(), days));
        List<Change> out = new ArrayList<>(3);
        if (start != b.startDay) out.add(new Change(b, "startDay", start));
        if (days != b.days) out.add(new Change(b, "days", days));
        if (hours != b.chosenHours() && b.vrAllowedHours().contains(hours)) out.add(new Change(b, "hours", hours));
        return out;
    }

    /** {@link #reshape} plus the later phases of the module moved out of its way. */
    List<Change> reshapeAndPush(BlockDecision b, int start, int days, int hours) {
        List<Change> out = reshape(b, start, days, hours);
        if (out.isEmpty()) return out;
        int newStart = b.startDay;
        int newDays = b.days;
        for (Change c : out) {
            if ("startDay".equals(c.variable())) newStart = (Integer) c.value();
            if ("days".equals(c.variable())) newDays = (Integer) c.value();
        }
        out.addAll(index.pushLater(b, newStart, newDays));
        return out;
    }

    static CompoundMove move(String kind, List<Change> changes) {
        return changes.isEmpty() ? null : new CompoundMove(kind, changes);
    }
}
