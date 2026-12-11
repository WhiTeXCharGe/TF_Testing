package com.yourorg.scheduler.constraints;

import java.util.*;

import ai.timefold.solver.core.api.score.HardMediumSoftScore;
import ai.timefold.solver.core.api.score.stream.Constraint;
import ai.timefold.solver.core.api.score.stream.ConstraintCollectors;
import ai.timefold.solver.core.api.score.stream.ConstraintFactory;
import ai.timefold.solver.core.api.score.stream.Joiners;

import com.yourorg.scheduler.calendar.SolveContext;
import com.yourorg.scheduler.calendar.WorkerCalendar;
import com.yourorg.scheduler.calendar.WorkingDays;
import com.yourorg.scheduler.model.*;
import static com.yourorg.scheduler.constraints.ConstraintSupport.clampToInt;

/** Block-level feasibility, production, headcount and manager rules (8 constraints). */
final class BlockConstraints {

    // ---------- Block-level guards ----------
    
    Constraint endWithinWindow(ConstraintFactory f) {
        return f.forEach(BlockDecision.class)
            .filter(b -> b.startDay != null && b.days != null
                    && (b.startDay + b.days - 1) > b.windowEnd)
            .penalize(HardMediumSoftScore.ONE_HARD,
                b -> ((b.startDay + b.days - 1) - b.windowEnd) * TIME_VIOLATION_MULT)
            .asConstraint("block-end-within-window");
    }

    Constraint hoursValueAllowed(ConstraintFactory f) {
        return f.forEach(BlockDecision.class)
            .filter(b -> b.allowed == null || b.allowed.isEmpty() || !b.allowed.contains(b.chosenHours()))
            .penalize(HardMediumSoftScore.ONE_HARD)
            .asConstraint("block-hours-in-allowed");
    }

    Constraint phaseOrder(ConstraintFactory f) {
        return f.forEach(BlockDecision.class)
            .filter(a -> a.phaseNum > 0)
            .join(f.forEach(BlockDecision.class).filter(b -> b.phaseNum > 0),
                Joiners.equal((BlockDecision a) -> a.module, (BlockDecision b) -> b.module),
                Joiners.equal((BlockDecision a) -> a.phaseNum + 1, (BlockDecision b) -> b.phaseNum))
            .filter((a,b) -> a.startDay != null && a.days != null && b.startDay != null
                    && (a.startDay + a.days - 1) >= b.startDay)
            .penalize(HardMediumSoftScore.ONE_HARD, (a,b) -> ((a.startDay + a.days - 1) - b.startDay + 1) * TIME_VIOLATION_MULT)
            .asConstraint("phase-order");
    }

    private static boolean isWorkerUnavailable(EmployeeFact e, int dayId) {
        if (e == null || e.wid == null) return false;
        return SolveContext.current().calendars.workerOffByWid.getOrDefault(e.wid, Set.of()).contains(dayId);
    }

    private static int producedHoursForBlock(BlockDecision b, List<CrewSeat> seats) {
        if (b == null || seats == null || seats.isEmpty()) return 0;

        int total = b.fixedAssignedHoursActual;
        int hours = b.chosenHours();
        
        for (CrewSeat s : seats) {
            if (s == null || WorkerRules.isUnassigned(s.employee)) continue;
            if (s.pinnedFixed) continue;

            if (b.startDay == null || b.days == null || b.days <= 0) continue;

            boolean marks = WorkerCalendar.hasMarks(s.employee.id);
            for (int i = 0; i < b.days; i++) {
                int did = b.startDay + i;
                if (!WorkingDays.isWorkingDay(did, s.factory)) continue;
                if (isWorkerUnavailable(s.employee, did)) continue; // zero on personal off-day
                if (marks && !WorkerCalendar.isOpen(s.employee.id, did, s.regionIdx)) continue; // zero on a trip-closed day
                total += hours;
            }
        }
        return total;
    }
    // ---------- Production from staffed seats ----------
    /**
     * Hard penalty per missing hour of production. It was 10 (so that an impossible plan was still staffed rather than
     * left empty); at the user's request (2026-12-11) it is 1 per hour. The other hard rules are not rescaled: a block
     * that is late costs {@link #TIME_VIOLATION_MULT} per day, a worker on two tasks 1 per clash day plus the hours over
     * the daily cap, a day without a manager {@link #NO_MANAGER_W}. With 1 per hour a plan that cannot satisfy every
     * rule may leave a block short of hours instead of breaking one of them, so check the unstaffed blocks of a result.
     */
    static final int UNDERFILL_MULT = 1;
    /**
     * Hard penalty per day of a phase-order or window violation: about one working day of hours (it was 10 times the
     * underfill weight of 10; the underfill weight is 1 now and this stays 100). A late block can only be fixed by
     * shortening it AND adding a worker. Shortening alone leaves hours missing, which costs hours x UNDERFILL_MULT; with
     * a day weighing only 1 the solver never took that step and stayed on the violation for good (5-module sample:
     * stuck at -98 hard, 0 hard in 13 to 30 s with this ratio).
     * See Timefold_WeightFinding5Modules20261023.md.
     */
    static final int TIME_VIOLATION_MULT = 100;
    Constraint noUnderfillByBlock(ConstraintFactory f) {
        var perBlock = f.forEach(BlockDecision.class)
            .join(f.forEachIncludingUnassigned(CrewSeat.class),
                Joiners.equal((BlockDecision b) -> b.id, (CrewSeat s) -> s.blockId))
            .groupBy((b, s) -> b,
                    ConstraintCollectors.toList((b, s) -> s));

        return perBlock
            .filter((b, seats) -> {
                int prod = producedHoursForBlock(b, seats);
                return prod < b.requiredHours;
            })
            .penalize(HardMediumSoftScore.ONE_HARD,
                (b, seats) -> {
                    int prod = producedHoursForBlock(b, seats);
                    int gap = b.requiredHours - prod;
                    return clampToInt((long) gap * (long) UNDERFILL_MULT);
                })
            .asConstraint("block-no-underfill");
    }

    /** Seats of the block with a worker (Fixed rows sit on their own dummy block). */
    private static int staffedSeats(List<CrewSeat> seats) {
        return (int) seats.stream()
                .filter(s -> s != null && !WorkerRules.isUnassigned(s.employee) && !s.pinnedFixed)
                .count();
    }

    /** Hours produced beyond one extra day of the staffed seats; positive = the block is booked longer than needed. */
    private static int excessHours(BlockDecision b, List<CrewSeat> seats) {
        return producedHoursForBlock(b, seats) - b.requiredHours - staffedSeats(seats) * b.chosenHours();
    }

    /**
     * True while the extra workers of the block are the ones its minimum asks for. Its excess hours then count as
     * medium, not hard: adding a worker to a long block must be possible before the block can be shortened, one move at a
     * time. With a hard excess the solver stayed on one worker for good.
     */
    private static boolean staffingUpToMinimum(BlockDecision b, List<CrewSeat> seats) {
        return b.minHeads > 1 && staffedSeats(seats) > 1 && workersOnBlock(b, seats) <= b.minHeads;
    }

    Constraint overfillAtMostOneDayByBlock(ConstraintFactory f) {
        var perBlock = f.forEach(BlockDecision.class)
            .join(f.forEachIncludingUnassigned(CrewSeat.class),
                Joiners.equal((BlockDecision b) -> b.id, (CrewSeat s) -> s.blockId))
            .groupBy((b, s) -> b,
                    ConstraintCollectors.toList((b, s) -> s));

        return perBlock
            .filter((b, seats) -> excessHours(b, seats) > 0 && !staffingUpToMinimum(b, seats))
            .penalize(HardMediumSoftScore.ONE_HARD, (b, seats) -> excessHours(b, seats))
            .asConstraint("block-overfill-at-most-one-day");
    }

    // ---------- Minimum number of workers ----------
    /**
     * Medium penalty per missing worker. Medium ranks below every hard rule, so the minimum never makes the solver
     * double-book someone or take hours from another block. Large enough to outweigh the recommended range
     * (50 x 3^difference) wherever the two disagree by 5 workers or fewer.
     */
    static final int MIN_WORKERS_W = 10_000;

    /** Different workers on the block: its seats with at least one worked day, and Fixed workers of the task in its span. */
    private static int workersOnBlock(BlockDecision b, List<CrewSeat> seats) {
        if (b.startDay == null || b.days == null || b.days <= 0) return 0;
        int end = b.startDay + b.days - 1;
        Set<String> workers = new HashSet<>();
        for (CrewSeat s : seats) {
            if (s == null || WorkerRules.isUnassigned(s.employee) || s.pinnedFixed) continue;
            for (int did = b.startDay; did <= end; did++) {
                if (WorkingDays.isWorkingDay(did, s.factory) && !isWorkerUnavailable(s.employee, did)
                        && WorkerCalendar.isOpen(s.employee.id, did, s.regionIdx)) {
                    workers.add(s.employee.wid);
                    break;
                }
            }
        }
        b.fixedDaysByWorker.forEach((worker, days) -> {
            if (days.stream().anyMatch(d -> d >= b.startDay && d <= end)) workers.add(worker);
        });
        return workers.size();
    }

    Constraint minWorkersByBlock(ConstraintFactory f) {
        return f.forEach(BlockDecision.class)
            .filter(b -> b.minHeads > 1) // one worker is already needed to produce the hours
            .join(f.forEachIncludingUnassigned(CrewSeat.class),
                Joiners.equal((BlockDecision b) -> b.id, (CrewSeat s) -> s.blockId))
            .groupBy((b, s) -> b,
                    ConstraintCollectors.toList((b, s) -> s))
            .filter((b, seats) -> workersOnBlock(b, seats) < b.minHeads)
            .penalize(HardMediumSoftScore.ONE_MEDIUM,
                (b, seats) -> clampToInt((long) (b.minHeads - workersOnBlock(b, seats)) * MIN_WORKERS_W))
            .asConstraint("block-min-workers");
    }

    /** The excess of {@link #overfillAtMostOneDayByBlock} while a block staffs up to its minimum: 1 medium per hour. */
    Constraint minWorkersOverfill(ConstraintFactory f) {
        return f.forEach(BlockDecision.class)
            .filter(b -> b.minHeads > 1)
            .join(f.forEachIncludingUnassigned(CrewSeat.class),
                Joiners.equal((BlockDecision b) -> b.id, (CrewSeat s) -> s.blockId))
            .groupBy((b, s) -> b,
                    ConstraintCollectors.toList((b, s) -> s))
            .filter((b, seats) -> excessHours(b, seats) > 0 && staffingUpToMinimum(b, seats))
            .penalize(HardMediumSoftScore.ONE_MEDIUM, (b, seats) -> excessHours(b, seats))
            .asConstraint("block-min-workers-overfill");
    }

    // ---------- A manager per phase and day ----------
    /**
     * Hard penalty per day of a phase without a manager. As a medium rule the manager was given up whenever it was in
     * the way and plans came out without one; as a hard rule a plan without one is not feasible. The weight is low on
     * purpose: a day of two tasks for one worker costs 5 to 9 (1 for the clash plus the hours over the daily cap) and an
     * hour of an unfilled block {@link #UNDERFILL_MULT}, so when there are too few managers the solver double-books a
     * worker to cover days only when that covers more phase days than the clash costs.
     * Measured on a real sample (6 months, 5 modules): 3 reaches hard 0 in under two minutes, 1 and 2 stayed at
     * -2 to -4 hard after six minutes, 5 took about the same time as 3.
     */
    static final int NO_MANAGER_W = 3;

    private record PhaseDay(String module, String phaseId, int day) {}

    /** One worker of a phase on one day; {@code planned} = by the solver, false for a Fixed row. */
    private record PhaseWork(PhaseDay at, boolean manager, boolean planned) {}

    private static List<PhaseWork> plannedPhaseWork(CrewSeat s, BlockDecision b) {
        List<PhaseWork> out = new ArrayList<>();
        for (int did = b.startDay, end = b.startDay + b.days - 1; did <= end; did++) {
            if (!WorkingDays.isWorkingDay(did, s.factory) || isWorkerUnavailable(s.employee, did)
                    || !WorkerCalendar.isOpen(s.employee.id, did, s.regionIdx)) continue;
            out.add(new PhaseWork(new PhaseDay(s.module, s.phaseId, did), s.employee.isManager, true));
        }
        return out;
    }

    private static List<PhaseWork> fixedPhaseWork(CrewSeat s) {
        List<PhaseWork> out = new ArrayList<>();
        if (s.pinnedWorkDays == null) return out;
        for (int did : s.pinnedWorkDays) {
            out.add(new PhaseWork(new PhaseDay(s.module, s.phaseId, did), s.employee.isManager, false));
        }
        return out;
    }

    /**
     * Every day on which the solver plans work for a phase of a module needs a manager among the workers of that phase
     * that day (Fixed rows included). Days with Fixed work only are the planner's own and are not checked.
     */
    Constraint managerPerPhaseDay(ConstraintFactory f) {
        var planned = f.forEachIncludingUnassigned(CrewSeat.class)
            .filter(s -> !WorkerRules.isUnassigned(s.employee) && !s.pinnedFixed)
            .join(f.forEach(BlockDecision.class),
                Joiners.equal((CrewSeat s) -> s.blockId, (BlockDecision b) -> b.id))
            .filter((s, b) -> b.startDay != null && b.days != null)
            .map((s, b) -> plannedPhaseWork(s, b))
            .flattenLast(list -> list);
        // Fixed seats carry their own days: they are not joined to their dummy block
        var fixed = f.forEachIncludingUnassigned(CrewSeat.class)
            .filter(s -> !WorkerRules.isUnassigned(s.employee) && s.pinnedFixed)
            .map(s -> fixedPhaseWork(s))
            .flattenLast(list -> list);

        return planned.concat(fixed)
            .groupBy(PhaseWork::at,
                    ConstraintCollectors.sum((PhaseWork w) -> w.manager() ? 1 : 0),
                    ConstraintCollectors.sum((PhaseWork w) -> w.planned() ? 1 : 0))
            .filter((at, managers, plannedWorkers) -> managers == 0 && plannedWorkers > 0)
            .penalize(HardMediumSoftScore.ONE_HARD, (at, managers, plannedWorkers) -> NO_MANAGER_W)
            .asConstraint("phase-manager-every-day");
    }

    Constraint[] all(ConstraintFactory f) {
        return new Constraint[] {
            // block feasibility
            endWithinWindow(f),
            hoursValueAllowed(f),
            phaseOrder(f),

            // production & capacity (count only staffed seats)
            noUnderfillByBlock(f),
            overfillAtMostOneDayByBlock(f),

            // headcount
            minWorkersByBlock(f),
            minWorkersOverfill(f),

            // managers
            managerPerPhaseDay(f),
        };
    }
}
