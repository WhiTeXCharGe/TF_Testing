package com.yourorg.scheduler.solver.moves;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.random.RandomGenerator;

import com.yourorg.scheduler.calendar.SolveContext;
import com.yourorg.scheduler.calendar.WorkerCalendar;
import com.yourorg.scheduler.calendar.WorkingDays;
import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.EmployeeFact;
import com.yourorg.scheduler.model.SinglePassPlan;
import com.yourorg.scheduler.model.WorkerRules;

/**
 * What the custom moves need to know about the working plan. The blocks, seats and value ranges are fixed for a phase;
 * who works when is collected again every few hundred moves. A slightly old picture only makes a move less well aimed:
 * the score decides whether it is taken.
 */
public final class PlanIndex {

    static final int DAILY_CAP = 12;
    private static final int REFRESH_EVERY = 256;

    final List<BlockDecision> blocks = new ArrayList<>();
    final List<CrewSeat> seats = new ArrayList<>();
    private final Map<Integer, List<CrewSeat>> seatsByBlock = new HashMap<>();
    private final Map<Integer, BlockDecision> blockById = new HashMap<>();
    /** Module -> phase number -> its blocks. */
    private final Map<String, TreeMap<Integer, List<BlockDecision>>> phases = new HashMap<>();
    private final Map<CrewSeat, List<EmployeeFact>> ranges = new IdentityHashMap<>();

    /** Worker id, day -> {tasks, hours} of the planned (not Fixed) work. */
    private final Map<Long, int[]> planned = new HashMap<>();
    private List<BlockDecision> shortBlocks = List.of();
    private List<CrewSeat> clashSeats = List.of();
    private int age = REFRESH_EVERY;

    PlanIndex(SinglePassPlan plan) {
        for (BlockDecision b : plan.blocks) {
            if (b == null || b.isPinned()) continue;
            blocks.add(b);
            blockById.put(b.id, b);
            if (b.phaseNum > 0) {
                phases.computeIfAbsent(b.module, k -> new TreeMap<>())
                        .computeIfAbsent(b.phaseNum, k -> new ArrayList<>()).add(b);
            }
        }
        for (CrewSeat s : plan.seats) {
            if (s == null || s.isPinned()) continue;
            seats.add(s);
            seatsByBlock.computeIfAbsent(s.blockId, k -> new ArrayList<>()).add(s);
            ranges.put(s, s.eligibleEmployeesForSeat());
        }
    }

    BlockDecision blockOf(CrewSeat s) { return blockById.get(s.blockId); }

    /**
     * The start changes that keep the later phases of the block's module after it when it gets this start and length:
     * each later block that would then begin on or before the end of the phase before it is moved to the day after.
     * Without this a phase can only grow where the next one leaves room, and growing it breaks phase-order until every
     * later block has moved, one rule-breaking step at a time.
     */
    List<CompoundMove.Change> pushLater(BlockDecision b, int start, int days) {
        TreeMap<Integer, List<BlockDecision>> module = phases.get(b.module);
        if (module == null || b.phaseNum <= 0) return List.of();
        List<CompoundMove.Change> out = new ArrayList<>();
        int end = start + days - 1;
        for (BlockDecision same : module.getOrDefault(b.phaseNum, List.of())) {
            if (same != b && ready(same)) end = Math.max(end, same.startDay + same.days - 1);
        }
        for (int phase = b.phaseNum + 1; module.containsKey(phase); phase++) {
            int nextEnd = Integer.MIN_VALUE;
            for (BlockDecision later : module.get(phase)) {
                if (!ready(later)) continue;
                int to = Math.min(later.windowEnd, Math.max(later.startDay, end + 1));
                if (to != later.startDay) out.add(new CompoundMove.Change(later, "startDay", to));
                nextEnd = Math.max(nextEnd, to + later.days - 1);
            }
            if (nextEnd == Integer.MIN_VALUE) break;
            end = nextEnd;
        }
        return out;
    }

    List<CrewSeat> seatsOf(BlockDecision b) { return seatsByBlock.getOrDefault(b.id, List.of()); }

    List<EmployeeFact> range(CrewSeat s) { return ranges.getOrDefault(s, List.of()); }

    boolean allows(CrewSeat s, EmployeeFact e) {
        for (EmployeeFact x : range(s)) if (x == e) return true;
        return false;
    }

    static boolean ready(BlockDecision b) { return b != null && b.startDay != null && b.days != null; }

    /** The days of the block on which this worker would actually work. */
    public static List<Integer> workDays(EmployeeFact e, CrewSeat s, BlockDecision b) {
        List<Integer> covered = b.coveredWorkingDays;
        if (covered == null || covered.isEmpty()) return List.of();
        Set<Integer> off = SolveContext.current().calendars.workerOffByWid.getOrDefault(e.wid, Set.of());
        boolean marks = WorkerCalendar.hasMarks(e.id);
        if (off.isEmpty() && !marks) return covered;
        List<Integer> out = new ArrayList<>(covered.size());
        for (int d : covered) {
            if (off.contains(d)) continue;
            if (marks && !WorkerCalendar.isOpen(e.id, d, s.regionIdx)) continue;
            out.add(d);
        }
        return out;
    }

    private static long key(int emp, int day) { return (((long) emp) << 32) | (day & 0xffffffffL); }

    private static int fixedTasks(int emp, int day) {
        Map<Integer, Integer> m = SolveContext.current().fixedTaskcountByEmpDay.get(emp);
        return m == null ? 0 : m.getOrDefault(day, 0);
    }

    private static int fixedHours(int emp, int day) {
        Map<Integer, Integer> m = SolveContext.current().fixedHoursByEmpDay.get(emp);
        return m == null ? 0 : m.getOrDefault(day, 0);
    }

    /** No Fixed row, no planned task, no day off and no closed trip day on any of the block's days. */
    boolean free(EmployeeFact e, CrewSeat s, BlockDecision b) {
        List<Integer> days = workDays(e, s, b);
        if (days.isEmpty() || days.size() < b.coveredWorkingDays.size()) return false;
        for (int d : days) {
            if (fixedTasks(e.id, d) > 0 || planned.containsKey(key(e.id, d))) return false;
        }
        return true;
    }

    /** A working day of the block's factory on which this worker would work on the seat. */
    private static boolean worksOn(EmployeeFact e, CrewSeat s, BlockDecision b, int day) {
        return WorkingDays.isWorkingDay(day, b.factory)
                && !SolveContext.current().calendars.workerOffByWid.getOrDefault(e.wid, Set.of()).contains(day)
                && (!WorkerCalendar.hasMarks(e.id) || WorkerCalendar.isOpen(e.id, day, s.regionIdx));
    }

    /**
     * Calendar days from the block's start that reach its hours when {@code to} takes seat {@code s} and the rest of the
     * crew stays; 0 when the window ends first.
     */
    int daysNeeded(BlockDecision b, CrewSeat s, EmployeeFact to) {
        List<EmployeeFact> crew = new ArrayList<>();
        crew.add(to);
        for (CrewSeat other : seatsOf(b)) {
            if (other != s && !WorkerRules.isUnassigned(other.employee)) crew.add(other.employee);
        }
        int hours = b.fixedAssignedHoursActual;
        for (int d = b.startDay; d <= b.windowEnd; d++) {
            for (EmployeeFact e : crew) if (worksOn(e, s, b, d)) hours += b.chosenHours();
            if (hours >= b.requiredHours) return d - b.startDay + 1;
        }
        return 0;
    }

    /** No Fixed row and no planned task on any day this worker would work in the block's first {@code days} days. */
    boolean freeFor(EmployeeFact e, CrewSeat s, BlockDecision b, int days) {
        for (int d = b.startDay; d < b.startDay + days; d++) {
            if (worksOn(e, s, b, d) && (fixedTasks(e.id, d) > 0 || planned.containsKey(key(e.id, d)))) return false;
        }
        return true;
    }

    /** A free worker of the seat's range, found by trying a few at random; null when none of them is free. */
    EmployeeFact freeWorker(CrewSeat s, BlockDecision b, RandomGenerator random) {
        List<EmployeeFact> range = range(s);
        if (range.isEmpty()) return null;
        for (int i = 0; i < 24; i++) {
            EmployeeFact e = range.get(random.nextInt(range.size()));
            if (e != s.employee && !WorkerRules.isUnassigned(e) && free(e, s, b)) return e;
        }
        return null;
    }

    int producedHours(BlockDecision b) {
        int total = b.fixedAssignedHoursActual;
        for (CrewSeat s : seatsOf(b)) {
            if (WorkerRules.isUnassigned(s.employee)) continue;
            total += workDays(s.employee, s, b).size() * b.chosenHours();
        }
        return total;
    }

    /** Calendar days from {@code start} that hold {@code working} working days of the block's factory. */
    static int spanFor(BlockDecision b, int start, int working) {
        int span = 0;
        for (int found = 0, d = start; found < working && d <= b.windowEnd; d++) {
            span++;
            if (WorkingDays.isWorkingDay(d, b.factory)) found++;
        }
        return Math.max(1, span);
    }

    List<BlockDecision> shortBlocks() {
        refreshIfOld();
        return shortBlocks;
    }

    /** Planned seats whose worker has a second task or more than the daily cap on one of its days. */
    List<CrewSeat> clashSeats() {
        refreshIfOld();
        return clashSeats;
    }

    void tick() { age++; }

    void refreshIfOld() {
        if (age < REFRESH_EVERY) return;
        age = 0;
        planned.clear();
        for (CrewSeat s : seats) {
            BlockDecision b = blockOf(s);
            if (WorkerRules.isUnassigned(s.employee) || !ready(b)) continue;
            for (int d : workDays(s.employee, s, b)) {
                int[] v = planned.computeIfAbsent(key(s.employee.id, d), k -> new int[2]);
                v[0]++;
                v[1] += b.chosenHours();
            }
        }
        List<CrewSeat> clashes = new ArrayList<>();
        for (CrewSeat s : seats) {
            BlockDecision b = blockOf(s);
            if (WorkerRules.isUnassigned(s.employee) || !ready(b)) continue;
            for (int d : workDays(s.employee, s, b)) {
                int[] v = planned.get(key(s.employee.id, d));
                if (v != null && (v[0] + fixedTasks(s.employee.id, d) > 1
                        || v[1] + fixedHours(s.employee.id, d) > DAILY_CAP)) {
                    clashes.add(s);
                    break;
                }
            }
        }
        clashSeats = clashes;
        List<BlockDecision> under = new ArrayList<>();
        for (BlockDecision b : blocks) {
            if (ready(b) && producedHours(b) < b.requiredHours) under.add(b);
        }
        shortBlocks = under;
    }
}
