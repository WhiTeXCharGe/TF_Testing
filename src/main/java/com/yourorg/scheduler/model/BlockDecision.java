package com.yourorg.scheduler.model;

import ai.timefold.solver.core.api.domain.common.PlanningId;
import ai.timefold.solver.core.api.domain.entity.PlanningEntity;
import ai.timefold.solver.core.api.domain.entity.PlanningPin;
import ai.timefold.solver.core.api.domain.valuerange.ValueRange;
import ai.timefold.solver.core.api.domain.valuerange.ValueRangeFactory;
import ai.timefold.solver.core.api.domain.valuerange.ValueRangeProvider;
import ai.timefold.solver.core.api.domain.variable.PlanningVariable;
import ai.timefold.solver.core.api.domain.variable.ShadowSources;
import ai.timefold.solver.core.api.domain.variable.ShadowVariable;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Set;

import com.yourorg.scheduler.calendar.WorkingDays;

@PlanningEntity(comparatorClass = BlockDecision.DifficultyComparator.class)
public class BlockDecision {
    @PlanningId public int id;

    // facts...
    public String module;
    public String workflowId;
    public String factory;
    public String phaseId;
    public int phaseNum;
    public String opId;

    public int windowStart;
    public int windowEnd;
    public int requiredHours;
    public List<Integer> allowed;
    public int minHeads;
    public int maxHeads;
    public boolean warmPinned = false;
    public int recommendMinHeads;
    public int recommendMaxHeads;

    /** Longest length {@link #days} may take; 0 = no narrower than the window (see PlanBuilder). */
    public int maxDays = 0;

    public int maxDaysValue() {
        return maxDays > 0 ? maxDays : Math.max(1, windowEnd - windowStart + 1);
    }

    public int fixedAssignedHoursActual = 0;
    /** Fixed workers of this block's task: worker id -> the days they work. They count towards {@link #minHeads}. */
    public Map<String, Set<Integer>> fixedDaysByWorker = Map.of();
    @PlanningVariable(valueRangeProviderRefs = "vrStartWithinWindow",
              comparatorClass = StartDayStrength.class)
    public Integer startDay;

    @PlanningVariable(valueRangeProviderRefs = "vrDaysWithinWindow")
    public Integer days;

    public static final class StartDayStrength implements Comparator<Integer> {
        @Override public int compare(Integer a, Integer b) {
            // earlier dates first; nulls last so solver can set startDay early
            if (a == null) return (b == null) ? 0 : 1;
            if (b == null) return -1;
            return Integer.compare(a, b);
        }
    }

    public static final class DifficultyComparator implements Comparator<BlockDecision> {
        @Override
        public int compare(BlockDecision a, BlockDecision b) {
            if (a == b) return 0;
            if (a == null) return -1;
            if (b == null) return 1;

            int aWindow = Math.max(1, a.windowEnd - a.windowStart + 1);
            int bWindow = Math.max(1, b.windowEnd - b.windowStart + 1);

            // Ascending = easy -> hard.
            if (a.requiredHours != b.requiredHours) {
                return Integer.compare(a.requiredHours, b.requiredHours);
            }
            if (aWindow != bWindow) {
                return Integer.compare(bWindow, aWindow); // larger window easier
            }
            if (a.maxHeads != b.maxHeads) {
                return Integer.compare(a.maxHeads, b.maxHeads);
            }
            return Integer.compare(a.id, b.id);
        }
    }

    public static final class HoursStrength implements Comparator<Integer> {
        @Override public int compare(Integer a, Integer b) {
            // prefer smaller hours (8 < 10 < 12)
            if (a == null) return (b == null) ? 0 : 1;
            if (b == null) return -1;
            return Integer.compare(a, b);
        }
    }

    // --- PATCH: ValueRangeFactory instead of hand-built lists ---
    @PlanningVariable(valueRangeProviderRefs = "vrAllowedHours",
                    comparatorClass = HoursStrength.class)
    public Integer hours; // null at start → falls back to first allowed

    @ValueRangeProvider(id = "vrStartWithinWindow")
    public List<Integer> vrStartWithinWindow() {
        // An IntValueRange cannot be sorted by the variable's comparatorClass (UnsupportedOperationException, still
        // true on 2.7.1), a List can. Same values, same ascending order as the 1.27 IntValueRange.
        // Phase-1 blocks start at windowStart only; applyInitialPlan clamps a warm start to it.
        int to = (phaseNum == 1) ? windowStart + 1 : windowEnd + 1;
        List<Integer> l = new ArrayList<>(Math.max(0, to - windowStart));
        for (int i = windowStart; i < to; i++) l.add(i);
        return l;
    }
    @ValueRangeProvider(id = "vrDaysWithinWindow")
    public ValueRange<Integer> vrDaysWithinWindow() {
        return ValueRangeFactory.createIntValueRange(1, maxDaysValue() + 1);
    }

    //  discrete list value range for hours (8,10,12, …)
    @ValueRangeProvider(id = "vrAllowedHours")
    public List<Integer> vrAllowedHours() {
        return (allowed == null || allowed.isEmpty())
                ? List.of(8)
                : allowed.stream().distinct().sorted().toList();
    }

    // SHADOW VARIABLE.
    // coveredWorkingDays is the list of factory-working dayIds inside this
    // block's [startDay, startDay+days-1] span, clamped to the solver
    // horizon. It is a pure function of the planning variables startDay and
    // days (plus the fixed fact factory and the calendars of the current
    // SolveContext), so Timefold recomputes it through the supplier below
    // whenever either source variable changes. Day-based constraints read
    // this cached list instead of re-deriving the span, which removes the
    // DaySlot-vs-CrewSeat cartesian-product joins that previously dominated
    // incremental score calculation.
    // Timefold 2.x custom shadow variable (replaces the 1.x
    // BlockSpanVariableListener / @ShadowVariable(variableListenerClass)).
    @ShadowVariable(supplierName = "coveredWorkingDaysSupplier")
    public List<Integer> coveredWorkingDays = List.of();

    /**
     * Supplier of {@link #coveredWorkingDays}: pure and deterministic, modifies no field. Reads the static
     * {@code SolveContext.current()} calendars, which are fixed for the duration of a solve or score calculation.
     */
    @ShadowSources({"startDay", "days"})
    public List<Integer> coveredWorkingDaysSupplier() {
        return WorkingDays.computeCoveredWorkingDays(this);
    }

    // helper used in constraints where hours is needed
    public int chosenHours() {
        if (hours != null) return hours;
        // default to smallest allowed to bias toward 8 even before it’s set
        return (allowed == null || allowed.isEmpty()) ? 8
                : allowed.stream().mapToInt(Integer::intValue).min().orElse(8);
    }

    /**
     * The dummy block of the Fixed rows (id 0) never moves. It used to be movable: every change of it made the score
     * re-check every Fixed seat, which are joined to it, for no possible gain.
     */
    @PlanningPin
    public boolean isPinned() {
        return id == 0;
    }
}
