package com.yourorg.scheduler;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;

import org.junit.jupiter.api.Test;

import ai.timefold.solver.core.api.score.stream.Constraint;
import ai.timefold.solver.core.api.score.stream.test.ConstraintVerifier;

import com.yourorg.scheduler.calendar.SolveContext;
import com.yourorg.scheduler.constraints.SinglePassConstraints;
import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.SinglePassPlan;
import com.yourorg.scheduler.solver.SolverFactories;

/**
 * Pins the constraint ids and their registration order. The ids come from what
 * {@link SinglePassConstraints#defineConstraints} really registers, called with a real {@code ConstraintFactory}
 * through the public {@link ConstraintVerifier} API (no internal solver classes).
 */
class ConstraintNamesTest {

    static final List<String> EXPECTED_IDS = List.of(
            // block feasibility
            "block-end-within-window",
            "block-hours-in-allowed",
            "phase-order",
            // production & capacity
            "block-no-underfill",
            "block-overfill-at-most-one-day",
            // headcount
            "block-min-workers",
            "block-min-workers-overfill",
            // managers
            "phase-manager-every-day",
            // seat-level hard rules
            "emp-one-task-per-day",
            "seat-daily-cap-12h",
            "emp-region-transit-gap",
            "emp-trip-day-conflict",
            "emp-region-stay-max-on",
            "emp-region-annual-stay-max",
            "emp-annual-overtime-limit",
            "emp-monthly-overtime-limit",
            // softs
            "soft-smaller-hours",
            "soft-earlier-start",
            "soft-affinity-penalty",
            "soft-affinity-reward",
            "soft-encourage-skill-variety",
            "soft-balance-block-avg-skill",
            "soft-balance-total-hours",
            "soft-minimize-region-transitions",
            "soft-fab-preference",
            "prefer-regular-over-spot",
            "block-recommend-headcount-range");

    static final String STAY = "emp-region-stay-max-on";
    static final String ANNUAL = "emp-region-annual-stay-max";

    /** The ids {@link SinglePassConstraints#defineConstraints} registers for the current {@link SolveContext}. */
    static List<String> registeredIds() {
        List<String> actual = new ArrayList<>();
        // verifyThat builds the score director factory at once, so the lambda runs with a real ConstraintFactory
        ConstraintVerifier.build(new SinglePassConstraints(), SinglePassPlan.class, BlockDecision.class, CrewSeat.class)
                .verifyThat((provider, factory) -> {
                    Constraint[] all = provider.defineConstraints(factory);
                    for (Constraint c : all) actual.add(c.getConstraintRef().id());
                    return all[0];
                });
        return actual;
    }

    /** A context in which some region has finite stay limits, so that all 27 rules are registered. */
    static void finiteStayLimits() {
        SolveContext.clear();
        SolveContext.current().calendars.regionStayMaxOn.put("r1", 5);
        SolveContext.current().calendars.regionAnnualMaxStay.put("r1", 6);
    }

    @org.junit.jupiter.api.AfterEach
    void resetContext() {
        SolveContext.clear();
    }

    /**
     * Performance (Task 19): a stay rule that can never fire is not registered (it would still maintain a group of every
     * worked day per employee and region on every move). Everything else keeps its id and its order.
     */
    @Test
    void stay_rules_are_registered_only_with_a_finite_limit() {
        List<String> none = new ArrayList<>(EXPECTED_IDS);
        none.remove(STAY);
        none.remove(ANNUAL);

        SolveContext.clear(); // no region at all
        assertEquals(none, registeredIds());

        SolveContext.clear(); // every limit is the "unlimited" 10000 of the EnvConfig files, or absent
        SolveContext.current().calendars.regionStayMaxOn.put("r1", 10000);
        SolveContext.current().calendars.regionAnnualMaxStay.put("r1", 10000);
        SolveContext.current().calendars.regionStayMaxOn.put("r2", Integer.MAX_VALUE);
        assertEquals(none, registeredIds());

        SolveContext.clear(); // only the maximum stay is finite (in one of two regions)
        SolveContext.current().calendars.regionStayMaxOn.put("r1", 10000);
        SolveContext.current().calendars.regionStayMaxOn.put("r2", 80);
        SolveContext.current().calendars.regionAnnualMaxStay.put("r1", 10000);
        List<String> onlyStay = new ArrayList<>(EXPECTED_IDS);
        onlyStay.remove(ANNUAL);
        assertEquals(onlyStay, registeredIds());

        SolveContext.clear(); // only the annual stay is finite
        SolveContext.current().calendars.regionAnnualMaxStay.put("r1", 240);
        List<String> onlyAnnual = new ArrayList<>(EXPECTED_IDS);
        onlyAnnual.remove(STAY);
        assertEquals(onlyAnnual, registeredIds());

        finiteStayLimits(); // both
        assertEquals(EXPECTED_IDS, registeredIds());
    }

    @Test
    @SuppressWarnings("unchecked")
    void names_and_order_unchanged() throws Exception {
        finiteStayLimits();
        List<String> actual = registeredIds();
        assertEquals(EXPECTED_IDS, actual);
        assertEquals(27, actual.size());
        assertTrue(!actual.contains("seat-worker-available-all-days"), "must stay unregistered");

        // same ids as the characterisation golden (which lists every registered constraint)
        Map<String, Object> golden = Characterization.readGolden(CharacterizationTest.SMALL_GOLDEN);
        Map<String, Object> initial = (Map<String, Object>) golden.get("initial");
        Map<String, Object> goldenConstraints = (Map<String, Object>) initial.get("constraints");
        assertEquals(new TreeSet<>(goldenConstraints.keySet()), new TreeSet<>(actual));

        // the solver itself accepts the ids (2.x validates them when the score director factory is built)
        assertTrue(SolverFactories.forTests(10, 1L).buildSolver() != null);
    }

    @Test
    void provider_has_a_no_arg_constructor() {
        new SinglePassConstraints();
    }
}
