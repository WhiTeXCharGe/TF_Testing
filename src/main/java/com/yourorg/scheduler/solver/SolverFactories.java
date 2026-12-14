package com.yourorg.scheduler.solver;

import ai.timefold.solver.core.api.solver.SolverFactory;
import ai.timefold.solver.core.config.constructionheuristic.ConstructionHeuristicPhaseConfig;
import ai.timefold.solver.core.config.constructionheuristic.placer.QueuedEntityPlacerConfig;
import ai.timefold.solver.core.config.heuristic.selector.entity.EntitySelectorConfig;
import ai.timefold.solver.core.config.phase.PhaseConfig;
import ai.timefold.solver.core.config.heuristic.selector.move.composite.UnionMoveSelectorConfig;
import ai.timefold.solver.core.config.heuristic.selector.move.factory.MoveIteratorFactoryConfig;
import ai.timefold.solver.core.config.heuristic.selector.move.generic.ChangeMoveSelectorConfig;
import ai.timefold.solver.core.config.heuristic.selector.move.generic.SwapMoveSelectorConfig;
import ai.timefold.solver.core.config.localsearch.LocalSearchPhaseConfig;
import ai.timefold.solver.core.config.localsearch.decider.acceptor.LocalSearchAcceptorConfig;
import ai.timefold.solver.core.config.localsearch.decider.forager.LocalSearchForagerConfig;
import ai.timefold.solver.core.config.score.director.ScoreDirectorFactoryConfig;
import ai.timefold.solver.core.impl.heuristic.selector.move.factory.MoveIteratorFactory;
import ai.timefold.solver.core.config.solver.SolverConfig;
import ai.timefold.solver.core.config.solver.termination.TerminationConfig;

import com.yourorg.scheduler.constraints.SinglePassConstraints;
import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.SinglePassPlan;
import com.yourorg.scheduler.solver.moves.BlockShapeMoves;
import com.yourorg.scheduler.solver.moves.ClashMoves;
import com.yourorg.scheduler.solver.moves.HandOverMoves;
import com.yourorg.scheduler.solver.moves.ShortBlockMoves;
import com.yourorg.scheduler.solver.moves.WorkerSwapMoves;

/**
 * Builds the Timefold solver factories for the production model.
 *
 * <p>Build a factory only AFTER {@code PlanBuilder.buildProblem} of the problem it will solve, and never reuse it for
 * another problem: {@link SinglePassConstraints} decides at factory creation which constraints it registers (the two stay
 * rules only when a loaded region has a finite {@code max_stay_on} / {@code max_annual_stay}, see
 * {@code Calendars.UNLIMITED_STAY_DAYS}), and that depends on the calendars of the current {@code SolveContext}. A factory
 * cached across problems would keep the constraint set of the first one.
 */
public final class SolverFactories {
    private SolverFactories() {}

    /**
     * Timefold's default phases with our local search: one construction phase per entity class, in this order (the
     * same result as with no phases configured), then local search. Without phases the local search cannot be set.
     */
    private static PhaseConfig[] phases(Class<?>... entities) {
        PhaseConfig[] out = new PhaseConfig[entities.length + 1];
        for (int i = 0; i < entities.length; i++) {
            out[i] = new ConstructionHeuristicPhaseConfig().withEntityPlacerConfig(new QueuedEntityPlacerConfig()
                    .withEntitySelectorConfig(new EntitySelectorConfig()
                            .withId(entities[i].getName()).withEntityClass(entities[i])));
        }
        out[entities.length] = localSearch();
        return out;
    }

    /** Late Acceptance history length (TF_LATE_ACCEPTANCE_SIZE overrides it). */
    static final int LATE_ACCEPTANCE_SIZE = 400;

    /**
     * Local search: Late Acceptance, one accepted move per step. The moves are Timefold's change and swap moves and,
     * next to them, the custom ones of {@code solver.moves}, which change a whole block or several seats in one step and
     * aim at blocks short of hours and double-booked workers. TF_CUSTOM_MOVES=off leaves only change and swap.
     */
    static LocalSearchPhaseConfig localSearch() {
        String size = System.getenv("TF_LATE_ACCEPTANCE_SIZE");
        LocalSearchPhaseConfig ls = new LocalSearchPhaseConfig()
                .withAcceptorConfig(new LocalSearchAcceptorConfig().withLateAcceptanceSize(
                        size == null || size.isBlank() ? LATE_ACCEPTANCE_SIZE : Integer.parseInt(size.trim())))
                .withForagerConfig(new LocalSearchForagerConfig().withAcceptedCountLimit(1));
        if ("off".equalsIgnoreCase(System.getenv("TF_CUSTOM_MOVES"))) return ls;
        return ls.withMoveSelectorConfig(new UnionMoveSelectorConfig().withMoveSelectors(
                new ChangeMoveSelectorConfig().withFixedProbabilityWeight(4.0),
                new SwapMoveSelectorConfig().withFixedProbabilityWeight(3.0),
                custom(BlockShapeMoves.class, 1.0),
                custom(ShortBlockMoves.class, 1.0),
                custom(ClashMoves.class, 1.0),
                custom(WorkerSwapMoves.class, 1.0),
                custom(HandOverMoves.class, 1.0)));
    }

    private static MoveIteratorFactoryConfig custom(Class<? extends MoveIteratorFactory> moves, double weight) {
        return new MoveIteratorFactoryConfig().withMoveIteratorFactoryClass(moves).withFixedProbabilityWeight(weight);
    }

    /**
     * Production solver factory: time/unimproved/best-score termination; {@code seed} (when non-null) fixes the
     * random seed, otherwise no seed is set.
     */
    public static SolverFactory<SinglePassPlan> build(Class<?>[] entities,
                                                      Integer spentMinutes,
                                                      Integer unimprovedSeconds,
                                                      String bestScoreLimit,
                                                      Long seed) {
        SolverConfig cfg = new SolverConfig();
        cfg.withSolutionClass(SinglePassPlan.class);
        cfg.withEntityClasses(entities);
        cfg.withScoreDirectorFactory(
                new ScoreDirectorFactoryConfig().withConstraintProviderClass(SinglePassConstraints.class)
        );

        TerminationConfig term = new TerminationConfig();
        if (bestScoreLimit != null) term.setBestScoreLimit(bestScoreLimit);
        if (spentMinutes != null && spentMinutes > 0) {
            term.setSpentLimit(java.time.Duration.ofMinutes(spentMinutes));
        }
        if (unimprovedSeconds != null && unimprovedSeconds > 0) {
            term.setUnimprovedSpentLimit(java.time.Duration.ofSeconds(unimprovedSeconds));
        }
        cfg.withTerminationConfig(term);
        if (seed != null) cfg.withRandomSeed(seed);
        cfg.withPhases(phases(cfg.getEntityClassList().toArray(new Class<?>[0])));

        // NOTE: multi-threaded solving (moveThreadCount) is intentionally NOT
        // set here. It requires Timefold Solver Enterprise Edition; on the
        // Community Edition it throws at solve time. The speed-up in this
        // redesign comes purely from the shadow variable and the removal of
        // the DaySlot cartesian-product joins, which need no Enterprise build.

        // NOTE:
        // Do NOT force a single WEAKEST_FIT_DECREASING construction heuristic here,
        // because this solver has multiple planning entity classes (BlockDecision and CrewSeat).
        // With an explicit CH phase and no entityClass on the placer, Timefold throws:
        // "QueuedEntityPlacerConfig ... has no entityClass configured ..."
        //
        // We still keep weakest-fit style through entity/value sorting support on the model:
        // - @PlanningEntity(comparatorClass=...) on BlockDecision and CrewSeat
        // - comparatorClass on planning variables (2.x name of the 1.x strengthComparatorClass)
        //
        // If later want explicit per-entity-class CH phases, define one CH phase for
        // BlockDecision and another CH phase for CrewSeat, each with its own entity selector.

        return SolverFactory.create(cfg);
    }

    /**
     * Solver factory with the production model (solution, entities, constraints, default phases) for tests:
     * optional step-count limit and random seed; no time-based termination.
     */
    public static SolverFactory<SinglePassPlan> forTests(Integer stepLimit, Long seed) {
        SolverConfig cfg = new SolverConfig();
        cfg.withSolutionClass(SinglePassPlan.class);
        cfg.withEntityClasses(BlockDecision.class, CrewSeat.class);
        cfg.withScoreDirectorFactory(
                new ScoreDirectorFactoryConfig().withConstraintProviderClass(SinglePassConstraints.class)
        );
        TerminationConfig term = new TerminationConfig();
        if (stepLimit != null) term.setStepCountLimit(stepLimit);
        cfg.withTerminationConfig(term);
        if (seed != null) cfg.withRandomSeed(seed);
        cfg.withPhases(phases(cfg.getEntityClassList().toArray(new Class<?>[0])));
        return SolverFactory.create(cfg);
    }
}
