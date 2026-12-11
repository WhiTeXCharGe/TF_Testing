package com.yourorg.scheduler.solver;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

import ai.timefold.solver.core.api.score.HardMediumSoftScore;
import ai.timefold.solver.core.api.solver.Solver;
import ai.timefold.solver.core.api.solver.SolverFactory;

import com.yourorg.scheduler.build.PlanBuilder;
import com.yourorg.scheduler.calendar.SolveContext;
import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.ParsedEnv;
import com.yourorg.scheduler.model.ParsedSchedule;
import com.yourorg.scheduler.model.SinglePassPlan;

import static com.yourorg.scheduler.solver.ScoreLogger.appendScoreProgress;
import static com.yourorg.scheduler.solver.ScoreLogger.appendScoreProgressNote;
import static com.yourorg.scheduler.solver.ScoreLogger.appendSolveLog;
import static com.yourorg.scheduler.solver.ScoreLogger.fmt;
import static com.yourorg.scheduler.solver.ScoreLogger.nowClock;
import static com.yourorg.scheduler.solver.ScoreLogger.writeFinalScoreAnalysis;
import static com.yourorg.scheduler.solver.ScoreLogger.writeInitialScoreAnalysis;

/** The two-stage solve: stage 1 (find a feasible plan), then stage 2 (polish from the stage 1 result). */
public final class TwoStageRunner {
    private TwoStageRunner() {}

    public static RunResult run(PlanBuilder.BuiltProblem problem, TimerConfig timer) {
        ParsedEnv env = problem.env;
        ParsedSchedule sch = problem.sch;
        SinglePassPlan p = problem.plan;
        StatusReporter status = new StatusReporter(timer);

        SolverFactory<SinglePassPlan> factoryForInitial = SolverFactories.build(
            new Class<?>[]{ BlockDecision.class, CrewSeat.class},
            1,
            1,
            "0hard/*medium/*soft",
            timer.seed());
        writeInitialScoreAnalysis(factoryForInitial, p, "initial_score.txt",200);

        // Init score_progress.txt for this run (skipped when write_score_files=false)
        if (ScoreLogger.writeScoreFiles()) {
            try (BufferedWriter _pw = Files.newBufferedWriter(Paths.get("score_progress.txt"),
                    StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING)) {
                _pw.write("Stage   | elapsed | total score                             | per-constraint (hard/medium only)");
                _pw.newLine();
                _pw.write("------- | ------- | --------------------------------------- | --------------------------------------------------");
                _pw.newLine();
            } catch (IOException ignored) {}
        }

        // Ticks every few seconds so STATUS_FILE always has a fresh Running
        // stage/progress, independent of how often a new best score is found
        // (score improvements can plateau for many minutes on a hard instance).
        final java.util.concurrent.atomic.AtomicInteger tickerStage = new java.util.concurrent.atomic.AtomicInteger(1);
        final java.util.concurrent.atomic.AtomicLong tickerStageStartNanos =
                new java.util.concurrent.atomic.AtomicLong(System.nanoTime());
        ScheduledExecutorService progressTicker = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "status-progress-ticker");
            t.setDaemon(true);
            return t;
        });
        progressTicker.scheduleAtFixedRate(() -> {
            int stage = tickerStage.get();
            long msSpent = (System.nanoTime() - tickerStageStartNanos.get()) / 1_000_000L;
            status.writeRunningStatus(stage, status.overallProgressForStage(stage, msSpent));
        }, 5, 10, TimeUnit.SECONDS);

        System.out.println("Start SINGLE PASS (stage1) at " + nowClock());
        long t0 = System.nanoTime();
        // ---- Stage 1: current settings (e.g., 90/90) ----
        SolverFactory<SinglePassPlan> factoryStage1 = SolverFactories.build(
                new Class<?>[]{ BlockDecision.class, CrewSeat.class },
                timer.stage1Minutes(), timer.stage1UnimprovedSeconds(),
                timer.stage1StopWhenFeasible() ? "0hard/*medium/*soft" : null,
                timer.seed());
        SinglePassPlan best1 = solveStage1(p, timer, factoryStage1);

        long t1 = System.nanoTime();
        System.out.printf("Stage1 done %s | duration=%s | score=%s | blocks=%d | seats=%d%n",
                nowClock(), fmt(java.time.Duration.ofNanos(t1 - t0)),
                String.valueOf(best1.getScore()),
                best1.blocks == null ? 0 : best1.blocks.size(),
                best1.seats == null ? 0 : best1.seats.size());

        // ---- Before stage2 ----
        // Warm-start is NOT pinned anymore, so there is nothing to "unpin".
        // Just refresh candidate lists based on the stage1 solution.
        PlanBuilder.fillSeatCandidatesSinglePass(best1.seats, best1.blocks, env.employees);
        // The employee ranges follow the candidates: keep the stage 1 values inside them (Timefold 2.x validates the
        // initial values of stage 2 against the ranges). The candidate gates do not depend on the block span, so
        // this normally changes nothing.
        PlanBuilder.normalizeInitialValues(best1);
        writeFinalScoreAnalysis(factoryStage1, best1, "stage1_score.txt", 100);

        // With stage 2 disabled the stage 1 result is the final result.
        SolverFactory<SinglePassPlan> factoryFinal = factoryStage1;
        SinglePassPlan best2 = best1;
        long t2 = t1;
        if (timer.stage2Enabled()) {
            // ---- Stage 2 (polish): start from stage1 result ----
            tickerStage.set(2);
            tickerStageStartNanos.set(System.nanoTime());
            System.out.println("Start POLISH (stage2, " + timer.stage2Minutes() + "m) at " + nowClock());

            SolverFactory<SinglePassPlan> factoryStage2 = SolverFactories.build(
                    new Class<?>[]{ BlockDecision.class, CrewSeat.class },
                    timer.stage2Minutes()  /* spentMinutes */,
                    timer.stage2UnimprovedSeconds() /* unimprovedSeconds */,
                    null /* bestScoreLimit */,
                    timer.seed());

            Solver<SinglePassPlan> stage2 = factoryStage2.buildSolver();
            {
                ConstraintBreakdown bdS2 = ConstraintBreakdown.of(factoryStage2);
                stage2.addEventListener(event -> {
                    if (event.getNewBestScore() == null) return;
                    appendScoreProgress("Stage2", event.getTimeMillisSpent(),
                            (HardMediumSoftScore) event.getNewBestScore(),
                            bdS2, event.getNewBestSolution());
                });
            }
            best2 = stage2.solve(best1);
            factoryFinal = factoryStage2;
            t2 = System.nanoTime();
        }
        progressTicker.shutdownNow();

        if (timer.stage2Enabled()) {
            System.out.printf("Stage2 done %s | duration=%s | score=%s%n",
                    nowClock(), fmt(java.time.Duration.ofNanos(t2 - t1)),
                    String.valueOf(best2.getScore()));
        }

        java.time.Duration stage1Dur = java.time.Duration.ofNanos(t1 - t0);
        java.time.Duration stage2Dur = java.time.Duration.ofNanos(t2 - t1);


        System.out.printf("Stage1 done %s | duration=%s | score=%s | blocks=%d | seats=%d%n",
                nowClock(), fmt(stage1Dur),
                String.valueOf(best1.getScore()),
                best1.blocks == null ? 0 : best1.blocks.size(),
                best1.seats == null ? 0 : best1.seats.size());

        if (timer.stage2Enabled()) {
            System.out.printf("Stage2 done %s | duration=%s | score=%s%n",
                    nowClock(), fmt(stage2Dur),
                    String.valueOf(best2.getScore()));
        }

        PlanBuilder.validateHorizonOverlaps(best2, SolveContext.current().solveMinDay, SolveContext.current().solveMaxDay);

        // Append log to file (score + durations + per-constraint score)
        writeFinalScoreAnalysis(factoryFinal, best2, "final_score.txt", 100);
        appendSolveLog(factoryFinal, best2, sch, stage1Dur, stage2Dur);

        RunResult rr = new RunResult();
        rr.plan = best2; rr.planStart = sch.planStart;
        return rr;
    }

    // ---------------- Stage 1: parallel searches, each with cold restarts ----------------

    /** Base of the seconds without a new best score, while the hard score is still negative, before a search restarts cold. */
    static final int STUCK_RESTART_SECONDS = 300;
    /** The base grows by one second per two blocks (a plan with 100 new modules needs longer to show progress), up to this. */
    static final int MAX_STUCK_RESTART_SECONDS = 1200;
    /** At most this many cold restarts per search. */
    static final int MAX_STUCK_RESTARTS = 5;
    /** Without TF_PARALLEL_SEARCHES: half of the processors, at most this many searches at once. */
    static final int MAX_AUTO_PARALLEL_SEARCHES = 4;

    private static int intEnv(String name, int fallback) {
        try {
            String v = System.getenv(name);
            return (v == null || v.isBlank()) ? fallback : Integer.parseInt(v.trim());
        } catch (NumberFormatException ex) {
            return fallback;
        }
    }

    /**
     * Number of searches that run at the same time in stage 1. Timefold's own multi-threaded move evaluation
     * ({@code moveThreadCount}) is Enterprise only, so the searches are independent runs of the same problem: the first
     * from the warm start, the others from an empty plan with another seed; the best result wins and the first one that
     * reaches 0 hard stops the others (when stage 1 stops on feasibility). TF_PARALLEL_SEARCHES sets it (1 = one search
     * as before); without it: half of the processors, at most {@link #MAX_AUTO_PARALLEL_SEARCHES}, and 1 when a random
     * seed is set (which is meant to give the same result every time; which search wins first is a race).
     */
    static int parallelSearches(TimerConfig timer) {
        int forced = intEnv("TF_PARALLEL_SEARCHES", 0);
        if (forced >= 1) return Math.min(forced, 16);
        if (timer.seed() != null) return 1;
        return Math.max(1, Math.min(MAX_AUTO_PARALLEL_SEARCHES, Runtime.getRuntime().availableProcessors() / 2));
    }

    /** Milliseconds without a new best score (hard still negative) before a search restarts cold; 0 = never. */
    static long stuckRestartMillis(SinglePassPlan p) {
        int forced = intEnv("TF_STUCK_RESTART_SECONDS", -1);
        if (forced >= 0) return forced * 1000L;
        int blocks = (p == null || p.blocks == null) ? 0 : p.blocks.size();
        return Math.min(MAX_STUCK_RESTART_SECONDS, STUCK_RESTART_SECONDS + blocks / 2) * 1000L;
    }

    private static SolverFactory<SinglePassPlan> stage1Factory(TimerConfig timer, int seedOffset) {
        return SolverFactories.build(
                new Class<?>[]{ BlockDecision.class, CrewSeat.class },
                timer.stage1Minutes(), timer.stage1UnimprovedSeconds(),
                timer.stage1StopWhenFeasible() ? "0hard/*medium/*soft" : null,
                timer.seed() == null ? null : timer.seed() + seedOffset);
    }

    /** Writes to score_progress.txt from several searches one at a time, and only for a score that beats all searches. */
    private static final class ProgressGate {
        private HardMediumSoftScore best;

        synchronized boolean improves(HardMediumSoftScore s) {
            if (best != null && s.compareTo(best) <= 0) return false;
            best = s;
            return true;
        }
    }

    private static final Object PROGRESS_LOCK = new Object();

    /**
     * Stage 1: the normal search. The plan can be a deep local optimum (every single move of a seat or block makes it
     * worse: late acceptance, annealing, tabu and ruin-and-recreate all stayed on it), while an empty start reached 0
     * hard in about two minutes on the same data. So several searches run at once (see {@link #parallelSearches}), and
     * each of them, when it makes no progress for {@link #stuckRestartMillis} while the plan still breaks a hard rule
     * (a worker on two tasks at once, over the daily cap, a block short of hours), is stopped and started again from an
     * empty plan with another seed. The best result of all searches and attempts is returned. Environment:
     * TF_PARALLEL_SEARCHES, TF_STUCK_RESTART_SECONDS (0 turns the restart off) and TF_MAX_STUCK_RESTARTS.
     */
    static SinglePassPlan solveStage1(SinglePassPlan p, TimerConfig timer, SolverFactory<SinglePassPlan> first) {
        final long stuckMs = stuckRestartMillis(p);
        final int maxRestarts = intEnv("TF_MAX_STUCK_RESTARTS", MAX_STUCK_RESTARTS);
        final long t0 = System.currentTimeMillis();
        final int n = parallelSearches(timer);
        final AtomicBoolean stopAll = new AtomicBoolean(false);
        if (n <= 1) {
            return runSearch(0, null, p, timer, first, stuckMs, maxRestarts, t0, stopAll);
        }

        String startNote = n + " searches at once: search 1 from the warm start, the others from an empty plan"
                + " (restart after " + (stuckMs / 1000) + " s without a new best score)";
        System.out.println("Stage1 " + startNote);
        appendScoreProgressNote(startNote);

        // the cold plans are copied before any search starts: search 1 may reset the original later
        List<SinglePassPlan> starts = new ArrayList<>();
        starts.add(p);
        for (int w = 1; w < n; w++) {
            SinglePassPlan copy = PlanBuilder.copyPlan(p);
            PlanBuilder.resetForColdStart(copy);
            starts.add(copy);
        }
        ProgressGate gate = new ProgressGate();
        ExecutorService pool = Executors.newFixedThreadPool(n, r -> {
            Thread t = new Thread(r, "stage1-search");
            t.setDaemon(true);
            return t;
        });
        List<Future<SinglePassPlan>> futures = new ArrayList<>();
        for (int w = 0; w < n; w++) {
            final int worker = w;
            futures.add(pool.submit(() -> {
                SolverFactory<SinglePassPlan> factory = worker == 0 ? first : stage1Factory(timer, worker * 100);
                SinglePassPlan r = runSearch(worker, gate, starts.get(worker), timer, factory, stuckMs, maxRestarts,
                        t0, stopAll);
                if (timer.stage1StopWhenFeasible() && r.getScore() != null && r.getScore().hardScore() == 0) {
                    stopAll.set(true);
                }
                return r;
            }));
        }
        pool.shutdown();

        SinglePassPlan best = null;
        Exception failure = null;
        for (int w = 0; w < n; w++) {
            try {
                SinglePassPlan r = futures.get(w).get();
                if (best == null || r.getScore().compareTo(best.getScore()) > 0) {
                    best = r;
                    System.out.println("Stage1 search " + (w + 1) + " best so far: " + r.getScore());
                }
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
                stopAll.set(true);
                failure = ex;
            } catch (java.util.concurrent.ExecutionException ex) {
                System.err.println("Stage1 search " + (w + 1) + " failed: " + ex.getCause());
                if (failure == null) failure = ex;
            }
        }
        if (best == null) {
            throw new IllegalStateException("every stage 1 search failed", failure);
        }
        return best;
    }

    /** One search of stage 1 with its cold restarts; {@code gate} is null when it is the only search. */
    private static SinglePassPlan runSearch(int worker, ProgressGate gate, SinglePassPlan p, TimerConfig timer,
                                            SolverFactory<SinglePassPlan> first, long stuckMs, int maxRestarts,
                                            long t0, AtomicBoolean stopAll) {
        final long budgetMs = timer.stage1Minutes() * 60_000L;
        final String label = gate == null ? "Stage1" : "Stage1." + (worker + 1);

        SinglePassPlan best = null;
        for (int attempt = 0; ; attempt++) {
            SolverFactory<SinglePassPlan> factory = attempt == 0 ? first : stage1Factory(timer, worker * 100 + attempt);
            Solver<SinglePassPlan> solver = factory.buildSolver();
            ConstraintBreakdown breakdown = ConstraintBreakdown.of(factory);
            final long attemptStart = System.currentTimeMillis();
            final AtomicLong lastImprovement = new AtomicLong(attemptStart);
            final AtomicBoolean hardBroken = new AtomicBoolean(false);
            final AtomicBoolean restart = new AtomicBoolean(false);
            final int attemptNo = attempt;
            final boolean canRestart = stuckMs > 0 && attempt < maxRestarts;
            solver.addEventListener(event -> {
                if (event.getNewBestScore() == null) return;
                HardMediumSoftScore score = (HardMediumSoftScore) event.getNewBestScore();
                lastImprovement.set(System.currentTimeMillis());
                hardBroken.set(score.hardScore() < 0);
                if (gate != null && !gate.improves(score)) return;
                synchronized (PROGRESS_LOCK) {
                    appendScoreProgress(label, System.currentTimeMillis() - t0, score, breakdown,
                            event.getNewBestSolution());
                }
            });
            ScheduledExecutorService watchdog = Executors.newSingleThreadScheduledExecutor(r -> {
                Thread t = new Thread(r, "stage1-watchdog");
                t.setDaemon(true);
                return t;
            });
            watchdog.scheduleAtFixedRate(() -> {
                long now = System.currentTimeMillis();
                boolean stuck = canRestart && hardBroken.get()
                        && now - lastImprovement.get() >= stuckMs
                        && budgetMs - (now - t0) >= stuckMs; // enough time left to make a restart worth it
                if (stopAll.get()) {
                    solver.terminateEarly(); // another search reached 0 hard
                } else if (stuck) {
                    restart.set(true);
                    solver.terminateEarly();
                } else if ((attemptNo > 0 || gate != null) && now - t0 >= budgetMs) {
                    solver.terminateEarly(); // the stage 1 time limit counts for all attempts together
                }
            }, 2, 2, TimeUnit.SECONDS);

            SinglePassPlan result;
            try {
                result = solver.solve(p);
            } finally {
                watchdog.shutdownNow();
            }
            if (best == null || result.getScore().compareTo(best.getScore()) > 0) best = result;
            if (!restart.get() || stopAll.get()) return best;

            String note = label + " restart " + (attempt + 1) + ": no new best score for " + (stuckMs / 1000)
                    + " s with " + result.getScore() + ", starting again from an empty plan (best so far "
                    + best.getScore() + ")";
            System.out.println(note);
            synchronized (PROGRESS_LOCK) {
                appendScoreProgressNote(note);
            }
            PlanBuilder.resetForColdStart(p);
        }
    }
}
