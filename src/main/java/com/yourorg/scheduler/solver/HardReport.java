package com.yourorg.scheduler.solver;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

import ai.timefold.solver.core.api.score.HardMediumSoftScore;
import ai.timefold.solver.core.api.solver.SolverFactory;

import com.yourorg.scheduler.build.PlanBuilder;
import com.yourorg.scheduler.calendar.SolveContext;
import com.yourorg.scheduler.calendar.WorkerCalendar;
import com.yourorg.scheduler.model.BlockDecision;
import com.yourorg.scheduler.model.CrewSeat;
import com.yourorg.scheduler.model.DaySlot;
import com.yourorg.scheduler.model.EmployeeFact;
import com.yourorg.scheduler.model.ParsedSchedule;
import com.yourorg.scheduler.model.SinglePassPlan;
import com.yourorg.scheduler.model.TaskWindow;
import com.yourorg.scheduler.model.WorkerRules;
import com.yourorg.scheduler.solver.moves.PlanIndex;

/**
 * {@code hard_report.txt}: why a result still breaks rules, in workers, dates and tasks, so that a run on a server can
 * be understood from its output folder alone. Written next to score_progress.txt after stage 1 and again at the end.
 */
public final class HardReport {

    public static final String FILE = "hard_report.txt";

    private static final int MAX_LINES_PER_RULE = 60;
    private static final int MAX_NAMES = 20;
    private static final int DAILY_CAP = 12;

    /** Rules whose matches say nothing about the data when no one is planned. */
    private static final Set<String> FROM_EMPTINESS = Set.of("block-no-underfill", "phase-order",
            "block-end-within-window", "block-hours-in-allowed", "phase-manager-every-day");

    private record Work(String task, int hours, boolean fixed, String region) {}

    private final SinglePassPlan plan;
    private final Map<Integer, LocalDate> dates = new HashMap<>();
    private final Map<Integer, EmployeeFact> workers = new HashMap<>();
    private final Map<String, String> moduleNames = new HashMap<>();
    private final Map<Integer, BlockDecision> blocks = new HashMap<>();
    private final Map<Integer, List<CrewSeat>> seatsByBlock = new HashMap<>();
    /** worker -> day -> what they do that day (planned and Fixed). */
    private final Map<Integer, TreeMap<Integer, List<Work>>> timeline = new TreeMap<>();

    private HardReport(SinglePassPlan plan, ParsedSchedule sch) {
        this.plan = plan;
        for (DaySlot d : plan.days) dates.put(d.id, d.date);
        for (EmployeeFact e : plan.employees) workers.put(e.id, e);
        if (sch != null && sch.windows != null) {
            for (TaskWindow w : sch.windows) {
                if (w.moduleName != null && !w.moduleName.isBlank()) moduleNames.put(w.module, w.moduleName);
            }
        }
        for (BlockDecision b : plan.blocks) blocks.put(b.id, b);
        for (CrewSeat s : plan.seats) {
            seatsByBlock.computeIfAbsent(s.blockId, k -> new ArrayList<>()).add(s);
            if (WorkerRules.isUnassigned(s.employee)) continue;
            BlockDecision b = blocks.get(s.blockId);
            if (s.pinnedFixed) {
                if (s.pinnedWorkDays == null) continue;
                for (int d : s.pinnedWorkDays) {
                    add(s.employee, d, new Work(task(s.module, s.opId), s.pinnedHours == null ? 8 : s.pinnedHours,
                            true, s.regionId()));
                }
            } else if (b != null && b.startDay != null && b.days != null) {
                for (int d : PlanIndex.workDays(s.employee, s, b)) {
                    add(s.employee, d, new Work(task(s.module, s.opId), b.chosenHours(), false, s.regionId()));
                }
            }
        }
    }

    private void add(EmployeeFact e, int day, Work w) {
        timeline.computeIfAbsent(e.id, k -> new TreeMap<>()).computeIfAbsent(day, k -> new ArrayList<>(2)).add(w);
    }

    /** Writes the report into the working directory; never fails the run. */
    static void write(SolverFactory<SinglePassPlan> factory, SinglePassPlan plan, ParsedSchedule sch, String runInfo) {
        if (!ScoreLogger.writeScoreFiles()) return;
        try {
            Path out = Paths.get(FILE);
            Files.writeString(out, render(factory, plan, sch, runInfo), StandardCharsets.UTF_8);
        } catch (IOException | RuntimeException ex) {
            ScoreLogger.reportFailure(FILE, ex);
        }
    }

    static String render(SolverFactory<SinglePassPlan> factory, SinglePassPlan plan, ParsedSchedule sch,
                         String runInfo) {
        ConstraintBreakdown breakdown = ConstraintBreakdown.of(factory);
        ConstraintBreakdown.Result result = breakdown.analyzeWithMatches(plan, 100_000);
        // the same plan with nobody planned: what still breaks a rule comes from the Fixed rows alone
        SinglePassPlan empty = PlanBuilder.copyPlan(plan);
        for (CrewSeat s : empty.seats) if (!s.isPinned()) s.employee = CrewSeat.UNASSIGNED;
        ConstraintBreakdown.Result floor = breakdown.analyzeWithMatches(empty, 100_000);
        return new HardReport(plan, sch).text(result, floor, runInfo);
    }

    private String text(ConstraintBreakdown.Result result, ConstraintBreakdown.Result floor, String runInfo) {
        StringBuilder sb = new StringBuilder();
        HardMediumSoftScore score = result.score();
        sb.append("HARD RULE REPORT   written ").append(LocalDateTime.now().withNano(0)).append('\n');
        sb.append("final score: ").append(score).append('\n');
        if (runInfo != null) sb.append(runInfo).append('\n');
        sb.append(score.hardScore() == 0 ? "\nNo hard rule is broken.\n" : "\nHard rules are broken: see below.\n");

        sb.append("\n== 1. Broken rules (hard and medium) ==\n");
        sb.append(String.format("%-32s %10s %8s  %s%n", "rule", "penalty", "matches", "from Fixed rows alone"));
        result.totals().forEach((id, t) -> {
            if (t.score().hardScore() == 0 && t.score().mediumScore() == 0) return;
            ConstraintBreakdown.Total f = floor.totals().get(id);
            long fixed = f == null || FROM_EMPTINESS.contains(id) ? 0 : -f.score().hardScore();
            sb.append(String.format("%-32s %10d %8d  %s%n", id,
                    t.score().hardScore() != 0 ? t.score().hardScore() : t.score().mediumScore(), t.matches(),
                    fixed > 0 ? "-" + fixed + " (the solver cannot remove this)" : ""));
        });

        sb.append("\n== 2. Caused by the Fixed data alone (change the data or the limit, solving longer will not help) ==\n");
        int fixedLines = 0;
        for (var e : floor.matches().entrySet()) {
            String id = e.getKey();
            if (FROM_EMPTINESS.contains(id) || id.startsWith("block-") || id.startsWith("soft")
                    || id.startsWith("prefer")) continue;
            int n = 0;
            for (ConstraintBreakdown.Match m : e.getValue()) {
                if (m.score().hardScore() >= 0) continue;
                if (n++ >= MAX_LINES_PER_RULE) {
                    sb.append("  ... more ").append(id).append('\n');
                    break;
                }
                sb.append("  ").append(id).append(": ").append(describe(id, m)).append('\n');
                fixedLines++;
            }
        }
        if (fixedLines == 0) sb.append("  none\n");

        sb.append("\n== 3. Workers in the plan ==\n");
        workerClashes(sb);
        regionChanges(sb);
        for (String id : List.of("emp-monthly-overtime-limit", "emp-annual-overtime-limit",
                "emp-region-stay-max-on", "emp-region-annual-stay-max")) {
            List<ConstraintBreakdown.Match> ms = result.matches().getOrDefault(id, List.of());
            int n = 0;
            for (ConstraintBreakdown.Match m : ms) {
                if (m.score().hardScore() >= 0) continue;
                if (n++ >= MAX_LINES_PER_RULE) {
                    sb.append("  ... more ").append(id).append('\n');
                    break;
                }
                sb.append("  ").append(id).append(": ").append(describe(id, m)).append('\n');
            }
        }

        sb.append("\n== 4. Blocks (tasks) with a problem ==\n");
        blockProblems(sb);

        sb.append("\n== 5. What to try ==\n");
        sb.append("""
                  - Section 2 has lines: fix that data (or the limit in EnvConfig); no search can.
                  - A block says "cannot fit": widen its dates, raise its max workers or lower its hours.
                  - A block says "no worker has the skill" or lists candidates who are all busy: add skills or workers.
                  - None of the above and the score still improved near the end of score_progress.txt: run longer.
                """);
        return sb.toString();
    }

    private void workerClashes(StringBuilder sb) {
        int lines = 0;
        for (var w : timeline.entrySet()) {
            Map<String, List<Integer>> byProblem = new LinkedHashMap<>();
            for (var d : w.getValue().entrySet()) {
                List<Work> items = d.getValue();
                if (items.stream().allMatch(Work::fixed)) continue; // Fixed rows only: the planner's own
                int hours = items.stream().mapToInt(Work::hours).sum();
                if (items.size() < 2 && hours <= DAILY_CAP) continue;
                StringBuilder what = new StringBuilder();
                for (Work it : items) {
                    what.append(what.length() == 0 ? "" : " + ").append(it.task())
                            .append(it.fixed() ? " [Fixed " : " [planned ").append(it.hours()).append("h]");
                }
                byProblem.computeIfAbsent(what + " = " + hours + "h", k -> new ArrayList<>()).add(d.getKey());
            }
            for (var p : byProblem.entrySet()) {
                if (lines++ >= MAX_LINES_PER_RULE) {
                    sb.append("  ... more double bookings\n");
                    return;
                }
                sb.append("  double booking: ").append(wid(w.getKey())).append(' ').append(range(p.getValue()))
                        .append(": ").append(p.getKey()).append('\n');
            }
        }
    }

    /** Region changes with too few free days for the travel (and planned work next to other work elsewhere). */
    private void regionChanges(StringBuilder sb) {
        int lines = 0;
        for (var w : timeline.entrySet()) {
            Integer prevDay = null;
            List<Work> prev = null;
            for (var d : w.getValue().entrySet()) {
                List<Work> items = d.getValue();
                if (prev != null) {
                    for (Work a : prev) {
                        for (Work b : items) {
                            if (a.fixed() && b.fixed()) continue;
                            if (a.region() != null && a.region().equals(b.region())) continue;
                            int need = a.region() == null || b.region() == null
                                    ? 0 : SolveContext.current().calendars.transitDays(a.region(), b.region());
                            int gap = d.getKey() - prevDay - 1;
                            boolean tooClose = gap < need || (gap == 0 && (a.region() != null || b.region() != null));
                            if (!tooClose || lines++ >= MAX_LINES_PER_RULE) continue;
                            sb.append("  no travel time: ").append(wid(w.getKey())).append(' ')
                                    .append(date(prevDay)).append(' ').append(a.task()).append(" (")
                                    .append(a.region() == null ? "no region" : a.region()).append(") -> ")
                                    .append(date(d.getKey())).append(' ').append(b.task()).append(" (")
                                    .append(b.region() == null ? "no region" : b.region()).append("), ")
                                    .append(gap).append(" free day(s), needs ").append(Math.max(1, need)).append('\n');
                        }
                    }
                }
                prevDay = d.getKey();
                prev = items;
            }
        }
    }

    private void blockProblems(StringBuilder sb) {
        int shown = 0;
        for (BlockDecision b : plan.blocks) {
            if (b.id == 0) continue;
            List<CrewSeat> seats = seatsByBlock.getOrDefault(b.id, List.of());
            Set<EmployeeFact> candidates = new LinkedHashSet<>();
            for (CrewSeat s : seats) candidates.addAll(s.getCandidateEmployees());
            int produced = b.fixedAssignedHoursActual;
            int staffed = 0;
            if (b.startDay != null && b.days != null) {
                for (CrewSeat s : seats) {
                    if (WorkerRules.isUnassigned(s.employee)) continue;
                    staffed++;
                    produced += PlanIndex.workDays(s.employee, s, b).size() * b.chosenHours();
                }
            }
            int total = b.requiredHours + b.fixedAssignedHoursActual;
            int windowDays = 0;
            for (int d = b.windowStart; d <= b.windowEnd; d++) {
                if (SolveContext.current().calendars.isWorkingDay(d, b.factory)) windowDays++;
            }
            int most = b.vrAllowedHours().get(b.vrAllowedHours().size() - 1);
            long capacity = (long) windowDays * most * Math.max(1, Math.min(b.maxHeads, candidates.size()));
            boolean noCandidate = candidates.isEmpty();
            boolean cannotFit = !noCandidate && capacity < b.requiredHours;
            boolean shortOfHours = produced < b.requiredHours;
            if (!noCandidate && !cannotFit && !shortOfHours) continue;
            if (shown++ >= MAX_LINES_PER_RULE) {
                sb.append("  ... more blocks\n");
                return;
            }
            sb.append("\n  ").append(task(b.module, b.opId)).append("  phase ").append(b.phaseId)
                    .append(", factory ").append(b.factory)
                    .append(", window ").append(date(b.windowStart)).append(" .. ").append(date(b.windowEnd))
                    .append(" (").append(windowDays).append(" working days)\n");
            sb.append("    hours: needed ").append(b.requiredHours).append(", planned ")
                    .append(produced - b.fixedAssignedHoursActual).append(" (plus ")
                    .append(b.fixedAssignedHoursActual).append(" Fixed of ").append(total).append(")");
            if (b.startDay != null && b.days != null) {
                sb.append("; placed ").append(date(b.startDay)).append(" for ").append(b.days).append(" days, ")
                        .append(b.chosenHours()).append(" h/day");
            }
            sb.append("; workers ").append(staffed).append(" of max ").append(b.maxHeads).append('\n');
            if (noCandidate) {
                sb.append("    no worker has the skill for ").append(b.opId)
                        .append(" (or all have preference 0 for its region/customer)\n");
                continue;
            }
            if (cannotFit) {
                sb.append("    cannot fit: even ").append(Math.min(b.maxHeads, candidates.size()))
                        .append(" worker(s) on every working day at ").append(most).append(" h give ")
                        .append(capacity).append(" h\n");
            }
            candidateLines(sb, b, seats.get(0), candidates);
        }
        if (shown == 0) sb.append("  none\n");
    }

    /** Who could work on the block, and how many of its days each of them is not available. */
    private void candidateLines(StringBuilder sb, BlockDecision b, CrewSeat seat, Set<EmployeeFact> candidates) {
        List<Integer> days = b.coveredWorkingDays == null ? List.of() : b.coveredWorkingDays;
        if (days.isEmpty()) {
            days = new ArrayList<>();
            for (int d = b.windowStart; d <= b.windowEnd; d++) {
                if (SolveContext.current().calendars.isWorkingDay(d, b.factory)) days.add(d);
            }
        }
        List<String> rows = new ArrayList<>();
        int free = 0;
        for (EmployeeFact e : candidates) {
            int fixed = 0;
            int planned = 0;
            int off = 0;
            int closed = 0;
            TreeMap<Integer, List<Work>> mine = timeline.getOrDefault(e.id, new TreeMap<>());
            Set<Integer> personal = SolveContext.current().calendars.workerOffByWid.getOrDefault(e.wid, Set.of());
            String own = task(b.module, b.opId);
            for (int d : days) {
                if (personal.contains(d)) off++;
                else if (WorkerCalendar.hasMarks(e.id) && !WorkerCalendar.isOpen(e.id, d, seat.regionIdx)) closed++;
                for (Work w : mine.getOrDefault(d, List.of())) {
                    if (w.fixed()) fixed++;
                    else if (!w.task().equals(own)) planned++;
                }
            }
            if (fixed + planned + off + closed == 0) {
                free++;
                rows.add(e.wid + " free");
            } else {
                rows.add(e.wid + " (Fixed " + fixed + ", other plan " + planned + ", off " + off
                        + ", on a trip elsewhere " + closed + ")");
            }
        }
        sb.append("    candidates ").append(candidates.size()).append(", free on all ").append(days.size())
                .append(" days: ").append(free).append('\n');
        for (int i = 0; i < Math.min(MAX_NAMES, rows.size()); i++) sb.append("      ").append(rows.get(i)).append('\n');
        if (rows.size() > MAX_NAMES) sb.append("      ... ").append(rows.size() - MAX_NAMES).append(" more\n");
    }

    private String describe(String id, ConstraintBreakdown.Match m) {
        List<Object> f = m.facts();
        long amount = -m.score().hardScore();
        if (!f.isEmpty() && f.get(0) instanceof List<?> key && !key.isEmpty() && key.get(0) instanceof Integer emp) {
            if (id.equals("emp-monthly-overtime-limit") && key.size() == 3) {
                int ym = (Integer) key.get(2);
                int limit = SolveContext.current().calendars.monthlyOtLimit((String) key.get(1));
                int fixed = SolveContext.current().fixedMonthlyOtByEmpYm.getOrDefault(emp, Map.of())
                        .getOrDefault(ym, 0);
                return wid(emp) + " " + (ym / 100) + "-" + String.format("%02d", ym % 100) + ": " + amount
                        + " h over the monthly limit of " + limit + " h (Fixed rows alone: " + fixed + " h)";
            }
            if (id.equals("emp-annual-overtime-limit") && key.size() == 3) {
                int year = (Integer) key.get(2);
                int limit = SolveContext.current().calendars.annualOtLimit((String) key.get(1));
                int fixed = SolveContext.current().fixedAnnualOtByEmpYear.getOrDefault(emp, Map.of())
                        .getOrDefault(year, 0);
                return wid(emp) + " " + year + ": " + amount + " h over the annual limit of " + limit
                        + " h (Fixed rows alone: " + fixed + " h)";
            }
            if (id.startsWith("emp-region-") && key.size() == 2) {
                return wid(emp) + " in " + key.get(1) + ": " + amount + " day(s) over the stay limit";
            }
        }
        if (!f.isEmpty() && f.get(0) instanceof EmployeeFact e) {
            return e.wid + ": " + amount + " day(s) of travel time missing between regions";
        }
        return "penalty " + amount + " " + m.justification();
    }

    private String task(String module, String opId) {
        if ("__FIXED__".equals(module) || module == null || module.isBlank()) return String.valueOf(opId);
        String name = moduleNames.get(module);
        return (name == null ? module : name + " (" + module + ")") + " " + opId;
    }

    private String wid(int id) {
        EmployeeFact e = workers.get(id);
        return e == null ? "#" + id : e.wid;
    }

    private String date(int day) {
        LocalDate d = dates.get(day);
        return d == null ? "day " + day : d.toString();
    }

    private String range(List<Integer> days) {
        return days.size() == 1 ? date(days.get(0))
                : date(days.get(0)) + " .. " + date(days.get(days.size() - 1)) + " (" + days.size() + " days)";
    }

}
