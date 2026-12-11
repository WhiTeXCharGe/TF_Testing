package com.yourorg.scheduler.export;

import java.io.*;
import java.nio.file.*;
import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.util.*;

import com.yourorg.scheduler.calendar.SolveContext;
import com.yourorg.scheduler.calendar.WorkerCalendar;
import com.yourorg.scheduler.calendar.WorkingDays;
import com.yourorg.scheduler.config.SolverConstants;
import com.yourorg.scheduler.io.EnvConfigParser;
import com.yourorg.scheduler.io.YamlFiles;
import com.yourorg.scheduler.model.*;
import com.yourorg.scheduler.trip.DeriveResult;
import com.yourorg.scheduler.trip.Flexibility;
import com.yourorg.scheduler.trip.Trip;
import com.yourorg.scheduler.trip.BusyDay;
import com.yourorg.scheduler.trip.TripDeriver;
import com.yourorg.scheduler.trip.TripEntry;
import com.yourorg.scheduler.trip.TripWriter;
import com.yourorg.scheduler.trip.WorkedDay;

import org.yaml.snakeyaml.DumperOptions;
import org.yaml.snakeyaml.LoaderOptions;
import org.yaml.snakeyaml.Yaml;
import org.yaml.snakeyaml.constructor.SafeConstructor;

public class ScheduleExporter {

    @SuppressWarnings("unchecked")
    static void moveFlexibleBeforeCutoffToFixed(
            List<Map<String,Object>> preservedFixed,
            List<Map<String,Object>> preservedFlexible,
            LocalDate planStart,
            int cutOffDayId
    ) {
        DateTimeFormatter DF = DateTimeFormatter.ofPattern("yyyy/MM/dd");

        List<Map<String,Object>> remainFlexible = new ArrayList<>();

        for (Map<String,Object> a : preservedFlexible) {
            if (a == null) continue;

            String wdKey = a.containsKey("work_date_lsit") ? "work_date_lsit" : "work_date_list";
            List<Map<String,Object>> wdl =
                    (List<Map<String,Object>>) a.getOrDefault(wdKey, List.of());

            // split work_date_list
            List<Map<String,Object>> before = new ArrayList<>();
            List<Map<String,Object>> after  = new ArrayList<>();

            for (Map<String,Object> item : wdl) {
                if (item == null) continue;
                String dateStr = String.valueOf(item.get("date"));
                Integer did = YamlFiles.dayIdFromDate(planStart, dateStr);
                if (did == null) continue;

                if (did < cutOffDayId) before.add(item);
                else after.add(item);
            }

            // build FIXED row from before-part
            if (!before.isEmpty()) {
                Map<String,Object> fixedRow = new LinkedHashMap<>(a);
                fixedRow.put("plan_flexibility", "Fixed");
                fixedRow.put("work_date_list", before);

                // refresh start/end from before part
                int minDid = Integer.MAX_VALUE, maxDid = Integer.MIN_VALUE;
                for (Map<String,Object> item : before) {
                    Integer did = YamlFiles.dayIdFromDate(planStart, String.valueOf(item.get("date")));
                    if (did == null) continue;
                    minDid = Math.min(minDid, did);
                    maxDid = Math.max(maxDid, did);
                }
                fixedRow.put("start_date", planStart.plusDays(minDid).format(DF));
                fixedRow.put("end_date",   planStart.plusDays(maxDid).format(DF));

                preservedFixed.add(fixedRow);
            }

            // keep remaining flexible (>= cutoff) only if it has dates
            if (!after.isEmpty()) {
                Map<String,Object> flexRow = new LinkedHashMap<>(a);
                flexRow.put("plan_flexibility", "Flexible");
                flexRow.put("work_date_list", after);

                int minDid = Integer.MAX_VALUE, maxDid = Integer.MIN_VALUE;
                for (Map<String,Object> item : after) {
                    Integer did = YamlFiles.dayIdFromDate(planStart, String.valueOf(item.get("date")));
                    if (did == null) continue;
                    minDid = Math.min(minDid, did);
                    maxDid = Math.max(maxDid, did);
                }
                flexRow.put("start_date", planStart.plusDays(minDid).format(DF));
                flexRow.put("end_date",   planStart.plusDays(maxDid).format(DF));

                remainFlexible.add(flexRow);
            }
        }

        preservedFlexible.clear();
        preservedFlexible.addAll(remainFlexible);
    }

    /** Precondition: {@code PlanBuilder.buildProblem} ran for this same schedule (the trip data comes from {@code SolveContext}). */
    @SuppressWarnings("unchecked")
    public static void overwriteScheduleWithAssignments(
            SinglePassPlan plan,
            LocalDate planStart,
            String schedPath,
            String envPath) throws IOException {

        // ---- Load YAML ----
        Map<String,Object> root;
        try (InputStream in = Files.newInputStream(Paths.get(schedPath))) {
            LoaderOptions opts = new LoaderOptions();
            opts.setCodePointLimit(10 * 1024 * 1024); // ~10 MB
            Yaml yaml = new Yaml(new SafeConstructor(opts));
            root = yaml.load(in);
        }

        // Support both:
        //   { schedule: { ... } }
        // and:
        //   { plan_range: ..., workflow_task_list: ..., assignment_list: ... }
        Map<String,Object> sched = (Map<String,Object>) root.get("schedule");
        if (sched == null || sched.isEmpty()) {
            sched = root;
        }

        // ---- Ensure calendars (optional) ----
        try {
            if (SolveContext.current().calendars == null || SolveContext.current().calendars.weekends.isEmpty()) {
                Map<String,Object> pr = (Map<String,Object>) sched.get("plan_range");
                LocalDate planEnd = LocalDate.parse(
                        String.valueOf(pr.get("end_date")).replace("-", "/"),
                        YamlFiles.DF
                );
                EnvConfigParser.buildCalendars(envPath, planStart, planEnd);
            }
        } catch (Exception ignore) {}

        // ---- Build (module, op) -> operation_task_id map ----
        Map<String,String> opTaskId = new HashMap<>();
        List<Map<String,Object>> wfList =
                (List<Map<String,Object>>) sched.getOrDefault("workflow_task_list", List.of());

        for (Map<String,Object> wf : wfList) {
            String module = String.valueOf(wf.get("id"));
            List<Map<String,Object>> phases =
                    (List<Map<String,Object>>) wf.getOrDefault("phase_task_list", List.of());

            for (Map<String,Object> ph : phases) {
                List<Map<String,Object>> ops =
                        (List<Map<String,Object>>) ph.getOrDefault("operation_task_list", List.of());

                for (Map<String,Object> ot : ops) {
                    String op   = String.valueOf(ot.get("operation")); // e.g. p2o2
                    String otId = String.valueOf(ot.get("id"));        // e.g. e1p2o2
                    opTaskId.put(module + "|" + op, otId);
                }
            }
        }

        // ---- Original assignment list ----
        Object assignmentObj = sched.get("assignment_list");
        List<Map<String,Object>> original =
                (assignmentObj instanceof List)
                        ? (List<Map<String,Object>>) assignmentObj
                        : new ArrayList<>();

        // ---- Description lookup, keyed by (worker, operation_task) ----
        // Newly-generated flexible rows below are built fresh from solved seats and
        // otherwise carry no description. If the same worker keeps the same
        // operation_task across a re-solve (even on different dates), keep its
        // description from whatever the previous run's output already had.
        Map<String,String> descByWorkerTask = new HashMap<>();
        for (Map<String,Object> a : original) {
            if (a == null) continue;
            Object desc = a.get("description");
            if (desc == null) continue;
            String key = String.valueOf(a.get("worker")) + "|" + String.valueOf(a.get("operation_task"));
            descByWorkerTask.put(key, String.valueOf(desc));
        }

        // Preserve original fixed + original flexible
        List<Map<String,Object>> preservedFixed = new ArrayList<>();
        List<Map<String,Object>> preservedFlexible = new ArrayList<>();

        for (Map<String,Object> a : original) {
            if (a == null) continue;
            String flex = String.valueOf(a.getOrDefault("plan_flexibility", "Flexible"));
            if ("fixed".equalsIgnoreCase(flex)) {
                preservedFixed.add(a);
            } else {
                preservedFlexible.add(a);
            }
        }

        // read cut_off_date
        LocalDate cutOffDate = null;
        Object cut = sched.get("cut_off_date");
        if (cut != null) {
            cutOffDate = LocalDate.parse(String.valueOf(cut).replace("-", "/"), YamlFiles.DF);
        } else {
            // if missing, treat as planStart
            cutOffDate = planStart;
        }
        int cutOffDayId = (int)(cutOffDate.toEpochDay() - planStart.toEpochDay());

        // Convert flexible history before cutoff into fixed
        moveFlexibleBeforeCutoffToFixed(preservedFixed, preservedFlexible, planStart, cutOffDayId);

        // ---- Detect "stage1 only" situation (warmPinned still exists) ----
        boolean hasWarmPinned = false;
        if (plan != null && plan.seats != null) {
            for (CrewSeat s : plan.seats) {
                if (s != null && s.warmPinned && s.pinnedWid != null) {
                    hasWarmPinned = true;
                    break;
                }
            }
        }

        // If stage1 only: DO NOT overwrite flexible rows at all
        if (hasWarmPinned) {
            List<Map<String,Object>> merged = new ArrayList<>();
            merged.addAll(preservedFixed);
            merged.addAll(preservedFlexible);

            sched.put("assignment_list", merged);
            writeResult(root, sched, merged, planStart, schedPath);

            System.out.println(
                    "Stage1-only detected (warmPinned exists). Kept original assignments as-is."
                            + " | fixed=" + preservedFixed.size()
                            + " | flexible=" + preservedFlexible.size()
            );
            return;
        }

        // ---- Build a mask of fixed dates per (worker, operation_task_id) so exporter won't duplicate them ----
        Map<String, Set<Integer>> fixedMask = new HashMap<>();

        for (Map<String, Object> a : preservedFixed) {
            if (a == null) continue;

            String wid  = String.valueOf(a.get("worker"));
            String task = String.valueOf(a.get("operation_task")); // operation_task_id (e.g. e1p2o2)
            if (wid == null || task == null) continue;

            String wdKey = a.containsKey("work_date_lsit") ? "work_date_lsit" : "work_date_list";
            List<Map<String, Object>> wdl =
                    (List<Map<String, Object>>) a.getOrDefault(wdKey, List.of());

            Set<Integer> set = fixedMask.computeIfAbsent(wid + "|" + task, k -> new HashSet<>());
            for (Map<String, Object> item : wdl) {
                if (item == null) continue;
                String dateStr = String.valueOf(item.get("date"));
                Integer did = YamlFiles.dayIdFromDate(planStart, dateStr);
                if (did != null) set.add(did);
            }
        }

        // ---- Index blocks by id ----
        Map<Integer, BlockDecision> blockById = new HashMap<>();
        if (plan != null && plan.blocks != null) {
            for (BlockDecision b : plan.blocks) {
                if (b != null) blockById.put(b.id, b);
            }
        }

        DateTimeFormatter DF = DateTimeFormatter.ofPattern("yyyy/MM/dd");

        // ---- Build NEW flexible rows from solved seats (final run) ----
        List<Map<String,Object>> newFlex = new ArrayList<>();

        if (plan != null && plan.seats != null) {
            for (CrewSeat s : plan.seats) {
                if (s == null || WorkerRules.isUnassigned(s.employee)) continue;

                // Skip fixed pinned seats (they come from original fixed rows)
                if (s.pinnedFixed) continue;

                String module = s.module;
                String opId   = s.opId; // p2o2
                String taskId = opTaskId.get(module + "|" + opId); // e1p2o2
                if (taskId == null || "null".equals(taskId)) continue;

                BlockDecision b = blockById.get(s.blockId);

                // Build work map once
                Map<Integer,Integer> byDay = new TreeMap<>();

                // Case A: warmPinned schedule on dummy block (blockId=0) => use pinned span
                if (s.warmPinned && s.blockId == 0
                        && s.pinnedStart != null && s.pinnedDays != null && s.pinnedDays > 0) {

                    int h = (s.pinnedHours != null) ? s.pinnedHours : 8;

                    for (int i = 0; i < s.pinnedDays; i++) {
                        int did = s.pinnedStart + i;
                        if (!WorkingDays.isWorkingDay(did, s.factory)) continue;
                        if (WorkingDays.isWorkerUnavailableByWid(s.employee.wid, did)) continue;
                        if (!WorkerCalendar.isOpen(s.employee.id, did, s.regionIdx)) continue; // trip-closed day
                        byDay.merge(did, h, Integer::sum);
                    }

                // Case B: normal seat attached to a real block => use block span
                } else if (b != null && b.startDay != null && b.days != null && b.days > 0) {

                    int h = (b.hours != null) ? b.hours : b.chosenHours();

                    for (int i = 0; i < b.days; i++) {
                        int did = b.startDay + i;
                        if (!WorkingDays.isWorkingDay(did, s.factory)) continue;
                        if (WorkingDays.isWorkerUnavailableByWid(s.employee.wid, did)) continue;
                        if (!WorkerCalendar.isOpen(s.employee.id, did, s.regionIdx)) continue; // trip-closed day
                        byDay.merge(did, h, Integer::sum);
                    }

                } else {
                    // No usable span -> skip
                    continue;
                }

                // Remove dates that are already fixed for (worker, taskId)
                Set<Integer> mask = fixedMask.get(s.employee.wid + "|" + taskId);
                if (mask != null && !mask.isEmpty()) {
                    byDay.keySet().removeAll(mask);
                }

                if (byDay.isEmpty()) continue;

                int firstIdx = ((TreeMap<Integer,Integer>)byDay).firstKey();
                int lastIdx  = ((TreeMap<Integer,Integer>)byDay).lastKey();

                // build work_date_list
                List<Map<String,Object>> work = new ArrayList<>();
                for (Map.Entry<Integer,Integer> e : byDay.entrySet()) {
                    work.add(Map.of(
                            "date", planStart.plusDays(e.getKey()).format(DF),
                            "hour", e.getValue()
                    ));
                }

                Map<String,Object> row = new LinkedHashMap<>();
                row.put("worker", s.employee.wid);
                row.put("operation_task", taskId);
                row.put("start_date", planStart.plusDays(firstIdx).format(DF));
                row.put("end_date",   planStart.plusDays(lastIdx).format(DF));
                row.put("work_date_list", work);
                row.put("plan_flexibility", "Flexible");
                String desc = descByWorkerTask.get(s.employee.wid + "|" + taskId);
                if (desc != null) row.put("description", desc);
                newFlex.add(row);

            }
        }

        // ---- Write back: fixed preserved + NEW flexible (overwrite old flexible) ----
        List<Map<String,Object>> merged = new ArrayList<>();
        merged.addAll(preservedFixed);
        merged.addAll(newFlex);

        sched.put("assignment_list", merged);
        writeResult(root, sched, merged, planStart, schedPath);

        System.out.println(
                "Overwrote " + schedPath
                        + " | new flexible rows=" + newFlex.size()
                        + " | preserved fixed rows=" + preservedFixed.size()
                        + " | (old flexible overwritten because warmPinned not present)"
        );
    }

    // ---------------------------------------------------------------- trip_list output (design section 6)

    /** Name of the warnings file, written next to the result file only when there is something to report. */
    public static final String TRIP_WARNINGS_FILE = "trip_warnings.txt";

    /**
     * Derives the output trip_list from the final assignment list, puts it right after {@code assignment_list}, adds
     * {@code solver_version}, dumps the YAML and writes (or removes) {@code trip_warnings.txt}.
     */
    @SuppressWarnings("unchecked")
    private static void writeResult(Map<String,Object> root, Map<String,Object> sched,
                                    List<Map<String,Object>> assignments, LocalDate planStart,
                                    String schedPath) throws IOException {
        SolveContext ctx = SolveContext.current();
        List<String> warnings = new ArrayList<>(ctx.tripWarnings);

        // ---- operation_task id -> region: module task = its fab's region; misc task = its own non-neutral region
        Map<String,String> taskRegion = new HashMap<>();
        Set<String> miscIds = new HashSet<>();
        for (Map<String,Object> wf : (List<Map<String,Object>>) sched.getOrDefault("workflow_task_list", List.of())) {
            String region = ctx.calendars.regionOfFab(String.valueOf(wf.get("fab")));
            if (region == null) continue;
            for (Map<String,Object> ph : (List<Map<String,Object>>) wf.getOrDefault("phase_task_list", List.of())) {
                for (Map<String,Object> ot : (List<Map<String,Object>>) ph.getOrDefault("operation_task_list", List.of())) {
                    taskRegion.put(String.valueOf(ot.get("id")), region);
                }
            }
        }
        Object miscObj = sched.get("misc_task_list");
        if (miscObj instanceof List) {
            for (Object o : (List<?>) miscObj) {
                if (!(o instanceof Map)) continue;
                Map<?,?> mt = (Map<?,?>) o;
                String id = YamlFiles.safeStr(mt.get("id"));
                if (!id.isBlank()) miscIds.add(id);
                String region = YamlFiles.safeStr(mt.get("region")).trim();
                if (id.isBlank() || region.isBlank() || ctx.miscNeutralRegions.contains(region)) continue;
                taskRegion.putIfAbsent(id, region);
            }
        }

        // ---- worked days of the final assignment list (rows without a region are not worked days for a trip, but
        // they are busy days: no FI / FO may be put on them). A day is "flexible" when it belongs to a Flexible module
        // task; Fixed rows and misc tasks only stretch a run that has a flexible day.
        List<WorkedDay> days = new ArrayList<>();
        List<BusyDay> busy = new ArrayList<>();
        for (Map<String,Object> a : assignments) {
            if (a == null || a.get("worker") == null) continue;
            String task = String.valueOf(a.get("operation_task"));
            String region = taskRegion.get(task);
            boolean flexible = !"fixed".equalsIgnoreCase(String.valueOf(a.getOrDefault("plan_flexibility", "Flexible")))
                    && !miscIds.contains(task);
            String worker = String.valueOf(a.get("worker")).trim();
            String wdKey = a.containsKey("work_date_lsit") ? "work_date_lsit" : "work_date_list";
            Object wdl = a.get(wdKey);
            if (!(wdl instanceof List)) continue;
            for (Object o : (List<?>) wdl) {
                if (!(o instanceof Map)) continue;
                Map<?,?> item = (Map<?,?>) o;
                if (item.get("hour") instanceof Number && ((Number) item.get("hour")).doubleValue() <= 0) continue;
                try {
                    LocalDate date = planStart.plusDays(YamlFiles.dayIdFromDate(planStart, String.valueOf(item.get("date"))));
                    busy.add(new BusyDay(worker, date, task));
                    if (region != null) days.add(new WorkedDay(worker, date, region, flexible));
                } catch (java.time.format.DateTimeParseException e) {
                    // defensive net, normally unreachable (earlier loops already throw on an unreadable date): an
                    // unreadable date is not a worked day, but say so instead of dropping it silently
                    String msg = "unreadable work date \"" + item.get("date") + "\" of worker " + worker + " task "
                            + a.get("operation_task") + " ignored for trip derivation";
                    warnings.add(msg);
                }
            }
        }

        // ---- Fixed entries of the input trip_list: kept, cut or dropped
        List<TripEntry> fixedEntries = new ArrayList<>();
        List<Trip> enforced = new ArrayList<>();
        for (TripEntry e : ctx.tripEntries) {
            if (e == null) continue;
            boolean fixed = e.trip() == null || e.trip().flexibility() == Flexibility.FIXED;
            if (!fixed) continue; // a Flexible input trip is regenerated
            if (e.worker() == null) {
                String msg = "trip_list Fixed trip without a worker is dropped from the output: " + e.raw();
                warnings.add(msg);
                continue;
            }
            fixedEntries.add(e);
            // only enforced trips take part in the derivation; the others are copied unchanged, never cut
            if (e.enforced() && e.trip() != null) enforced.add(e.trip());
        }

        DeriveResult derived = TripDeriver.derive(days, enforced,
                region -> ctx.calendars.regionStayOffInterval.get(region), ctx.allowCutFixedTrip, busy);
        warnings.addAll(derived.warnings());
        // a trip that could not be created is an error to look at: terminal, load_log.txt and trip_warnings.txt
        for (String w : derived.warnings()) {
            if (w.startsWith("trip_skipped")) {
                String line = "[trips] ERROR " + w + " (no FI/FO is written for this trip)";
                System.out.println(line);
                com.yourorg.scheduler.io.LoadLog.appendLoadLog(line);
            }
        }
        Set<Trip> cut = Collections.newSetFromMap(new IdentityHashMap<>());
        cut.addAll(derived.cutFixed());
        List<TripEntry> kept = new ArrayList<>();
        for (TripEntry e : fixedEntries) {
            if (e.trip() == null || !cut.contains(e.trip())) kept.add(e);
        }
        List<Map<String,Object>> tripList = TripWriter.toYaml(kept, derived.derived(), ctx.tripHistoryDays, planStart);

        // ---- trip_list right after assignment_list; solver_version last
        Map<String,Object> ordered = new LinkedHashMap<>();
        for (Map.Entry<String,Object> e : sched.entrySet()) {
            String k = e.getKey();
            if ("trip_list".equals(k) || "solver_version".equals(k)) continue;
            ordered.put(k, e.getValue());
            if ("assignment_list".equals(k)) ordered.put("trip_list", tripList);
        }
        if (!ordered.containsKey("trip_list")) ordered.put("trip_list", tripList);
        ordered.put("solver_version", SolverConstants.SOLVER_VERSION);
        Map<String,Object> top;
        if (sched == root) {
            top = ordered;
        } else {
            top = root;
            top.put("schedule", ordered);
        }

        DumperOptions opt = new DumperOptions();
        opt.setDefaultFlowStyle(DumperOptions.FlowStyle.BLOCK);
        opt.setPrettyFlow(false); // only affects empty collections: "trip_list: []", not a bracket on its own line
        Yaml yaml = new Yaml(opt);
        Path resultFile = Paths.get(schedPath);
        try (Writer out = Files.newBufferedWriter(resultFile)) {
            yaml.dump(top, out);
        }

        // ---- trip_warnings.txt next to the result: only when there is something to report
        Path warningsFile = resultFile.toAbsolutePath().resolveSibling(TRIP_WARNINGS_FILE);
        if (warnings.isEmpty()) {
            Files.deleteIfExists(warningsFile); // our own file from an earlier run would be stale
        } else {
            Files.write(warningsFile, warnings, java.nio.charset.StandardCharsets.UTF_8);
        }
        System.out.println("trip_list: " + tripList.size() + " worker(s), " + derived.derived().size()
                + " derived trip(s), " + derived.cutFixed().size() + " Fixed trip(s) cut");
    }

}
