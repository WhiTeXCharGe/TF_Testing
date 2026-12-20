import type { EnvConfig, ScheduleData, Violation } from '../types.js';

export function runBackendConstraints(envConfig: EnvConfig, schedule: ScheduleData): Violation[] {
  return [
    ...checkBarOverlaps(schedule),
    ...checkTaskWorkerCount(envConfig, schedule),
    ...checkPhaseSequenceOrder(schedule),
    ...checkRequiredWorkload(envConfig, schedule),
    ...checkResponsibleWorker(envConfig, schedule),
    ...checkTravelDays(envConfig, schedule),
    ...checkOvertimeLimits(envConfig, schedule),
    ...checkStayDuration(envConfig, schedule),
  ];
}

// ── 残業時間制約: monthly/annual overtime per worker must stay within their company's limit ──
// Overtime for a calendar day = hours worked beyond the standard 8h/day, summed
// across ALL of that worker's assignments on that day (a worker can be on more
// than one task the same day). Aggregated per worker per month (YYYY-MM) and
// per year (YYYY), then compared against worker_company_list's
// monthly_overtime_limit / annual_overtime_limit. Heavy (scans every work date
// for every assignment) — this is why it only runs on-demand via 制約チェック
// rather than live on every edit.
const STANDARD_DAY_HOURS = 8;

function checkOvertimeLimits(envConfig: EnvConfig, schedule: ScheduleData): Violation[] {
  const violations: Violation[] = [];
  const workerCompanyMap = new Map(envConfig.workerCompanyList.map(wc => [wc.id, wc]));
  const workerById = new Map(envConfig.workerList.map(w => [w.id, w]));

  // worker → date → total hours worked that day (across all their assignments)
  const dailyHoursByWorker = new Map<string, Map<string, number>>();
  // worker → set of assignment indices (for reporting)
  const workerIndices = new Map<string, number[]>();
  schedule.assignmentList.forEach((a, idx) => {
    let dateMap = dailyHoursByWorker.get(a.worker);
    if (!dateMap) { dateMap = new Map(); dailyHoursByWorker.set(a.worker, dateMap); }
    let touchedThisAssignment = false;
    for (const wd of a.workDateList) {
      if (wd.hour <= 0) continue;
      dateMap.set(wd.date, (dateMap.get(wd.date) ?? 0) + wd.hour);
      touchedThisAssignment = true;
    }
    if (touchedThisAssignment) {
      const list = workerIndices.get(a.worker) ?? [];
      list.push(idx);
      workerIndices.set(a.worker, list);
    }
  });

  for (const [workerId, dateMap] of dailyHoursByWorker.entries()) {
    const worker = workerById.get(workerId);
    if (!worker) continue;
    const company = worker.workerCompany ? workerCompanyMap.get(worker.workerCompany) : undefined;
    if (!company) continue;

    const monthlyOvertime = new Map<string, number>();
    const annualOvertime = new Map<string, number>();
    for (const [date, hours] of dateMap.entries()) {
      const overtime = Math.max(0, hours - STANDARD_DAY_HOURS);
      if (overtime <= 0) continue;
      const [year, month] = date.split('-');
      if (!year || !month) continue;
      const monthKey = `${year}-${month}`;
      monthlyOvertime.set(monthKey, (monthlyOvertime.get(monthKey) ?? 0) + overtime);
      annualOvertime.set(year, (annualOvertime.get(year) ?? 0) + overtime);
    }

    const indices = workerIndices.get(workerId) ?? [];
    const workerLabel = worker.name ?? workerId;

    if (company.monthlyOvertimeLimit != null && company.monthlyOvertimeLimit > 0) {
      for (const [monthKey, hours] of monthlyOvertime.entries()) {
        if (hours > company.monthlyOvertimeLimit) {
          violations.push({
            type: 'OVERTIME',
            assignmentIndices: indices,
            severity: 'error',
            message: `残業時間超過(月): worker=${workerLabel} ${monthKey} 残業=${hours}h 上限=${company.monthlyOvertimeLimit}h`,
          });
        }
      }
    }

    if (company.annualOvertimeLimit != null && company.annualOvertimeLimit > 0) {
      for (const [year, hours] of annualOvertime.entries()) {
        if (hours > company.annualOvertimeLimit) {
          violations.push({
            type: 'OVERTIME',
            assignmentIndices: indices,
            severity: 'error',
            message: `残業時間超過(年): worker=${workerLabel} ${year} 残業=${hours}h 上限=${company.annualOvertimeLimit}h`,
          });
        }
      }
    }
  }

  return violations;
}

// ── 同一日作業重複禁止: same worker cannot have two assignments on the same day ──
// (moved from the frontend live-checker for performance with large datasets — was
// re-run on every bar move; now only runs on-demand via 制約チェック.)
function checkBarOverlaps(schedule: ScheduleData): Violation[] {
  const violations: Violation[] = [];
  const byWorker = new Map<string, number[]>();
  schedule.assignmentList.forEach((a, index) => {
    const list = byWorker.get(a.worker) ?? [];
    list.push(index);
    byWorker.set(a.worker, list);
  });

  for (const indices of byWorker.values()) {
    const dayToIndices = new Map<string, number[]>();
    for (const index of indices) {
      const assignment = schedule.assignmentList[index]!;
      for (const wd of assignment.workDateList) {
        if (wd.hour <= 0) continue;
        const list = dayToIndices.get(wd.date) ?? [];
        list.push(index);
        dayToIndices.set(wd.date, list);
      }
    }

    for (const [date, dayIndices] of dayToIndices) {
      if (dayIndices.length > 1) {
        const [a, b] = dayIndices;
        if (a !== undefined && b !== undefined) {
          violations.push({
            type: 'OVERLAP',
            assignmentIndices: [a, b],
            date,
            severity: 'error',
            message: `同一日作業重複禁止: ${date} に同一作業者へ複数割当`,
          });
        }
      }
    }
  }
  return violations;
}

// ── 最小・最大作業者数: unique worker count per operationTask must stay within range ──
function checkTaskWorkerCount(envConfig: EnvConfig, schedule: ScheduleData): Violation[] {
  const violations: Violation[] = [];

  // The task's own min/max first, else its operation's in EnvConfig. Operations
  // are looked up inside the task's workflow first (as the solver does), since
  // two workflows may reuse an operation id. The recommended range is a soft
  // preference, not a limit, so it is not checked here.
  const operationRange = new Map<string, { min?: number; max?: number }>();
  for (const wf of envConfig.workflowList) {
    for (const ph of wf.phaseList) {
      for (const op of ph.operationList) {
        const range = { min: op.minWorkerNum || undefined, max: op.maxWorkerNum || undefined };
        operationRange.set(`${wf.id}|${op.id}`, range);
        if (!operationRange.has(op.id)) operationRange.set(op.id, range);
      }
    }
  }

  const opTaskRange = new Map<string, { min?: number; max?: number }>();
  for (const wt of schedule.workflowTaskList) {
    for (const pt of wt.phaseTaskList) {
      for (const ot of pt.operationTaskList) {
        const opRange = operationRange.get(`${wt.workflow}|${ot.operation}`) ?? operationRange.get(ot.operation);
        const min = ot.minWorkerNum || opRange?.min;
        const max = ot.maxWorkerNum || opRange?.max;
        opTaskRange.set(ot.id, { min, max: min != null && max != null ? Math.max(min, max) : max });
      }
    }
  }

  // Count unique workers per operationTask across all dates (not per-day)
  const opTaskWorkers = new Map<string, Set<string>>();
  schedule.assignmentList.forEach(a => {
    if (!a.workDateList.some(wd => wd.hour > 0)) return;
    const set = opTaskWorkers.get(a.operationTask) ?? new Set<string>();
    set.add(a.worker);
    opTaskWorkers.set(a.operationTask, set);
  });

  for (const [operationTaskId, workerSet] of opTaskWorkers.entries()) {
    const range = opTaskRange.get(operationTaskId);
    if (!range) continue;
    const { min, max } = range;

    const relatedIndices = schedule.assignmentList
      .map((a, i) => ({ a, i }))
      .filter(({ a }) => a.operationTask === operationTaskId && a.workDateList.some(wd => wd.hour > 0))
      .map(x => x.i);

    if (min != null && workerSet.size < min) {
      violations.push({
        type: 'TASK_WORKER_COUNT',
        assignmentIndices: relatedIndices,
        severity: 'error',
        message: `最小作業者数違反: ${operationTaskId} count=${workerSet.size} min=${min}`,
      });
    }

    if (max != null && workerSet.size > max) {
      violations.push({
        type: 'TASK_WORKER_COUNT',
        assignmentIndices: relatedIndices,
        severity: 'error',
        message: `最大作業者数違反: ${operationTaskId} count=${workerSet.size} max=${max}`,
      });
    }
  }

  return violations;
}

// ── 工程間順序: phase N+1 must not start before all assignments in phase N finish ──
function checkPhaseSequenceOrder(schedule: ScheduleData): Violation[] {
  const violations: Violation[] = [];

  for (const wt of schedule.workflowTaskList) {
    const phases = wt.phaseTaskList;
    if (phases.length < 2) continue;

    // Collect last work date for each phase
    const phaseLastDate: Map<string, string> = new Map();
    for (const pt of phases) {
      let last = '';
      for (const ot of pt.operationTaskList) {
        for (const a of schedule.assignmentList) {
          if (a.operationTask !== ot.id) continue;
          for (const wd of a.workDateList) {
            if (wd.hour > 0 && wd.date > last) last = wd.date;
          }
        }
      }
      if (last) phaseLastDate.set(pt.id, last);
    }

    // Check each consecutive pair
    for (let i = 0; i < phases.length - 1; i++) {
      const current = phases[i];
      const next = phases[i + 1];
      if (!current || !next) continue;

      const currentLastDate = phaseLastDate.get(current.id);
      if (!currentLastDate) continue;

      // Find assignments in the next phase that start before current phase ends
      for (const ot of next.operationTaskList) {
        for (let idx = 0; idx < schedule.assignmentList.length; idx++) {
          const a = schedule.assignmentList[idx]!;
          if (a.operationTask !== ot.id) continue;
          const firstWorkDate = a.workDateList
            .filter(wd => wd.hour > 0)
            .map(wd => wd.date)
            .sort()[0];
          if (firstWorkDate && firstWorkDate <= currentLastDate) {
            violations.push({
              type: 'PHASE_SEQUENCE',
              assignmentIndices: [idx],
              date: firstWorkDate,
              severity: 'error',
              message: `工程順序違反: ${wt.name ?? wt.id} — ${next.name ?? next.id} が ${current.name ?? current.id} の完了前(${currentLastDate})に開始しています (${firstWorkDate})`,
            });
          }
        }
      }
    }
  }

  return violations;
}

// ── 必要作業量: total assigned hours for an operationTask must land in
// [required, required + X*T], where:
//   required = ot.workloadHours (the declared target for the task)
//   X        = number of unique workers actually assigned work on the task
//   T        = the operation's max declared hours/day (op.workHours), i.e.
//              one worker's biggest possible single-day contribution
//
// The ceiling is "required + one extra worker-day of slack" — formally
// required=X·T·D and ceiling=X·T·(D+1), and since (D+1)−D is always 1,
// ceiling−required always reduces to exactly X·T regardless of D. That
// cancellation is deliberate: D (how many distinct days the task took) is
// not well-defined when different workers on the same task work different,
// non-overlapping date ranges. (Formerly duplicated on the frontend, which
// re-ran this scan on every edit — moved here entirely for performance.)
function checkRequiredWorkload(envConfig: EnvConfig, schedule: ScheduleData): Violation[] {
  const violations: Violation[] = [];

  // operation → declared max hours/day
  const operationWorkHours = new Map<string, number[]>();
  for (const wf of envConfig.workflowList) {
    for (const ph of wf.phaseList) {
      for (const op of ph.operationList) {
        if (op.workHours && op.workHours.length > 0) operationWorkHours.set(op.id, op.workHours);
      }
    }
  }

  // operationTask → { workloadHours, operationId, label }
  const opTaskMeta = new Map<string, { workloadHours: number; operationId: string; label: string }>();
  for (const wt of schedule.workflowTaskList) {
    for (const pt of wt.phaseTaskList) {
      for (const ot of pt.operationTaskList) {
        if (ot.workloadHours > 0) {
          opTaskMeta.set(ot.id, { workloadHours: ot.workloadHours, operationId: ot.operation, label: ot.name ?? ot.id });
        }
      }
    }
  }
  if (opTaskMeta.size === 0) return violations;

  // Sum actual hours, unique workers, and the biggest single-day hour value
  // actually observed, per operationTask.
  const actualMap = new Map<string, { total: number; workers: Set<string>; maxObservedDayHours: number; indices: number[] }>();
  schedule.assignmentList.forEach((a, idx) => {
    if (!opTaskMeta.has(a.operationTask)) return;
    const sum = a.workDateList.reduce((acc, wd) => acc + (wd.hour > 0 ? wd.hour : 0), 0);
    if (sum === 0) return;
    const entry = actualMap.get(a.operationTask) ?? { total: 0, workers: new Set<string>(), maxObservedDayHours: 0, indices: [] };
    entry.total += sum;
    entry.workers.add(a.worker);
    for (const wd of a.workDateList) {
      if (wd.hour > entry.maxObservedDayHours) entry.maxObservedDayHours = wd.hour;
    }
    entry.indices.push(idx);
    actualMap.set(a.operationTask, entry);
  });

  for (const [opTaskId, { total, workers, maxObservedDayHours, indices }] of actualMap.entries()) {
    const meta = opTaskMeta.get(opTaskId)!;
    const declared = operationWorkHours.get(meta.operationId);
    const T = declared && declared.length > 0 ? Math.max(...declared) : (maxObservedDayHours || 8);
    const X = workers.size;
    const ceiling = meta.workloadHours + X * T;

    if (total < meta.workloadHours) {
      violations.push({
        type: 'WORKLOAD_TOTAL',
        assignmentIndices: indices,
        severity: 'warning',
        message: `必要作業量不足: ${meta.label} 実績=${total}h 必要=${meta.workloadHours}h (不足 ${meta.workloadHours - total}h)`,
      });
    } else if (total > ceiling) {
      violations.push({
        type: 'WORKLOAD_TOTAL',
        assignmentIndices: indices,
        severity: 'warning',
        message: `過剰作業量: ${meta.label} 実績=${total}h 必要=${meta.workloadHours}h 上限=${ceiling}h`,
      });
    }
  }

  return violations;
}

// ── 作業責任者: every day a phase of a module has planned work, a manager must work in that phase ──
// Same rule as Timefold's "phase-manager-every-day": the unit is (module, phase, day),
// not the operation task. A manager on any operation task of the phase counts, and a
// Fixed row counts as a manager too. A day with Fixed work only is the planner's own
// and is not checked. Misc tasks have no phase and are skipped.
export function checkResponsibleWorker(envConfig: EnvConfig, schedule: ScheduleData): Violation[] {
  const managerIds = new Set(envConfig.workerList.filter(w => w.isManager).map(w => w.id));
  if (managerIds.size === 0) return [];

  // operationTask → its phase of its module (workflow task)
  const phaseOfOpTask = new Map<string, { key: string; label: string }>();
  for (const wt of schedule.workflowTaskList) {
    for (const pt of wt.phaseTaskList) {
      const key = `${wt.id}\u0000${pt.id}`;
      const label = `${wt.name ?? wt.id} / ${pt.name ?? pt.id}`;
      for (const ot of pt.operationTaskList) phaseOfOpTask.set(ot.id, { key, label });
    }
  }

  // phase → date → who works that day
  type Day = { managers: number; planned: number; indices: number[] };
  const phases = new Map<string, { label: string; days: Map<string, Day> }>();
  schedule.assignmentList.forEach((a, idx) => {
    const phase = phaseOfOpTask.get(a.operationTask);
    if (!phase) return;
    const isManager = managerIds.has(a.worker);
    const isPlanned = a.planFlexibility !== 'Fixed';
    for (const wd of a.workDateList) {
      if (!(wd.hour > 0)) continue;
      let entry = phases.get(phase.key);
      if (!entry) { entry = { label: phase.label, days: new Map() }; phases.set(phase.key, entry); }
      const day = entry.days.get(wd.date) ?? { managers: 0, planned: 0, indices: [] };
      if (isManager) day.managers++;
      if (isPlanned) day.planned++;
      if (!day.indices.includes(idx)) day.indices.push(idx);
      entry.days.set(wd.date, day);
    }
  });

  const violations: Violation[] = [];
  for (const { label, days } of phases.values()) {
    const missing = [...days.entries()]
      .filter(([, d]) => d.managers === 0 && d.planned > 0)
      .sort(([a], [b]) => a.localeCompare(b));
    // The same indices on every day of a phase, so the result dialog shows one row per phase.
    const indices = [...new Set(missing.flatMap(([, d]) => d.indices))].sort((a, b) => a - b);
    for (const [date] of missing) {
      violations.push({
        type: 'RESPONSIBLE_WORKER',
        assignmentIndices: indices,
        severity: 'error',
        date,
        message: `作業責任者なし: ${label} ${date} — この日、フェーズに責任者（isManager）が割り当てられていません`,
      });
    }
  }
  return violations;
}

// ── 移動日制: worker moving between regions needs transit days in between ──
function checkTravelDays(envConfig: EnvConfig, schedule: ScheduleData): Violation[] {
  const violations: Violation[] = [];
  if (!envConfig.transiteDayMap || envConfig.transiteDayMap.length === 0) return [];

  // Build fab → region map
  const fabRegion = new Map(envConfig.fabList.map(f => [f.id, f.region ?? '']));

  // Build operationTask → fab map
  const opTaskFab = new Map<string, string>();
  for (const wt of schedule.workflowTaskList) {
    const fab = wt.fab ?? '';
    for (const pt of wt.phaseTaskList) {
      for (const ot of pt.operationTaskList) {
        opTaskFab.set(ot.id, fab);
      }
    }
  }

  // Build transit lookup: "fromRegion→toRegion" → days
  const transitMap = new Map<string, number>();
  for (const t of envConfig.transiteDayMap) {
    transitMap.set(`${t.from}→${t.to}`, t.days);
  }

  // Group assignments by worker, sorted by first work date
  const byWorker = new Map<string, Array<{ idx: number; opTaskId: string; workDates: string[] }>>();
  schedule.assignmentList.forEach((a, idx) => {
    const dates = a.workDateList.filter(wd => wd.hour > 0).map(wd => wd.date).sort();
    if (dates.length === 0) return;
    const list = byWorker.get(a.worker) ?? [];
    list.push({ idx, opTaskId: a.operationTask, workDates: dates });
    byWorker.set(a.worker, list);
  });

  for (const [, assignments] of byWorker.entries()) {
    const sorted = assignments.sort((a, b) => (a.workDates[0] ?? '') < (b.workDates[0] ?? '') ? -1 : 1);

    for (let i = 0; i < sorted.length - 1; i++) {
      const curr = sorted[i];
      const next = sorted[i + 1];
      if (!curr || !next) continue;

      const currFab = opTaskFab.get(curr.opTaskId) ?? '';
      const nextFab = opTaskFab.get(next.opTaskId) ?? '';
      const currRegion = fabRegion.get(currFab) ?? '';
      const nextRegion = fabRegion.get(nextFab) ?? '';

      if (!currRegion || !nextRegion || currRegion === nextRegion) continue;

      const requiredDays = transitMap.get(`${currRegion}→${nextRegion}`) ?? transitMap.get(`${nextRegion}→${currRegion}`);
      if (!requiredDays) continue;

      const currLastDate = curr.workDates[curr.workDates.length - 1] ?? '';
      const nextFirstDate = next.workDates[0] ?? '';

      // Calculate gap in days
      const gapMs = new Date(nextFirstDate).getTime() - new Date(currLastDate).getTime();
      const gapDays = Math.floor(gapMs / 86400000);

      if (gapDays < requiredDays) {
        violations.push({
          type: 'TRAVEL_DAYS',
          assignmentIndices: [curr.idx, next.idx],
          date: nextFirstDate,
          severity: 'error',
          message: `移動日不足: ${currRegion} → ${nextRegion} — 必要 ${requiredDays}日 / 実際 ${gapDays}日 (${currLastDate} → ${nextFirstDate})`,
        });
      }
    }
  }

  return violations;
}

// ── 滞在期間制約: max_stay_on / max_annual_stay per region ──
// Primary source: schedule.tripList, the client's effective trips (stored +
// automatic, see effectiveTrips in src/utils/trips.ts). Each trip is one stay:
// FI = startDate, FO = endDate, BOTH days count (stay = FO - FI + 1). maxStayOn
// caps a single trip's stay (works like a visa). maxAnnualStay caps the total
// trip-days a worker spends in a region within one calendar year — a trip that
// straddles a Dec/Jan boundary has its days split between the two years instead
// of being attributed entirely to either one. A trip counts even when no task
// lies inside it (e.g. the user moved its FO). The violation's indices are the
// worker's assignments in the trip's region that intersect [FI, FO].
//
// Fallback (schedule.tripList undefined = old client): stints are derived from
// the assignments as before — consecutive same-region assignments for a worker
// are merged into one stint when the gap between them is within the region's
// stayOffInterval; flightInDate/flightOutDate are firstWorkDate-1 / lastWorkDate+1
// and the stay is FO - FI (the old client-side computeFlightStintsMultiRegion).
function addDays(dateStr: string, n: number): string {
  const d = new Date(`${dateStr}T00:00:00`);
  d.setDate(d.getDate() + n);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${dd}`;
}

function daysBetween(a: string, b: string): number {
  return Math.round((new Date(`${b}T00:00:00`).getTime() - new Date(`${a}T00:00:00`).getTime()) / 86400000);
}

interface FlightStint {
  regionId: string;
  firstWorkDate: string;
  lastWorkDate: string;
  flightInDate: string;
  flightOutDate: string;
  indices: number[];
}

function computeFlightStintsMultiRegion(
  assignments: Array<{ startDate: string; endDate: string; regionId: string; idx: number }>,
  regionStayOff: Map<string, number>,
): FlightStint[] {
  if (assignments.length === 0) return [];
  const sorted = [...assignments].sort((a, b) => a.startDate.localeCompare(b.startDate));

  const stints: FlightStint[] = [];
  const first = sorted[0]!;
  let curRegion = first.regionId;
  let curFirst = first.startDate;
  let curLast = first.endDate;
  let curIndices = [first.idx];

  for (let i = 1; i < sorted.length; i++) {
    const { startDate, endDate, regionId, idx } = sorted[i]!;
    if (regionId === curRegion) {
      const gap = daysBetween(curLast, startDate) - 1;
      const interval = regionStayOff.get(curRegion) ?? 0;
      if (gap <= interval) {
        if (endDate > curLast) curLast = endDate;
        curIndices.push(idx);
        continue;
      }
    }
    stints.push({
      regionId: curRegion,
      firstWorkDate: curFirst,
      lastWorkDate: curLast,
      flightInDate: addDays(curFirst, -1),
      flightOutDate: addDays(curLast, 1),
      indices: curIndices,
    });
    curRegion = regionId;
    curFirst = startDate;
    curLast = endDate;
    curIndices = [idx];
  }
  stints.push({
    regionId: curRegion,
    firstWorkDate: curFirst,
    lastWorkDate: curLast,
    flightInDate: addDays(curFirst, -1),
    flightOutDate: addDays(curLast, 1),
    indices: curIndices,
  });
  return stints;
}

// Splits the half-open interval [flightInDate, flightOutDate) into per-calendar-year
// day counts, so a stint crossing a Dec/Jan boundary contributes only the days that
// actually fall in each year toward that year's annual total.
function splitStayByYear(flightInDate: string, flightOutDate: string): Map<string, number> {
  const result = new Map<string, number>();
  if (!isRealDate(flightInDate) || !isRealDate(flightOutDate)) return result;
  let cursor = flightInDate;
  // hard cap: a valid range advances one calendar year per iteration
  for (let guard = 0; cursor < flightOutDate && guard < 200; guard++) {
    const year = cursor.slice(0, 4);
    const nextYearStart = `${Number(year) + 1}-01-01`;
    const segmentEnd = nextYearStart < flightOutDate ? nextYearStart : flightOutDate;
    result.set(year, (result.get(year) ?? 0) + daysBetween(cursor, segmentEnd));
    cursor = segmentEnd;
  }
  return result;
}

// True for a real calendar date in strict YYYY-MM-DD form (rejects "garbage",
// "2026/09/01" and "2026-02-30").
function isRealDate(s: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(s)) return false;
  const d = new Date(`${s}T00:00:00`);
  return !Number.isNaN(d.getTime()) && addDays(s, 0) === s;
}

// One stay to be checked: [flightInDate, flightOutDate] as shown in messages.
// `days` is the stay length compared with maxStayOn; `yearSplit` computes the
// per-calendar-year day counts used for maxAnnualStay (lazily: only called when
// the region has that limit).
interface StayItem {
  regionId: string;
  flightInDate: string;
  flightOutDate: string;
  days: number;
  yearSplit: () => Map<string, number>;
  indices: number[];
}

function checkStayDuration(envConfig: EnvConfig, schedule: ScheduleData): Violation[] {
  const violations: Violation[] = [];

  const regionById = new Map(envConfig.regionList.map(r => [r.id, r]));
  if (regionById.size === 0) return violations;

  const fabRegion = new Map(envConfig.fabList.map(f => [f.id, f.region ?? null]));
  const regionStayOff = new Map(envConfig.regionList.map(r => [r.id, r.stayOffInterval ?? 0]));

  // operationTask (or misc workflowTask) id → regionId
  const opTaskRegionMap = new Map<string, string | null>();
  for (const wt of schedule.workflowTaskList) {
    if (wt.phaseTaskList.length === 0) {
      opTaskRegionMap.set(wt.id, wt.region ?? null);
    } else {
      const regionId = wt.fab ? (fabRegion.get(wt.fab) ?? null) : null;
      for (const pt of wt.phaseTaskList) {
        for (const ot of pt.operationTaskList) {
          opTaskRegionMap.set(ot.id, regionId);
        }
      }
    }
  }

  const workerById = new Map(envConfig.workerList.map(w => [w.id, w]));

  const workerRegionAssignments = new Map<string, Array<{ startDate: string; endDate: string; regionId: string; idx: number }>>();
  schedule.assignmentList.forEach((a, idx) => {
    if (!a.workDateList.some(wd => wd.hour > 0)) return;
    const regionId = opTaskRegionMap.get(a.operationTask) ?? null;
    if (!regionId) return;
    const list = workerRegionAssignments.get(a.worker) ?? [];
    list.push({ startDate: a.startDate, endDate: a.endDate, regionId, idx });
    workerRegionAssignments.set(a.worker, list);
  });

  // worker → stays to check
  const staysByWorker = new Map<string, StayItem[]>();
  if (schedule.tripList !== undefined) {
    for (const trip of schedule.tripList) {
      // malformed or inverted trips cannot be checked meaningfully: skip them
      if (!isRealDate(trip.startDate) || !isRealDate(trip.endDate) || trip.endDate < trip.startDate) continue;
      const assignments = workerRegionAssignments.get(trip.worker) ?? [];
      const list = staysByWorker.get(trip.worker) ?? [];
      list.push({
        regionId: trip.region,
        flightInDate: trip.startDate,
        flightOutDate: trip.endDate,
        // FI and FO both count: FO - FI + 1
        days: daysBetween(trip.startDate, trip.endDate) + 1,
        // [FI, FO + 1 day) is half-open, so FO itself is included
        yearSplit: () => splitStayByYear(trip.startDate, addDays(trip.endDate, 1)),
        indices: assignments
          .filter(a => a.regionId === trip.region && a.startDate <= trip.endDate && a.endDate >= trip.startDate)
          .map(a => a.idx),
      });
      staysByWorker.set(trip.worker, list);
    }
  } else {
    for (const [workerId, assignments] of workerRegionAssignments.entries()) {
      staysByWorker.set(workerId, computeFlightStintsMultiRegion(assignments, regionStayOff).map(stint => ({
        regionId: stint.regionId,
        flightInDate: stint.flightInDate,
        flightOutDate: stint.flightOutDate,
        days: daysBetween(stint.flightInDate, stint.flightOutDate),
        yearSplit: () => splitStayByYear(stint.flightInDate, stint.flightOutDate),
        indices: stint.indices,
      })));
    }
  }

  for (const [workerId, stays] of staysByWorker.entries()) {
    const worker = workerById.get(workerId);
    const workerLabel = worker?.name ?? workerId;

    // worker+region+year → accumulated stay-days (for maxAnnualStay)
    const annualTotals = new Map<string, { regionId: string; year: string; days: number; indices: Set<number> }>();

    for (const stay of stays) {
      const region = regionById.get(stay.regionId);
      if (!region) continue;
      const duration = stay.days;

      if (region.maxStayOn != null && region.maxStayOn > 0 && duration > region.maxStayOn) {
        violations.push({
          type: 'STAY_DURATION',
          assignmentIndices: stay.indices,
          severity: 'error',
          message: `滞在期間超過: worker=${workerLabel} region=${stay.regionId} ${stay.flightInDate}〜${stay.flightOutDate} 滞在=${duration}日 上限=${region.maxStayOn}日`,
        });
      }

      if (region.maxAnnualStay != null && region.maxAnnualStay > 0) {
        for (const [year, days] of stay.yearSplit().entries()) {
          const key = `${stay.regionId}::${year}`;
          const entry = annualTotals.get(key) ?? { regionId: stay.regionId, year, days: 0, indices: new Set<number>() };
          entry.days += days;
          for (const i of stay.indices) entry.indices.add(i);
          annualTotals.set(key, entry);
        }
      }
    }

    for (const { regionId, year, days, indices } of annualTotals.values()) {
      const region = regionById.get(regionId);
      if (!region || region.maxAnnualStay == null || region.maxAnnualStay <= 0) continue;
      if (days > region.maxAnnualStay) {
        violations.push({
          type: 'STAY_DURATION',
          assignmentIndices: [...indices],
          severity: 'error',
          message: `年間滞在日数超過: worker=${workerLabel} region=${regionId} ${year}年 滞在=${days}日 上限=${region.maxAnnualStay}日`,
        });
      }
    }
  }

  return violations;
}
