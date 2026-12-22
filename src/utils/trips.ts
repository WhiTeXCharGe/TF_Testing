import type { EnvConfig } from '../types/envConfig';
import type { ScheduleData, Trip } from '../types/schedule';
import { addDays, diffDays, generateDateRange } from './dateUtils';

// Automatic trips (design GanttChartEditor_TripFifo_Design20261023.md §3).
// Pure functions: the stored trips (schedule.tripList) are never touched; the
// trips that stored trips do not cover are DERIVED from the worked days with
// the backend TripDeriver algorithm (Timefold/.../trip/TripDeriver.java,
// non-cut path). Derived trips are a pure function of the synced state, so
// every collaborator sees the same ones.

// Days in this region are not travel: the backend treats it as "no region"
// (SolverParams misc_neutral_regions), so no FIFO is generated for them.
const NEUTRAL_REGION = 'r_other';

export interface WorkedDay {
  worker: string;
  date: string; // YYYY-MM-DD
  region: string;
}

// Worked days per worker with the region of the task they work on. Region
// resolution is exactly buildWorkerTimelineModel's (workerViewModel.ts): a
// misc task (no phases) uses its own `region`; any other task uses its fab's
// region. No region -> the assignment contributes nothing.
export function workedDays(envConfig: EnvConfig, schedule: ScheduleData): WorkedDay[] {
  const fabRegion = new Map(envConfig.fabList.map(f => [f.id, f.region ?? null]));
  const opTaskRegion = new Map<string, string | null>();
  for (const wt of schedule.workflowTaskList) {
    if (wt.phaseTaskList.length === 0) {
      opTaskRegion.set(wt.id, wt.region ?? null);
    } else {
      const regionId = wt.fab ? (fabRegion.get(wt.fab) ?? null) : null;
      for (const pt of wt.phaseTaskList) {
        for (const ot of pt.operationTaskList) opTaskRegion.set(ot.id, regionId);
      }
    }
  }

  const out: WorkedDay[] = [];
  for (const a of schedule.assignmentList) {
    const region = opTaskRegion.get(a.operationTask);
    if (!region || region === NEUTRAL_REGION) continue;
    let dates: string[];
    if (a.workDateList.length > 0) {
      dates = a.workDateList.filter(wd => wd.hour > 0).map(wd => wd.date);
    } else if (a.startDate && a.endDate && a.startDate <= a.endDate) {
      dates = generateDateRange(a.startDate, a.endDate);
    } else {
      dates = [];
    }
    for (const date of dates) out.push({ worker: a.worker, date, region });
  }
  return out;
}

// Inclusive stay length of a trip: FO - FI + 1.
export function tripStayDays(t: { startDate: string; endDate: string }): number {
  return diffDays(t.startDate, t.endDate) + 1;
}

interface Item {
  start: string;
  end: string;
  region: string;
  derived: boolean;
}

function deriveForWorker(
  worker: string,
  days: WorkedDay[],
  stored: Trip[],
  intervalOf: (regionId: string) => number,
): Trip[] {
  // 0. dedupe; two regions on one day -> the alphabetically smaller region wins
  const dayRegion = new Map<string, string>();
  for (const d of days) {
    const old = dayRegion.get(d.date);
    if (old === undefined || d.region < old) dayRegion.set(d.date, d.region);
  }

  // 1. days inside ANY stored trip of this worker (both ends included) are covered
  const free = [...dayRegion.entries()]
    .filter(([date]) => !stored.some(t => date >= t.startDate && date <= t.endDate))
    .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

  const interval = (region: string): number => Math.max(1, intervalOf(region) || 0);
  // A stored trip whose window intersects the open interval (prev, next)
  const barrierBetween = (prev: string, next: string): boolean =>
    stored.some(t => t.startDate < next && t.endDate > prev);

  // 2. runs -> derived trips (start is mutable: the neighbour check may move it)
  const items: Item[] = stored.map(t => ({ start: t.startDate, end: t.endDate, region: t.region, derived: false }));
  let i = 0;
  while (i < free.length) {
    const region = free[i][1];
    const first = free[i][0];
    let last = first;
    let j = i + 1;
    while (j < free.length) {
      const [next, nextRegion] = free[j];
      if (nextRegion !== region) break;
      const gap = diffDays(last, next) - 1;
      if (gap >= interval(region)) break;
      if (barrierBetween(last, next)) break;
      last = next;
      j++;
    }
    items.push({ start: addDays(first, -1), end: addDays(last, 1), region, derived: true });
    i = j;
  }

  // 3. neighbour check over derived + stored trips in start order (stored first
  // on equal start): a derived trip may start on, but never before, the
  // previous item's end; otherwise it is moved to that end.
  const cmp = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);
  items.sort((a, b) =>
    cmp(a.start, b.start) || (a.derived ? 1 : 0) - (b.derived ? 1 : 0) || cmp(a.end, b.end));
  let prevEnd: string | null = null;
  for (const it of items) {
    if (it.derived && prevEnd !== null && it.start < prevEnd) it.start = prevEnd;
    if (prevEnd === null || it.end > prevEnd) prevEnd = it.end;
  }
  items.sort((a, b) => cmp(a.start, b.start) || cmp(a.end, b.end));

  return items
    .filter(it => it.derived)
    .map(it => ({
      _id: `auto:${worker}:${it.region}:${it.start}`,
      worker,
      startDate: it.start,
      endDate: it.end,
      region: it.region,
      planFlexibility: 'Flexible' as const,
    }));
}

// Derived (automatic) trips only. `stored` trips are never modified or removed;
// they only mark days as covered and act as barriers between runs.
export function deriveTrips(
  days: WorkedDay[],
  stored: Trip[],
  intervalOf: (regionId: string) => number,
): Trip[] {
  const workers = [...new Set(days.map(d => d.worker))].sort();
  const out: Trip[] = [];
  for (const worker of workers) {
    out.push(...deriveForWorker(
      worker,
      days.filter(d => d.worker === worker),
      stored.filter(t => t.worker === worker),
      intervalOf,
    ));
  }
  return out;
}

// Stored + derived trips, ordered by worker (first appearance in
// envConfig.workerList, unknown workers last) then startDate.
export function effectiveTrips(envConfig: EnvConfig, schedule: ScheduleData): Trip[] {
  const stored = schedule.tripList ?? [];
  const regionInterval = new Map(envConfig.regionList.map(r => [r.id, r.stayOffInterval ?? 0]));
  const derived = deriveTrips(
    workedDays(envConfig, schedule),
    stored,
    regionId => regionInterval.get(regionId) ?? 0,
  );

  const workerOrder = new Map<string, number>();
  for (const w of envConfig.workerList) {
    if (!workerOrder.has(w.id)) workerOrder.set(w.id, workerOrder.size);
  }
  const rank = (worker: string): number => workerOrder.get(worker) ?? Number.MAX_SAFE_INTEGER;

  // Array.prototype.sort is stable: on equal worker/start, stored precede derived.
  return [...stored, ...derived].sort((a, b) => {
    const ra = rank(a.worker);
    const rb = rank(b.worker);
    if (ra !== rb) return ra < rb ? -1 : 1;
    if (ra === Number.MAX_SAFE_INTEGER && a.worker !== b.worker) return a.worker < b.worker ? -1 : 1;
    return a.startDate < b.startDate ? -1 : a.startDate > b.startDate ? 1 : 0;
  });
}
