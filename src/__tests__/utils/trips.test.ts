import { deriveTrips, effectiveTrips, tripStayDays, workedDays } from '../../utils/trips';
import type { WorkedDay } from '../../utils/trips';
import type { Assignment, ScheduleData, Trip } from '../../types/schedule';
import type { EnvConfig } from '../../types/envConfig';

const I3 = () => 3;

const wd = (worker: string, date: string, region: string): WorkedDay => ({ worker, date, region });

const stored = (worker: string, startDate: string, endDate: string, region: string,
  planFlexibility: Trip['planFlexibility'] = 'Fixed'): Trip => ({
  _id: `trip:${worker}:${region}:${startDate}`,
  worker, startDate, endDate, region, planFlexibility,
});

const summary = (trips: Trip[]) =>
  trips.map(t => [t.worker, t.startDate, t.endDate, t.region]);

describe('tripStayDays', () => {
  it('counts FI and FO inclusive', () => {
    expect(tripStayDays({ startDate: '2025-09-01', endDate: '2025-09-01' })).toBe(1);
    expect(tripStayDays({ startDate: '2025-09-01', endDate: '2025-09-11' })).toBe(11);
    expect(tripStayDays({ startDate: '2025-02-27', endDate: '2025-03-02' })).toBe(4);
  });
});

describe('deriveTrips', () => {
  it('design example: stored trip covers its tasks, only the r2 run is derived', () => {
    const out = deriveTrips(
      [wd('w1', '2026-09-03', 'r1'), wd('w1', '2026-09-04', 'r1'), wd('w1', '2026-09-09', 'r1'),
        wd('w1', '2026-09-12', 'r2'), wd('w1', '2026-09-13', 'r2'), wd('w1', '2026-09-14', 'r2')],
      [stored('w1', '2026-09-01', '2026-09-10', 'r1')],
      I3,
    );
    expect(summary(out)).toEqual([['w1', '2026-09-11', '2026-09-15', 'r2']]);
    expect(out[0].planFlexibility).toBe('Flexible');
    expect(out[0]._id).toBe('auto:w1:r2:2026-09-11');
    expect(out[0].description).toBeUndefined();
  });

  it('gap below the interval continues the run', () => {
    const out = deriveTrips([wd('w1', '2026-09-01', 'r1'), wd('w1', '2026-09-03', 'r1')], [], I3);
    expect(summary(out)).toEqual([['w1', '2026-08-31', '2026-09-04', 'r1']]);
  });

  it('gap equal to the interval splits', () => {
    const out = deriveTrips([wd('w1', '2026-09-01', 'r1'), wd('w1', '2026-09-05', 'r1')], [], I3);
    expect(summary(out)).toEqual([
      ['w1', '2026-08-31', '2026-09-02', 'r1'],
      ['w1', '2026-09-04', '2026-09-06', 'r1'],
    ]);
  });

  it('interval 0 / missing is treated as 1: any gap splits, consecutive days continue', () => {
    const days = [wd('w1', '2026-09-01', 'r1'), wd('w1', '2026-09-03', 'r1')];
    expect(deriveTrips(days, [], () => 1)).toHaveLength(2);
    expect(deriveTrips(days, [], () => 0)).toHaveLength(2);
    expect(deriveTrips(days, [], () => NaN)).toHaveLength(2);
    expect(deriveTrips([wd('w1', '2026-09-01', 'r1'), wd('w1', '2026-09-02', 'r1')], [], () => 1)).toHaveLength(1);
  });

  it('region change gives a shared boundary day (end of one == start of the next)', () => {
    const out = deriveTrips(
      [wd('w1', '2026-09-01', 'r1'), wd('w1', '2026-09-02', 'r1'), wd('w1', '2026-09-03', 'r1'),
        wd('w1', '2026-09-05', 'r2'), wd('w1', '2026-09-06', 'r2')],
      [], I3,
    );
    expect(summary(out)).toEqual([
      ['w1', '2026-08-31', '2026-09-04', 'r1'],
      ['w1', '2026-09-04', '2026-09-07', 'r2'],
    ]);
  });

  it('a stored trip is a barrier: same-region work after it starts a new run', () => {
    const out = deriveTrips(
      [wd('w1', '2026-09-11', 'r1'), wd('w1', '2026-09-12', 'r1'), wd('w1', '2026-09-13', 'r1'),
        wd('w1', '2026-09-05', 'r1')],
      [stored('w1', '2026-09-01', '2026-09-10', 'r1')],
      I3,
    );
    expect(summary(out)).toEqual([['w1', '2026-09-10', '2026-09-14', 'r1']]);
  });

  it('a stored trip between two free days splits them even when the gap is below the interval', () => {
    const days = [wd('w1', '2026-09-03', 'r1'), wd('w1', '2026-09-08', 'r1')];
    expect(deriveTrips(days, [], () => 10)).toHaveLength(1);
    const out = deriveTrips(days, [stored('w1', '2026-09-05', '2026-09-06', 'r1')], () => 10);
    expect(summary(out)).toEqual([
      ['w1', '2026-09-02', '2026-09-04', 'r1'],
      ['w1', '2026-09-07', '2026-09-09', 'r1'],
    ]);
  });

  it('weekend FI/FO are kept (Sunday FI, Saturday FO)', () => {
    const out = deriveTrips([wd('w1', '2026-09-07', 'r1'), wd('w1', '2026-09-11', 'r1')], [], () => 10);
    expect(summary(out)).toEqual([['w1', '2026-09-06', '2026-09-12', 'r1']]);
    expect(new Date('2026-09-06T00:00:00').getDay()).toBe(0);
    expect(new Date('2026-09-12T00:00:00').getDay()).toBe(6);
  });

  it('covers days on the stored trip FI and FO day too (both ends included)', () => {
    const out = deriveTrips(
      [wd('w1', '2026-09-01', 'r1'), wd('w1', '2026-09-10', 'r1')],
      [stored('w1', '2026-09-01', '2026-09-10', 'r1')], I3,
    );
    expect(out).toEqual([]);
  });

  it('a Flexible stored trip of ANY region covers the day', () => {
    const out = deriveTrips(
      [wd('w1', '2026-09-05', 'r2')],
      [stored('w1', '2026-09-01', '2026-09-10', 'r1', 'Flexible')], I3,
    );
    expect(out).toEqual([]);
  });

  it('tight transit: the next trip starts on, not before, the previous end', () => {
    const out = deriveTrips([wd('w1', '2026-09-01', 'r1'), wd('w1', '2026-09-02', 'r2')], [], I3);
    expect(summary(out)).toEqual([
      ['w1', '2026-08-31', '2026-09-02', 'r1'],
      ['w1', '2026-09-02', '2026-09-03', 'r2'],
    ]);
    expect(out[1]._id).toBe('auto:w1:r2:2026-09-02');
  });

  it('a derived trip never starts before the end of a preceding stored trip', () => {
    const out = deriveTrips(
      [wd('w1', '2026-09-11', 'r2')],
      [stored('w1', '2026-09-01', '2026-09-10', 'r1')], I3,
    );
    expect(summary(out)).toEqual([['w1', '2026-09-10', '2026-09-12', 'r2']]);
  });

  it('two regions on one day: the alphabetically smaller wins', () => {
    const out = deriveTrips([wd('w1', '2026-09-03', 'r2'), wd('w1', '2026-09-03', 'r1')], [], I3);
    expect(summary(out)).toEqual([['w1', '2026-09-02', '2026-09-04', 'r1']]);
  });

  it('duplicate days are deduped', () => {
    expect(deriveTrips([wd('w1', '2026-09-03', 'r1'), wd('w1', '2026-09-03', 'r1')], [], I3)).toHaveLength(1);
  });

  it('workers are independent; another worker\'s stored trip does not cover', () => {
    const out = deriveTrips(
      [wd('w2', '2026-09-03', 'r1'), wd('w2', '2026-09-05', 'r2'),
        wd('w1', '2026-09-03', 'r1'), wd('w1', '2026-09-20', 'r1')],
      [stored('w1', '2026-09-01', '2026-09-10', 'r1')], I3,
    );
    expect(summary(out)).toEqual([
      ['w1', '2026-09-19', '2026-09-21', 'r1'],
      ['w2', '2026-09-02', '2026-09-04', 'r1'],
      ['w2', '2026-09-04', '2026-09-06', 'r2'],
    ]);
  });

  it('output is sorted by worker then start', () => {
    const out = deriveTrips(
      [wd('w2', '2026-09-03', 'r1'), wd('w1', '2026-09-20', 'r1'),
        wd('w1', '2026-09-03', 'r1'), wd('w2', '2026-09-30', 'r1')],
      [], I3,
    );
    expect(out.map(t => `${t.worker}@${t.startDate}`)).toEqual(
      ['w1@2026-09-02', 'w1@2026-09-19', 'w2@2026-09-02', 'w2@2026-09-29']);
  });

  it('empty input gives no trips; a worker with only stored trips gives none', () => {
    expect(deriveTrips([], [], I3)).toEqual([]);
    expect(deriveTrips([], [stored('w1', '2026-09-01', '2026-09-10', 'r1')], I3)).toEqual([]);
  });

  it('does not mutate its inputs', () => {
    const days = [wd('w1', '2026-09-11', 'r2'), wd('w1', '2026-09-05', 'r1')];
    const trips = [stored('w1', '2026-09-01', '2026-09-10', 'r1')];
    const daysCopy = JSON.parse(JSON.stringify(days));
    const tripsCopy = JSON.parse(JSON.stringify(trips));
    deriveTrips(days, trips, I3);
    expect(days).toEqual(daysCopy);
    expect(trips).toEqual(tripsCopy);
  });

  it('is deterministic (same input, same output)', () => {
    const days = [wd('w1', '2026-09-11', 'r2'), wd('w1', '2026-09-12', 'r2'), wd('w2', '2026-09-05', 'r1')];
    expect(deriveTrips(days, [], I3)).toEqual(deriveTrips(days, [], I3));
  });
});

// ── workedDays / effectiveTrips ───────────────────────────────────────────────

const envConfig = {
  workflowList: [],
  fabList: [
    { id: 'fabA', region: 'r1', unavailableDates: [] },
    { id: 'fabB', region: 'r2', unavailableDates: [] },
    { id: 'fabNone', unavailableDates: [] },
  ],
  regionList: [
    { id: 'r1', stayOffInterval: 3, unavailableDates: [] },
    { id: 'r2', stayOffInterval: 3, unavailableDates: [] },
  ],
  customerCompanyList: [],
  workerCompanyList: [],
  workerList: [
    { id: 'wZ', unavailableDates: [] },
    { id: 'wA', unavailableDates: [] },
  ],
  transiteDayMap: [],
} as unknown as EnvConfig;

function wt(id: string, fab: string | undefined) {
  return {
    id,
    fab,
    phaseTaskList: [{
      id: `${id}-p`, phase: 'ph', startDate: '2025-09-01', endDate: '2025-09-30',
      operationTaskList: [{ id: `${id}-op`, operation: 'o', workloadHours: 8 }],
    }],
  };
}

const misc = (id: string, region: string | undefined) => ({ id, region, phaseTaskList: [] });

function assignment(worker: string, operationTask: string, startDate: string, endDate: string,
  hours: Array<[string, number]> = []): Assignment {
  return {
    worker, operationTask, startDate, endDate,
    workDateList: hours.map(([date, hour]) => ({ date, hour })),
    planFlexibility: 'Flexible',
  };
}

function schedule(assignmentList: Assignment[], tripList?: Trip[]): ScheduleData {
  return {
    planRange: { startDate: '2025-09-01', endDate: '2025-10-31' },
    workflowTaskList: [
      wt('tA', 'fabA'), wt('tB', 'fabB'), wt('tN', 'fabNone'), wt('tU', undefined),
      misc('miscR2', 'r2'), misc('miscNone', undefined),
    ],
    assignmentList,
    ...(tripList ? { tripList } : {}),
  } as unknown as ScheduleData;
}

describe('workedDays', () => {
  it('resolves the region via fab (regular task) or the task\'s own region (misc task)', () => {
    const days = workedDays(envConfig, schedule([
      assignment('wA', 'tA-op', '2025-09-02', '2025-09-02', [['2025-09-02', 8]]),
      assignment('wA', 'miscR2', '2025-09-05', '2025-09-05', [['2025-09-05', 4]]),
    ]));
    expect(days).toEqual([
      { worker: 'wA', date: '2025-09-02', region: 'r1' },
      { worker: 'wA', date: '2025-09-05', region: 'r2' },
    ]);
  });

  it('ignores assignments without a region (no fab region, no fab, misc without region, unknown task)', () => {
    const days = workedDays(envConfig, schedule([
      assignment('wA', 'tN-op', '2025-09-02', '2025-09-03'),
      assignment('wA', 'tU-op', '2025-09-02', '2025-09-03'),
      assignment('wA', 'miscNone', '2025-09-02', '2025-09-03'),
      assignment('wA', 'ghost', '2025-09-02', '2025-09-03'),
    ]));
    expect(days).toEqual([]);
  });

  it('counts only dates with hour > 0', () => {
    const days = workedDays(envConfig, schedule([
      assignment('wA', 'tA-op', '2025-09-02', '2025-09-04',
        [['2025-09-02', 8], ['2025-09-03', 0], ['2025-09-04', 4]]),
    ]));
    expect(days.map(d => d.date)).toEqual(['2025-09-02', '2025-09-04']);
  });

  it('uses every date from start to end when workDateList is empty', () => {
    const days = workedDays(envConfig, schedule([assignment('wA', 'tA-op', '2025-09-02', '2025-09-04')]));
    expect(days.map(d => d.date)).toEqual(['2025-09-02', '2025-09-03', '2025-09-04']);
  });
});

describe('effectiveTrips', () => {
  const tasks = (worker: string, task: string, from: string, to: string) =>
    assignment(worker, task, from, to);

  it('user example: stored 09/01-09/15 covers tasks 09/02-09/10, nothing derived, stored untouched', () => {
    const s = stored('wA', '2025-09-01', '2025-09-15', 'r1');
    const sched = schedule([tasks('wA', 'tA-op', '2025-09-02', '2025-09-10')], [s]);
    const before = JSON.parse(JSON.stringify(sched));
    const out = effectiveTrips(envConfig, sched);
    expect(out).toEqual([s]);
    expect(out[0]).toBe(s);
    expect(sched).toEqual(before);
  });

  it('a task moved outside every stored trip gets a new derived trip; the stored trip stays', () => {
    const s = stored('wA', '2025-09-01', '2025-09-15', 'r1');
    const sched = schedule([tasks('wA', 'tA-op', '2025-09-20', '2025-09-22')], [s]);
    const out = effectiveTrips(envConfig, sched);
    expect(out.map(t => t._id)).toEqual([s._id, 'auto:wA:r1:2025-09-19']);
    expect(summary(out)).toEqual([
      ['wA', '2025-09-01', '2025-09-15', 'r1'],
      ['wA', '2025-09-19', '2025-09-23', 'r1'],
    ]);
    expect(out[0]).toBe(s);
  });

  it('works without a stored trip_list and uses the region stayOffInterval', () => {
    // 09/02 and 09/06: gap 3 == interval 3 -> split
    const out = effectiveTrips(envConfig, schedule([
      tasks('wA', 'tA-op', '2025-09-02', '2025-09-02'),
      tasks('wA', 'tA-op', '2025-09-06', '2025-09-06'),
    ]));
    expect(out.map(t => [t.startDate, t.endDate])).toEqual([
      ['2025-09-01', '2025-09-03'],
      ['2025-09-05', '2025-09-07'],
    ]);
    // 09/02 and 09/05: gap 2 < 3 -> merged
    const merged = effectiveTrips(envConfig, schedule([
      tasks('wA', 'tA-op', '2025-09-02', '2025-09-02'),
      tasks('wA', 'tA-op', '2025-09-05', '2025-09-05'),
    ]));
    expect(merged.map(t => [t.startDate, t.endDate])).toEqual([['2025-09-01', '2025-09-06']]);
  });

  it('orders by workerList order (unknown workers last, alphabetically), then start', () => {
    const out = effectiveTrips(envConfig, schedule([
      tasks('wA', 'tA-op', '2025-09-20', '2025-09-20'),
      tasks('wA', 'tA-op', '2025-09-02', '2025-09-02'),
      tasks('wZ', 'tA-op', '2025-09-10', '2025-09-10'),
      tasks('wY', 'tA-op', '2025-09-10', '2025-09-10'),
      tasks('wX', 'tA-op', '2025-09-10', '2025-09-10'),
    ], [stored('wA', '2025-10-01', '2025-10-05', 'r2')]));
    expect(out.map(t => `${t.worker}@${t.startDate}`)).toEqual([
      'wZ@2025-09-09',
      'wA@2025-09-01',
      'wA@2025-09-19',
      'wA@2025-10-01',
      'wX@2025-09-09',
      'wY@2025-09-09',
    ]);
  });

  it('returns only derived trips for assignments with no region', () => {
    expect(effectiveTrips(envConfig, schedule([tasks('wA', 'tN-op', '2025-09-02', '2025-09-05')]))).toEqual([]);
  });
});

describe('r_other region', () => {
  const env = {
    fabList: [{ id: 'fab1', name: 'F', region: 'r1' }],
    regionList: [{ id: 'r1', name: 'Kansai' }, { id: 'r_other', name: 'Other' }],
    workerList: [{ id: 'w1', name: 'W1' }],
  } as unknown as EnvConfig;
  const row = (operationTask: string, date: string): Assignment => ({
    worker: 'w1', operationTask, startDate: date, endDate: date, workDateList: [], planFlexibility: 'Fixed', description: '',
  });
  const schedule = {
    planRange: { startDate: '2026-09-01', endDate: '2026-09-30' },
    workflowTaskList: [{ id: 'misc_1', region: 'r_other', phaseTaskList: [] }],
    assignmentList: [row('misc_1', '2026-09-07')],
    tripList: [],
  } as unknown as ScheduleData;

  it('days there count as worked days for FIFO, like any region', () => {
    expect(workedDays(env, schedule).map(d => `${d.date} ${d.region}`)).toEqual(['2026-09-07 r_other']);
  });

  it('a FIFO is generated for them', () => {
    expect(effectiveTrips(env, schedule).map(t => t.region)).toEqual(['r_other']);
  });

  it('a FIFO already stored in the file is kept', () => {
    const own = stored('w1', '2026-09-06', '2026-09-08', 'r_other');
    expect(effectiveTrips(env, { ...schedule, tripList: [own] })).toEqual([own]);
  });
});

