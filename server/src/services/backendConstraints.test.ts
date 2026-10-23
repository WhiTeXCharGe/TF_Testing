import { describe, it, expect } from 'vitest';
import { runBackendConstraints } from './backendConstraints.js';
import type { Assignment, EnvConfig, Region, ScheduleData, Trip } from '../types.js';

// Two regions (r1 at fab f1, r2 at fab f2), two workers, one task per fab.
function makeEnv(r1: Partial<Region> = {}, r2: Partial<Region> = {}): EnvConfig {
  return {
    workflowList: [],
    fabList: [{ id: 'f1', region: 'r1' }, { id: 'f2', region: 'r2' }],
    regionList: [{ id: 'r1', ...r1 }, { id: 'r2', ...r2 }],
    workerList: [
      { id: 'w1', name: 'Alice', unavailableDates: [] },
      { id: 'w2', name: 'Bob', unavailableDates: [] },
    ],
    transiteDayMap: [],
    customerCompanyList: [],
    workerCompanyList: [],
  };
}

function asg(worker: string, operationTask: string, startDate: string, endDate: string): Assignment {
  return {
    worker, operationTask, startDate, endDate, planFlexibility: 'Flexible',
    workDateList: [{ date: startDate, hour: 8 }],
  };
}

function makeSchedule(assignmentList: Assignment[], tripList?: Trip[]): ScheduleData {
  const op = (id: string) => ({ id, operation: 'op', workloadHours: 8 });
  const wt = (id: string, fab: string, opId: string) => ({
    id, workflow: 'wf', fab,
    phaseTaskList: [{ id: `${id}_p`, phase: 'ph', startDate: '2025-12-01', endDate: '2026-12-31', operationTaskList: [op(opId)] }],
  });
  return {
    planRange: { startDate: '2025-12-01', endDate: '2026-12-31' },
    workflowTaskList: [wt('t1', 'f1', 'o1'), wt('t2', 'f2', 'o2')],
    assignmentList,
    ...(tripList ? { tripList } : {}),
  };
}

const trip = (worker: string, startDate: string, endDate: string, region: string): Trip =>
  ({ worker, startDate, endDate, region, planFlexibility: 'Flexible' });

const stay = (env: EnvConfig, sch: ScheduleData) =>
  runBackendConstraints(env, sch).filter(v => v.type === 'STAY_DURATION');

describe('checkStayDuration with tripList', () => {
  const sept = [asg('w1', 'o1', '2026-09-02', '2026-09-10')];
  const septTrip = [trip('w1', '2026-09-01', '2026-09-11', 'r1')];

  it('counts both FI and FO: 09-01..09-11 is 11 days, so maxStayOn 10 violates', () => {
    const v = stay(makeEnv({ maxStayOn: 10 }), makeSchedule(sept, septTrip));
    expect(v).toHaveLength(1);
    expect(v[0]!.message).toBe(
      '滞在期間超過: worker=Alice region=r1 2026-09-01〜2026-09-11 滞在=11日 上限=10日');
    expect(v[0]!.assignmentIndices).toEqual([0]);
  });

  it('maxStayOn 11 does not violate', () => {
    expect(stay(makeEnv({ maxStayOn: 11 }), makeSchedule(sept, septTrip))).toEqual([]);
  });

  it('splits a Dec 29 - Jan 3 trip 3 / 3 per year (inclusive) for maxAnnualStay', () => {
    const sch = makeSchedule(
      [asg('w1', 'o1', '2025-12-31', '2026-01-02')],
      [trip('w1', '2025-12-29', '2026-01-03', 'r1')],
    );
    // limit 2 -> both years (3 days each) exceed
    const v = stay(makeEnv({ maxAnnualStay: 2 }), sch);
    expect(v.map(x => x.message)).toEqual([
      '年間滞在日数超過: worker=Alice region=r1 2025年 滞在=3日 上限=2日',
      '年間滞在日数超過: worker=Alice region=r1 2026年 滞在=3日 上限=2日',
    ]);
    expect(v[0]!.assignmentIndices).toEqual([0]);
    // limit 3 -> exactly at the limit, no violation
    expect(stay(makeEnv({ maxAnnualStay: 3 }), sch)).toEqual([]);
  });

  it('splits a Dec 30 - Jan 3 trip 2 / 3 per year (both end days included)', () => {
    const sch = makeSchedule([], [trip('w1', '2025-12-30', '2026-01-03', 'r1')]);
    const v = stay(makeEnv({ maxAnnualStay: 1 }), sch);
    expect(v.map(x => x.message)).toEqual([
      '年間滞在日数超過: worker=Alice region=r1 2025年 滞在=2日 上限=1日',
      '年間滞在日数超過: worker=Alice region=r1 2026年 滞在=3日 上限=1日',
    ]);
    // limit 2: only 2026 (3 days) exceeds
    expect(stay(makeEnv({ maxAnnualStay: 2 }), sch).map(x => x.message)).toEqual([
      '年間滞在日数超過: worker=Alice region=r1 2026年 滞在=3日 上限=2日',
    ]);
  });

  it('sums several trips of one worker/region within a year', () => {
    const sch = makeSchedule([], [
      trip('w1', '2026-03-01', '2026-03-05', 'r1'), // 5
      trip('w1', '2026-06-01', '2026-06-04', 'r1'), // 4
    ]);
    const v = stay(makeEnv({ maxAnnualStay: 8 }), sch);
    expect(v.map(x => x.message)).toEqual(['年間滞在日数超過: worker=Alice region=r1 2026年 滞在=9日 上限=8日']);
    expect(stay(makeEnv({ maxAnnualStay: 9 }), sch)).toEqual([]);
  });

  it('still counts a trip with no task inside it (user-moved FO)', () => {
    // work only 09-02..09-03, but the trip was extended to 09-20 (20 days)
    const sch = makeSchedule(
      [asg('w1', 'o1', '2026-09-02', '2026-09-03')],
      [trip('w1', '2026-09-01', '2026-09-20', 'r1')],
    );
    const v = stay(makeEnv({ maxStayOn: 10 }), sch);
    expect(v).toHaveLength(1);
    expect(v[0]!.message).toContain('滞在=20日');

    // a trip without any assignment at all is also counted (no indices to highlight)
    const empty = stay(makeEnv({ maxStayOn: 10 }), makeSchedule([], [trip('w1', '2026-09-01', '2026-09-20', 'r1')]));
    expect(empty).toHaveLength(1);
    expect(empty[0]!.assignmentIndices).toEqual([]);
  });

  it('highlights only the worker\'s assignments in the trip region that intersect [FI, FO]', () => {
    const sch = makeSchedule([
      asg('w1', 'o1', '2026-09-02', '2026-09-03'), // 0: in the trip
      asg('w1', 'o1', '2026-10-01', '2026-10-02'), // 1: outside the trip
      asg('w1', 'o2', '2026-09-04', '2026-09-05'), // 2: other region
      asg('w2', 'o1', '2026-09-02', '2026-09-03'), // 3: other worker
      asg('w1', 'o1', '2026-08-30', '2026-09-01'), // 4: touches FI
    ], [trip('w1', '2026-09-01', '2026-09-11', 'r1')]);
    const v = stay(makeEnv({ maxStayOn: 10 }), sch);
    expect(v).toHaveLength(1);
    expect(v[0]!.assignmentIndices).toEqual([0, 4]);
  });

  it('keeps trips of different regions and workers independent', () => {
    const sch = makeSchedule([], [
      trip('w1', '2026-09-01', '2026-09-11', 'r1'), // 11 days in r1 (limit 10) -> violates
      trip('w1', '2026-09-12', '2026-09-22', 'r2'), // 11 days in r2 (limit 11) -> ok
      trip('w2', '2026-09-01', '2026-09-10', 'r1'), // 10 days in r1 -> ok
    ]);
    const v = stay(makeEnv({ maxStayOn: 10 }, { maxStayOn: 11 }), sch);
    expect(v.map(x => x.message)).toEqual([
      '滞在期間超過: worker=Alice region=r1 2026-09-01〜2026-09-11 滞在=11日 上限=10日',
    ]);
  });

  it('does not add up different regions or different workers for the annual limit', () => {
    const sch = makeSchedule([], [
      trip('w1', '2026-03-01', '2026-03-05', 'r1'), // 5
      trip('w2', '2026-03-01', '2026-03-05', 'r1'), // 5 (other worker)
      trip('w1', '2026-04-01', '2026-04-05', 'r2'), // 5 (other region)
    ]);
    expect(stay(makeEnv({ maxAnnualStay: 5 }, { maxAnnualStay: 5 }), sch)).toEqual([]);
  });

  it('skips a trip of an unknown region', () => {
    const sch = makeSchedule([], [trip('w1', '2026-09-01', '2026-09-30', 'nope')]);
    expect(stay(makeEnv({ maxStayOn: 1 }), sch)).toEqual([]);
  });

  it('an empty tripList means no stays (the old derivation is NOT used)', () => {
    const sch = makeSchedule([asg('w1', 'o1', '2026-09-02', '2026-09-30')], []);
    expect(stay(makeEnv({ maxStayOn: 1 }), sch)).toEqual([]);
  });
});

describe('checkStayDuration with malformed trips', () => {
  const env = () => makeEnv({ maxStayOn: 1, maxAnnualStay: 1 });
  it.each([
    ['garbage FO', trip('w1', '2026-09-01', 'garbage', 'r1')],
    ['garbage FI', trip('w1', 'garbage', '2026-09-11', 'r1')],
    ['slash dates', trip('w1', '2026/09/01', '2026/09/11', 'r1')],
    ['impossible date', trip('w1', '2026-02-30', '2026-03-05', 'r1')],
    ['FO before FI', trip('w1', '2026-09-11', '2026-09-01', 'r1')],
  ])('skips %s without hanging', (_n, bad) => {
    expect(stay(env(), makeSchedule([], [bad]))).toEqual([]);
  }, 5000);

  it('still checks the valid trips next to a malformed one', () => {
    const v = stay(env(), makeSchedule([], [trip('w1', '2026-09-01', 'garbage', 'r1'), trip('w1', '2026-09-01', '2026-09-03', 'r1')]));
    expect(v.map(x => x.message)).toContain('滞在期間超過: worker=Alice region=r1 2026-09-01〜2026-09-03 滞在=3日 上限=1日');
  });

  it('does not compute the year split for a region without maxAnnualStay', () => {
    // a 150-year trip is fine when only maxStayOn is set
    const v = stay(makeEnv({ maxStayOn: 10 }), makeSchedule([], [trip('w1', '2026-01-01', '2176-01-01', 'r1')]));
    expect(v).toHaveLength(1);
  }, 5000);
});

describe('checkStayDuration without tripList (old client)', () => {
  it('derives stints from the assignments: FO - FI as before', () => {
    // work 09-02..09-10 -> stint FI 09-01, FO 09-11, 10 days (FO - FI)
    const sch = makeSchedule([asg('w1', 'o1', '2026-09-02', '2026-09-10')]);
    expect(stay(makeEnv({ maxStayOn: 10 }), sch)).toEqual([]);
    const v = stay(makeEnv({ maxStayOn: 9 }), sch);
    expect(v.map(x => x.message)).toEqual([
      '滞在期間超過: worker=Alice region=r1 2026-09-01〜2026-09-11 滞在=10日 上限=9日',
    ]);
    expect(v[0]!.assignmentIndices).toEqual([0]);
  });

  it('merges assignments within stayOffInterval and splits the annual total over the year boundary', () => {
    const sch = makeSchedule([
      asg('w1', 'o1', '2025-12-30', '2025-12-31'),
      asg('w1', 'o1', '2026-01-02', '2026-01-02'),
    ]);
    // stint FI 12-29, FO 01-03 -> [12-29, 01-03): 3 days in 2025, 2 in 2026
    const v = stay(makeEnv({ maxAnnualStay: 1, stayOffInterval: 2 }), sch);
    expect(v.map(x => x.message)).toEqual([
      '年間滞在日数超過: worker=Alice region=r1 2025年 滞在=3日 上限=1日',
      '年間滞在日数超過: worker=Alice region=r1 2026年 滞在=2日 上限=1日',
    ]);
    expect(v[0]!.assignmentIndices).toEqual([0, 1]);
  });
});

describe('TRAVEL_DAYS is unaffected by tripList', () => {
  it('reports the same travel violation with and without tripList', () => {
    const env = makeEnv();
    env.transiteDayMap = [{ from: 'r1', to: 'r2', days: 3 }];
    const assignments = [
      asg('w1', 'o1', '2026-09-01', '2026-09-01'),
      asg('w1', 'o2', '2026-09-03', '2026-09-03'), // gap 2 < 3
    ];
    const travel = (sch: ScheduleData) => runBackendConstraints(env, sch).filter(v => v.type === 'TRAVEL_DAYS');
    const without = travel(makeSchedule(assignments));
    expect(without).toHaveLength(1);
    expect(travel(makeSchedule(assignments, [trip('w1', '2026-08-31', '2026-09-04', 'r1')]))).toEqual(without);
    expect(travel(makeSchedule(assignments, []))).toEqual(without);
  });
});
