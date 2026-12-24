import { buildWorkerTimelineModel } from '../../components/GanttChart/workerViewModel';
import { EnvConfig } from '../../types/envConfig';
import { ScheduleData } from '../../types/schedule';

// ── Minimal fixtures ──────────────────────────────────────────────────────────

const ENV: EnvConfig = {
  workflowList: [
    { id: 'wf_std', name: 'Standard', phaseList: [{ id: 'p1', name: 'Setup', operationList: [{ id: 'op1', name: 'Heavy' }] }] },
    { id: 'wf_misc', name: 'Other Work', phaseList: [] },
  ],
  fabList: [{ id: 'fab1', name: 'Osaka', region: 'r1', unavailableDates: [] }],
  regionList: [{ id: 'r1', name: 'Kansai', unavailableDates: [] }],
  customerCompanyList: [],
  workerCompanyList: [{ id: 'co1', name: 'TechCorp', unavailableDates: [] }],
  workerList: [
    { id: 'w001', name: 'Alice', workerCompany: 'co1', unavailableDates: [] },
    { id: 'w002', name: 'Bob',   workerCompany: 'co1', unavailableDates: [] },
    { id: 'w003', name: 'Carol', workerCompany: 'co1', unavailableDates: [{ single: { days: ['2025-09-03'] } }] },
  ],
  transiteDayMap: [],
};

const SCHEDULE: ScheduleData = {
  planRange: { startDate: '2025-09-01', endDate: '2025-09-05' },
  workflowTaskList: [
    {
      id: 'wt001', name: 'Module A', workflow: 'wf_std', fab: 'fab1',
      phaseTaskList: [
        {
          id: 'pt1', phase: 'p1', startDate: '2025-09-01', endDate: '2025-09-05',
          operationTaskList: [
            { id: 'ot1', operation: 'op1', workloadHours: 40 },
            { id: 'ot2', operation: 'op1', workloadHours: 40 },
          ],
        },
      ],
    },
  ],
  assignmentList: [
    { worker: 'w001', operationTask: 'ot1', startDate: '2025-09-01', endDate: '2025-09-02', planFlexibility: 'Flexible', workDateList: [] },
    { worker: 'w001', operationTask: 'ot2', startDate: '2025-09-03', endDate: '2025-09-05', planFlexibility: 'Flexible', workDateList: [] },
    { worker: 'w002', operationTask: 'ot1', startDate: '2025-09-01', endDate: '2025-09-05', planFlexibility: 'Flexible', workDateList: [] },
  ],
};

const DATES = ['2025-09-01', '2025-09-02', '2025-09-03', '2025-09-04', '2025-09-05'];

// ── Tests ─────────────────────────────────────────────────────────────────────

describe('buildWorkerTimelineModel', () => {
  let model: ReturnType<typeof buildWorkerTimelineModel>;

  beforeEach(() => {
    model = buildWorkerTimelineModel(ENV, SCHEDULE, DATES, '2025-09-01');
  });

  it('includes workers with assignments', () => {
    const ids = model.rows.map(r => r.workerId);
    expect(ids).toContain('w001');
    expect(ids).toContain('w002');
  });

  it('includes workers with unavailable dates even without assignments', () => {
    const ids = model.rows.map(r => r.workerId);
    expect(ids).toContain('w003');
  });

  it('does not include workers with no assignments and no unavailable dates', () => {
    const envWithExtra: EnvConfig = {
      ...ENV,
      workerList: [...ENV.workerList, { id: 'w_none', name: 'Nobody', unavailableDates: [] }],
    };
    const m = buildWorkerTimelineModel(envWithExtra, SCHEDULE, DATES, '2025-09-01');
    const ids = m.rows.map(r => r.workerId);
    expect(ids).not.toContain('w_none');
  });

  it('fills unavailable day cells for w003', () => {
    const carolRow = model.rows.find(r => r.workerId === 'w003')!;
    expect(carolRow).toBeDefined();
    const sep3Index = DATES.indexOf('2025-09-03');
    expect(carolRow.dayCells[sep3Index].kind).toBe('unavailable');
  });

  it('fills work day cells for w001', () => {
    const aliceRow = model.rows.find(r => r.workerId === 'w001')!;
    const idx = DATES.indexOf('2025-09-01');
    expect(aliceRow.dayCells[idx].kind).toBe('work');
  });

  it('generates correct month groups', () => {
    expect(model.monthGroups).toHaveLength(1);
    expect(model.monthGroups[0].label).toBe('9月');
    expect(model.monthGroups[0].span).toBe(5);
  });

  it('two consecutive same-fab tasks for same worker create separate segments', () => {
    // w001 has ot1 (sep01-02) and ot2 (sep03-05) - different assignmentIndex → separate bars
    const aliceRow = model.rows.find(r => r.workerId === 'w001')!;
    const workSegments = aliceRow.segments.filter(s => s.kind === 'work');
    expect(workSegments.length).toBeGreaterThanOrEqual(2);
  });

  it('worker meta contains company name', () => {
    const aliceRow = model.rows.find(r => r.workerId === 'w001')!;
    expect(aliceRow.meta.company).toBe('TechCorp');
    expect(aliceRow.meta.name).toBe('Alice');
  });

  it('returns only workers with unavailable dates when dates array is empty', () => {
    const m = buildWorkerTimelineModel(ENV, SCHEDULE, [], '2025-09-01');
    // Carol (w003) has unavailable dates so she still appears; w001/w002 have no off-dates
    // and with empty dates no assignments overlap, but they are still in assignedWorkerIds
    // from the schedule — so at least Carol should be present
    const ids = m.rows.map(r => r.workerId);
    expect(ids).toContain('w003');
  });
});

// The unavailable-date red bar reflects each worker's own personal
// unavailableDates only. A company-wide holiday or a region-wide stand-down
// (WorkerCompany.unavailableDates / Region.unavailableDates) was tried too,
// but made real-data timelines noisy, so it's gated off by the
// SHOW_COMPANY_REGION_UNAVAILABLE_DATES constant at the top of
// buildWorkerTimelineModel in workerViewModel.ts — flip that to true (and
// invert the "is unaffected"/"does not affect" assertions below) to turn it
// back on.
describe('buildWorkerTimelineModel — company/region unavailable dates (currently off by design)', () => {
  it('a company-wide unavailable date has no effect — only the worker\'s own unavailableDates count', () => {
    const env: EnvConfig = {
      ...ENV,
      workerCompanyList: [{ id: 'co1', name: 'TechCorp', unavailableDates: [{ single: { days: ['2025-09-02'] } }] }],
    };
    const model = buildWorkerTimelineModel(env, SCHEDULE, DATES, '2025-09-01');
    const idx = DATES.indexOf('2025-09-02');
    const aliceRow = model.rows.find(r => r.workerId === 'w001')!;
    const bobRow = model.rows.find(r => r.workerId === 'w002')!;
    expect(aliceRow.dayCells[idx].kind).toBe('work'); // ot1 runs sep01-02, unaffected by co1's blackout
    expect(bobRow.dayCells[idx].kind).toBe('work');
  });

  it('a company-wide unavailable date does not add a row for a worker with no assignments and no personal unavailable dates', () => {
    const env: EnvConfig = {
      ...ENV,
      workerCompanyList: [{ id: 'co1', name: 'TechCorp', unavailableDates: [{ single: { days: ['2025-09-02'] } }] }],
      workerList: [...ENV.workerList, { id: 'w_idle', name: 'Idle', workerCompany: 'co1', unavailableDates: [] }],
    };
    const model = buildWorkerTimelineModel(env, SCHEDULE, DATES, '2025-09-01');
    expect(model.rows.find(r => r.workerId === 'w_idle')).toBeUndefined();
  });

  it('a region-wide unavailable date has no effect on a worker whose that-day task is in that region', () => {
    const env: EnvConfig = {
      ...ENV,
      regionList: [{ id: 'r1', name: 'Kansai', unavailableDates: [{ single: { days: ['2025-09-04'] } }] }],
    };
    const model = buildWorkerTimelineModel(env, SCHEDULE, DATES, '2025-09-01');
    const idx = DATES.indexOf('2025-09-04');
    // w001's ot2 (sep03-05) is fab1 → region r1
    const aliceRow = model.rows.find(r => r.workerId === 'w001')!;
    expect(aliceRow.dayCells[idx].kind).toBe('work');
  });
});

describe('buildWorkerTimelineModel trips', () => {
  const storedTrip = {
    _id: 'trip:w001:r1:2025-08-30', worker: 'w001', startDate: '2025-08-30', endDate: '2025-09-07',
    region: 'r1', planFlexibility: 'Fixed' as const,
  };

  it('has no flightStints field any more', () => {
    const model = buildWorkerTimelineModel(ENV, SCHEDULE, DATES, '2025-09-01');
    for (const row of model.rows) expect('flightStints' in row).toBe(false);
  });

  it('gives automatic (derived) trips when nothing is stored, grouped by worker', () => {
    const model = buildWorkerTimelineModel(ENV, SCHEDULE, DATES, '2025-09-01');
    const alice = model.rows.find(r => r.workerId === 'w001')!;
    const bob = model.rows.find(r => r.workerId === 'w002')!;
    const carol = model.rows.find(r => r.workerId === 'w003')!;
    expect(alice.trips.map(t => [t.worker, t.startDate, t.endDate, t.region, t.derived]))
      .toEqual([['w001', '2025-08-31', '2025-09-06', 'r1', true]]);
    expect(bob.trips.map(t => [t.worker, t.startDate, t.endDate, t.derived]))
      .toEqual([['w002', '2025-08-31', '2025-09-06', true]]);
    expect(alice.trips[0]._id.startsWith('auto:')).toBe(true);
    // a worker with no trips gets an empty array
    expect(carol.trips).toEqual([]);
  });

  it('returns stored trips (derived=false) and derived ones for uncovered workers', () => {
    const schedule: ScheduleData = { ...SCHEDULE, tripList: [storedTrip] };
    const model = buildWorkerTimelineModel(ENV, schedule, DATES, '2025-09-01');
    const alice = model.rows.find(r => r.workerId === 'w001')!;
    const bob = model.rows.find(r => r.workerId === 'w002')!;
    expect(alice.trips).toHaveLength(1);
    expect(alice.trips[0]).toMatchObject({ ...storedTrip, derived: false });
    expect(bob.trips).toHaveLength(1);
    expect(bob.trips[0].derived).toBe(true);
  });

  it('keeps a stored Flexible trip as derived=false', () => {
    const schedule: ScheduleData = {
      ...SCHEDULE,
      tripList: [{ ...storedTrip, _id: 'trip:w001:r1:flex', planFlexibility: 'Flexible' }],
    };
    const model = buildWorkerTimelineModel(ENV, schedule, DATES, '2025-09-01');
    const alice = model.rows.find(r => r.workerId === 'w001')!;
    expect(alice.trips.map(t => [t.planFlexibility, t.derived])).toEqual([['Flexible', false]]);
  });
});

describe('buildWorkerTimelineModel: bars cover only the worked days', () => {
  // January 2026: 05 is a Monday.
  const dates = ['05', '06', '07', '08', '09', '10', '11', '12'].map(d => `2026-01-${d}`);
  const row = (operationTask: string, worked: string[], hours?: number[]) => ({
    worker: 'w001', operationTask, startDate: `2026-01-${worked[0]}`, endDate: `2026-01-${worked[worked.length - 1]}`,
    planFlexibility: 'Flexible' as const,
    workDateList: worked.map((d, i) => ({ date: `2026-01-${d}`, hour: hours?.[i] ?? 8 })),
  });
  const bars = (assignmentList: ScheduleData['assignmentList']) => {
    const model = buildWorkerTimelineModel(ENV, { ...SCHEDULE, assignmentList }, dates, '2026-01-05');
    return model.rows.find(r => r.workerId === 'w001')!.segments
      .filter(s => s.kind === 'work')
      .map(s => `${s.assignmentIndex}:${dates[s.startIndex].slice(8)}-${dates[s.endIndex].slice(8)}`);
  };

  it('cuts the bar at a weekday without work', () => {
    expect(bars([row('ot1', ['05', '06', '09'])])).toEqual(['0:05-06', '0:09-09']);
  });

  it('stays joined over a weekend', () => {
    expect(bars([row('ot1', ['08', '09', '12'])])).toEqual(['0:08-12']);
  });

  it('shows another task inside the gap, whichever comes first in the file', () => {
    const a = row('ot1', ['05', '06', '09']);
    const b = row('ot2', ['07', '08']);
    expect(bars([a, b])).toEqual(['0:05-06', '1:07-08', '0:09-09']);
    expect(bars([b, a])).toEqual(['1:05-06', '0:07-08', '1:09-09']);
  });

  it('is cut when another task works on the weekend in between', () => {
    expect(bars([row('ot1', ['09', '12']), row('ot2', ['10'])])).toEqual(['0:09-09', '1:10-10', '0:12-12']);
  });

  it('does not count a day with zero hours', () => {
    expect(bars([row('ot1', ['05', '06', '07'], [8, 0, 8])])).toEqual(['0:05-05', '0:07-07']);
  });

  it('falls back to start..end when there are no work dates', () => {
    expect(bars([{ ...row('ot1', ['05', '07']), workDateList: [] }])).toEqual(['0:05-07']);
  });

  it('marks only the piece with the first and the last worked day as resizable there', () => {
    const model = buildWorkerTimelineModel(ENV, { ...SCHEDULE, assignmentList: [row('ot1', ['05', '07', '09'])] }, dates, '2026-01-05');
    const pieces = model.rows.find(r => r.workerId === 'w001')!.segments.filter(s => s.kind === 'work');
    expect(pieces.map(s => [s.canResizeStart, s.canResizeEnd])).toEqual([[true, false], [false, false], [false, true]]);
  });
});
