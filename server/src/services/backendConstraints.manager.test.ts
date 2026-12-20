import { describe, it, expect } from 'vitest';
import { checkResponsibleWorker } from './backendConstraints.js';
import type { Assignment, EnvConfig, ScheduleData } from '../types.js';

// 作業責任者: every day on which a phase of a module has planned work needs a
// manager among the workers of that phase that day (same rule as Timefold's
// "phase-manager-every-day"). Fixed rows count as managers, but a day with
// Fixed work only is not checked.

const env = {
  workflowList: [], fabList: [], regionList: [], customerCompanyList: [],
  workerCompanyList: [], transiteDayMap: [],
  workerList: [
    { id: 'mgr', isManager: true, unavailableDates: [] },
    { id: 'mgr2', isManager: true, unavailableDates: [] },
    { id: 'w1', unavailableDates: [] },
    { id: 'w2', unavailableDates: [] },
  ],
} as unknown as EnvConfig;

const ops = (...ids: string[]) => ids.map(id => ({ id, name: id, operation: 'op', workloadHours: 8 }));

// wt1: phases p1 (op1a, op1b) and p2 (op2); wt2: phase p1 (op3); misc: no phases.
const workflowTaskList = [
  {
    id: 'wt1', name: 'wt1', workflow: 'wf', phaseTaskList: [
      { id: 'p1', name: 'p1', phase: 'ph', startDate: '2026-03-01', endDate: '2026-03-31', operationTaskList: ops('op1a', 'op1b') },
      { id: 'p2', name: 'p2', phase: 'ph', startDate: '2026-03-01', endDate: '2026-03-31', operationTaskList: ops('op2') },
    ],
  },
  {
    id: 'wt2', name: 'wt2', workflow: 'wf', phaseTaskList: [
      { id: 'p1', name: 'p1', phase: 'ph', startDate: '2026-03-01', endDate: '2026-03-31', operationTaskList: ops('op3') },
    ],
  },
  { id: 'misc1', name: 'misc', region: 'r1', phaseTaskList: [] },
] as unknown as ScheduleData['workflowTaskList'];

function work(worker: string, operationTask: string, days: Array<string | [string, number]>, planFlexibility = 'Flexible'): Assignment {
  const list = days.map(d => (typeof d === 'string' ? { date: d, hour: 8 } : { date: d[0], hour: d[1] }));
  const dates = list.map(d => d.date).sort();
  return { worker, operationTask, startDate: dates[0], endDate: dates[dates.length - 1], workDateList: list, planFlexibility };
}

const schedule = (assignmentList: Assignment[]): ScheduleData => ({
  planRange: { startDate: '2026-03-01', endDate: '2026-03-31' },
  workflowTaskList,
  assignmentList,
});

const check = (assignmentList: Assignment[], e: EnvConfig = env) => checkResponsibleWorker(e, schedule(assignmentList));

describe('checkResponsibleWorker (one manager per phase per day)', () => {
  it('passes when a manager works every day the phase has work', () => {
    expect(check([
      work('mgr', 'op1a', ['2026-03-02', '2026-03-03']),
      work('w1', 'op1a', ['2026-03-02', '2026-03-03']),
    ])).toEqual([]);
  });

  it('flags a day without a manager even if the manager works another day of the phase', () => {
    const v = check([
      work('mgr', 'op1a', ['2026-03-02']),
      work('w1', 'op1a', ['2026-03-02', '2026-03-03']),
    ]);
    expect(v).toHaveLength(1);
    expect(v[0].type).toBe('RESPONSIBLE_WORKER');
    expect(v[0].severity).toBe('error');
    expect(v[0].date).toBe('2026-03-03');
    expect(v[0].message).toContain('2026-03-03');
  });

  it('counts a manager on another operation task of the same phase', () => {
    expect(check([
      work('mgr', 'op1a', ['2026-03-02']),
      work('w1', 'op1b', ['2026-03-02']),
    ])).toEqual([]);
  });

  it('does not count a manager working in another phase or module the same day', () => {
    const v = check([
      work('mgr', 'op2', ['2026-03-02']),   // other phase of wt1
      work('mgr2', 'op3', ['2026-03-02']),  // same phase id in another module
      work('w1', 'op1a', ['2026-03-02']),
    ]);
    expect(v).toHaveLength(1);
    expect(v[0].date).toBe('2026-03-02');
    expect(v[0].assignmentIndices).toEqual([2]);
  });

  it('reports each day of a phase and gives all days the same indices', () => {
    const v = check([
      work('w1', 'op1a', ['2026-03-02', '2026-03-03', '2026-03-04']),
      work('mgr', 'op1a', ['2026-03-03']),
    ]);
    expect(v.map(x => x.date)).toEqual(['2026-03-02', '2026-03-04']);
    expect(new Set(v.map(x => x.assignmentIndices.join(','))).size).toBe(1);
    expect(v[0].assignmentIndices).toEqual([0]);
  });

  it('ignores days with 0 hours', () => {
    expect(check([
      work('mgr', 'op1a', ['2026-03-02']),
      work('w1', 'op1a', ['2026-03-02', ['2026-03-03', 0]]),
    ])).toEqual([]);
  });

  it('does not check a day with only Fixed work', () => {
    expect(check([work('w1', 'op1a', ['2026-03-02'], 'Fixed')])).toEqual([]);
  });

  it('a Fixed manager covers a Flexible worker, a Fixed non-manager does not', () => {
    expect(check([
      work('mgr', 'op1a', ['2026-03-02'], 'Fixed'),
      work('w1', 'op1a', ['2026-03-02']),
    ])).toEqual([]);
    const v = check([
      work('w2', 'op1a', ['2026-03-02'], 'Fixed'),
      work('w1', 'op1a', ['2026-03-02']),
    ]);
    expect(v).toHaveLength(1);
    expect(v[0].assignmentIndices).toEqual([0, 1]);
  });

  it('ignores misc tasks (no phase)', () => {
    expect(check([work('w1', 'misc1', ['2026-03-02'])])).toEqual([]);
  });

  it('checks nothing when the environment has no manager', () => {
    const noMgr = { ...env, workerList: env.workerList.map(w => ({ ...w, isManager: false })) } as EnvConfig;
    expect(check([work('w1', 'op1a', ['2026-03-02'])], noMgr)).toEqual([]);
  });
});
