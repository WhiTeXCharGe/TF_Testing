/**
 * @jest-environment jsdom
 *
 * Per-task min/max worker numbers: Schedule.yaml keeps `min_worker_num` /
 * `max_worker_num` on an operation task only when they differ from the
 * EnvConfig operation, which is what the Timefold solver reads
 * (ScheduleParser.java: task value first, EnvConfig as the default).
 */
import * as yaml from 'js-yaml';
import { parseScheduleYaml, stringifyScheduleYaml } from '../../services/yamlService';
import { overwriteSaveFiles } from '../../services/fileService';
import { sendToScheduler } from '../../services/handoffService';
import { buildModuleViewModel } from '../../components/GanttChart/moduleViewModel';
import { buildWorkflowTask } from '../../components/Dialogs/NewScheduleDialog';
import { reducer } from '../../context/reducer';
import { captureUndoEntry, buildRevertAction } from '../../context/undoEntries';
import { AppState, ActionType } from '../../types/appState';
import { EnvConfig, Workflow } from '../../types/envConfig';
import { OperationTask, ScheduleData } from '../../types/schedule';

const workflow = (id: string, min: number, max: number): Workflow => ({
  id,
  name: id,
  phaseList: [{
    id: 'p1',
    name: 'P1',
    operationList: [{ id: 'op1', name: 'Mech', workHours: [8], minWorkerNum: min, maxWorkerNum: max }],
  }],
});

// The same operation id in two workflows, with different limits.
const ENV: EnvConfig = {
  workflowList: [workflow('wf1', 1, 3), workflow('wf2', 2, 6)],
  fabList: [], regionList: [], customerCompanyList: [], workerCompanyList: [],
  workerList: [], transiteDayMap: [],
};

function scheduleWith(task: Partial<OperationTask>, workflowId = 'wf1'): ScheduleData {
  return {
    planRange: { startDate: '2025-09-01', endDate: '2025-09-30' },
    workflowTaskList: [{
      id: 'm1', workflow: workflowId,
      phaseTaskList: [{
        id: 'pt1', phase: 'p1', startDate: '2025-09-01', endDate: '2025-09-30',
        operationTaskList: [{ id: 'ot1', operation: 'op1', workloadHours: 80, ...task }],
      }],
    }],
    assignmentList: [],
  };
}

function writtenTask(text: string): Record<string, unknown> {
  const doc = yaml.load(text) as any;
  return doc.schedule.workflow_task_list[0].phase_task_list[0].operation_task_list[0];
}

const firstTask = (s: ScheduleData) => s.workflowTaskList[0].phaseTaskList[0].operationTaskList[0];

describe('Schedule.yaml per-task worker limits', () => {
  it('reads min_worker_num / max_worker_num from an operation task', () => {
    const text = stringifyScheduleYaml(scheduleWith({}))
      .replace('workload_hours: 80', 'workload_hours: 80\n        min_worker_num: 2\n        max_worker_num: 5');
    expect(firstTask(parseScheduleYaml(text))).toMatchObject({ minWorkerNum: 2, maxWorkerNum: 5 });
  });

  it('writes values that differ from the EnvConfig operation', () => {
    const task = writtenTask(stringifyScheduleYaml(scheduleWith({ minWorkerNum: 2, maxWorkerNum: 5 }), ENV));
    expect(task.min_worker_num).toBe(2);
    expect(task.max_worker_num).toBe(5);
  });

  it('leaves out values equal to the EnvConfig operation', () => {
    const task = writtenTask(stringifyScheduleYaml(scheduleWith({ minWorkerNum: 1, maxWorkerNum: 5 }), ENV));
    expect(task).not.toHaveProperty('min_worker_num');
    expect(task.max_worker_num).toBe(5);
  });

  it("compares against the operation of the task's own workflow", () => {
    const task = writtenTask(stringifyScheduleYaml(scheduleWith({ minWorkerNum: 2, maxWorkerNum: 3 }, 'wf2'), ENV));
    expect(task).not.toHaveProperty('min_worker_num');
    expect(task.max_worker_num).toBe(3);
  });

  it('writes nothing for a task without its own limits', () => {
    const task = writtenTask(stringifyScheduleYaml(scheduleWith({}), ENV));
    expect(task).not.toHaveProperty('min_worker_num');
    expect(task).not.toHaveProperty('max_worker_num');
    expect(task).not.toHaveProperty('recommends_worker_min');
  });

  it('keeps recommends_worker_min / max through a save', () => {
    const text = stringifyScheduleYaml(scheduleWith({ recommendsWorkerMin: 1, recommendsWorkerMax: 2 }), ENV);
    expect(writtenTask(text)).toMatchObject({ recommends_worker_min: 1, recommends_worker_max: 2 });
    expect(firstTask(parseScheduleYaml(text))).toMatchObject({ recommendsWorkerMin: 1, recommendsWorkerMax: 2 });
  });
});

describe('save and send paths', () => {
  const edited = scheduleWith({ minWorkerNum: 1, maxWorkerNum: 5 });

  afterEach(() => {
    delete (window as any).electronAPI;
    jest.restoreAllMocks();
  });

  it('overwrite save writes the changed limit and not the default one', async () => {
    const written: Record<string, string> = {};
    (window as any).electronAPI = { writeTextFile: async (p: string, c: string) => { written[p] = c; } };

    await overwriteSaveFiles(ENV, edited, 'env.yaml', 'schedule.yaml');

    const task = writtenTask(written['schedule.yaml']);
    expect(task.max_worker_num).toBe(5);
    expect(task).not.toHaveProperty('min_worker_num');
  });

  it('send to scheduler carries the changed limit', async () => {
    let body: { scheduleYaml: string } | undefined;
    (window as any).electronAPI = undefined;
    globalThis.fetch = jest.fn(async (_url: unknown, init: any) => {
      body = JSON.parse(init.body);
      return { ok: true, json: async () => ({ ok: true, url: 'http://scheduler' }) };
    }) as unknown as typeof fetch;

    await sendToScheduler(ENV, edited);

    const task = writtenTask(body!.scheduleYaml);
    expect(task.max_worker_num).toBe(5);
    expect(task).not.toHaveProperty('min_worker_num');
  });
});

describe('module view limits', () => {
  const shown = (task: Partial<OperationTask>, workflowId = 'wf1') => {
    const t = buildModuleViewModel(ENV, scheduleWith(task, workflowId), []).modules[0].phases[0].tasks[0];
    return [t.minWorker, t.maxWorker];
  };

  it("falls back to the operation of the task's own workflow", () => {
    expect(shown({}, 'wf1')).toEqual([1, 3]);
    expect(shown({}, 'wf2')).toEqual([2, 6]);
  });

  it("uses the task's own limits first", () => {
    expect(shown({ minWorkerNum: 2, maxWorkerNum: 5 })).toEqual([2, 5]);
  });

  it('never shows a max below the min (the solver raises it the same way)', () => {
    expect(shown({ minWorkerNum: 4 })).toEqual([4, 4]);
  });

  it('does not show the recommended range as the limits', () => {
    expect(shown({ recommendsWorkerMin: 2, recommendsWorkerMax: 2 })).toEqual([1, 3]);
  });
});

describe('new tasks', () => {
  it('stores the dialog min/max as the task limits', () => {
    const wt = buildWorkflowTask(
      { key: 'k', name: 'M', workflowId: 'wf1', fabId: '', startDate: '2025-09-01', phaseEndDates: [], opEntries: [[{ minWorker: 2, maxWorker: 4, workloadHours: 8 }]] } as any,
      ENV.workflowList[0],
    );
    expect(wt.phaseTaskList[0].operationTaskList[0]).toMatchObject({ minWorkerNum: 2, maxWorkerNum: 4 });
  });
});

describe('undo of a first-time limit edit', () => {
  it('removes the limit again even after the action travels as JSON (live session)', () => {
    const before = { schedule: scheduleWith({}), envConfig: ENV } as unknown as AppState;
    const payload = { workflowTaskId: 'm1', phaseTaskId: 'pt1', operationTaskId: 'ot1', updates: { maxWorkerNum: 5 } };
    const entry = captureUndoEntry('UPDATE_OPERATION_TASK', payload, before)!;
    const after = reducer(before, { type: 'UPDATE_OPERATION_TASK', payload } as ActionType);

    const sent = JSON.parse(JSON.stringify(buildRevertAction(entry, after, 'undo'))) as ActionType;
    const reverted = reducer(after, sent);

    expect(firstTask(reverted.schedule!)).not.toHaveProperty('maxWorkerNum');
  });
});
