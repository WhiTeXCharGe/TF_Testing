import { describe, it, expect } from 'vitest';
import express from 'express';
import request from 'supertest';
import { constraintsRouter } from './constraints.js';

const app = express();
app.use(express.json());
app.use('/api', constraintsRouter);

const envConfig = {
  workflowList: [], fabList: [], regionList: [], customerCompanyList: [],
  workerCompanyList: [], workerList: [{ id: 'w1', unavailableDates: [] }], transiteDayMap: [],
};

const schedule = (workflowTaskList: unknown[]) => ({
  planRange: { startDate: '2026-01-01', endDate: '2026-01-31' },
  workflowTaskList,
  assignmentList: [],
});

describe('POST /api/check-constraints', () => {
  // misc_task_list entries no longer carry a workflow — the request must
  // not be rejected for lacking one ("制約チェックエラー: Invalid request").
  it('accepts a misc task with no workflow', async () => {
    const res = await request(app)
      .post('/api/check-constraints')
      .send({ envConfig, schedule: schedule([{ id: 'misc_1', name: 'VISA', region: 'r1', phaseTaskList: [] }]) });
    expect(res.status).toBe(200);
    expect(res.body.violations).toEqual(expect.any(Array));
  });

  it('still accepts a regular task with a workflow', async () => {
    const res = await request(app)
      .post('/api/check-constraints')
      .send({ envConfig, schedule: schedule([{ id: 'wt1', workflow: 'wf1', phaseTaskList: [] }]) });
    expect(res.status).toBe(200);
  });

  it('accepts a tripList (extra trip fields allowed) and counts it for the stay limit', async () => {
    const env = {
      ...envConfig,
      regionList: [{ id: 'r1', maxStayOn: 10 }],
      workerList: [{ id: 'w1', name: 'Alice', unavailableDates: [] }],
    };
    const res = await request(app)
      .post('/api/check-constraints')
      .send({
        envConfig: env,
        schedule: {
          ...schedule([]),
          tripList: [{ _id: 'auto:w1:r1:2026-09-01', worker: 'w1', startDate: '2026-09-01', endDate: '2026-09-11', region: 'r1', planFlexibility: 'Flexible' }],
        },
      });
    expect(res.status).toBe(200);
    expect(res.body.violations).toHaveLength(1);
    expect(res.body.violations[0].message).toContain('滞在=11日');
  });

  it('rejects a malformed trip', async () => {
    const res = await request(app)
      .post('/api/check-constraints')
      .send({ envConfig, schedule: { ...schedule([]), tripList: [{ worker: 'w1' }] } });
    expect(res.status).toBe(400);
  });

  it.each([
    ['garbage endDate', { startDate: '2026-09-01', endDate: 'garbage' }],
    ['garbage startDate', { startDate: 'garbage', endDate: '2026-09-11' }],
    ['slash dates', { startDate: '2026/09/01', endDate: '2026/09/11' }],
  ])('rejects a trip with a malformed date (%s) with 400 and does not hang', async (_n, dates) => {
    const res = await request(app)
      .post('/api/check-constraints')
      .send({ envConfig, schedule: { ...schedule([]), tripList: [{ worker: 'w1', region: 'r1', ...dates }] } });
    expect(res.status).toBe(400);
  }, 5000);

  it('still rejects a structurally invalid body', async () => {
    const res = await request(app).post('/api/check-constraints').send({ envConfig });
    expect(res.status).toBe(400);
  });
});

describe('task worker count', () => {
  // The same operation id in two workflows, with different limits.
  const workflow = (id: string, max: number) => ({
    id, phaseList: [{ id: 'p1', operationList: [{ id: 'op1', minWorkerNum: 1, maxWorkerNum: max }] }],
  });
  const env = { ...envConfig, workflowList: [workflow('wf1', 1), workflow('wf2', 5)] };

  const messages = async (task: Record<string, unknown>, workflowId = 'wf1') => {
    const body = {
      ...schedule([{
        id: 'm1', workflow: workflowId,
        phaseTaskList: [{
          id: 'pt1', phase: 'p1', startDate: '2026-01-01', endDate: '2026-01-31',
          operationTaskList: [{ id: 'ot1', operation: 'op1', workloadHours: 0, ...task }],
        }],
      }]),
      assignmentList: ['w1', 'w2'].map(worker => ({
        worker, operationTask: 'ot1', startDate: '2026-01-05', endDate: '2026-01-05',
        workDateList: [{ date: '2026-01-05', hour: 8 }],
      })),
    };
    const res = await request(app).post('/api/check-constraints').send({ envConfig: env, schedule: body });
    return res.body.violations
      .filter((v: { type: string }) => v.type === 'TASK_WORKER_COUNT')
      .map((v: { message: string }) => v.message);
  };

  it("uses the operation of the task's own workflow", async () => {
    expect(await messages({}, 'wf1')).toHaveLength(1);
    expect(await messages({}, 'wf2')).toEqual([]);
  });

  it("uses the task's own limits first", async () => {
    expect(await messages({ maxWorkerNum: 2 })).toEqual([]);
    expect(await messages({ minWorkerNum: 3, maxWorkerNum: 4 })).toEqual([expect.stringContaining('min=3')]);
  });

  it('does not treat the recommended range as a limit', async () => {
    expect(await messages({ recommendsWorkerMax: 1 }, 'wf2')).toEqual([]);
  });
});
