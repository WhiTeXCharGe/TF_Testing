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
