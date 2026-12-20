/**
 * @jest-environment jsdom
 */
import { render, act } from '@testing-library/react';
import { AppProvider, useAppContext } from '../../context/AppContext';
import { useBackendConstraintCheck } from '../../hooks/useBackendConstraintCheck';
import { ScheduleData, Trip } from '../../types/schedule';
import { EnvConfig } from '../../types/envConfig';

const ENV_CONFIG: EnvConfig = {
  workflowList: [],
  fabList: [{ id: 'f1', region: 'r1' }],
  regionList: [{ id: 'r1', stayOffInterval: 0 }],
  customerCompanyList: [],
  workerCompanyList: [],
  workerList: [{ id: 'w1', unavailableDates: [] }],
  transiteDayMap: [],
} as unknown as EnvConfig;

const STORED_TRIP: Trip = {
  _id: 'trip:stored1', worker: 'w1', startDate: '2026-03-01', endDate: '2026-03-08', region: 'r1', planFlexibility: 'Fixed',
} as Trip;

// w1 works 2026-09-02..09-03 in region r1 -> derived (automatic) trip 09-01..09-04
const SCHEDULE: ScheduleData = {
  planRange: { startDate: '2026-01-01', endDate: '2026-12-31' },
  workflowTaskList: [{
    id: 't1', workflow: 'wf', fab: 'f1',
    phaseTaskList: [{
      id: 'p1', phase: 'ph', startDate: '2026-09-01', endDate: '2026-09-30',
      operationTaskList: [{ id: 'o1', operation: 'op', workloadHours: 16 }],
    }],
  }],
  assignmentList: [{
    worker: 'w1', operationTask: 'o1', startDate: '2026-09-02', endDate: '2026-09-03', planFlexibility: 'Flexible',
    workDateList: [{ date: '2026-09-02', hour: 8 }, { date: '2026-09-03', hour: 8 }],
  }],
  tripList: [STORED_TRIP],
} as unknown as ScheduleData;

function Harness() {
  const { dispatch } = useAppContext();
  const { runCheck } = useBackendConstraintCheck();
  return (
    <>
      <button
        data-testid="load"
        onClick={() => dispatch({ type: 'LOAD_FILES', payload: { schedule: SCHEDULE, envConfig: ENV_CONFIG, envPath: 'E.yaml', schedulePath: 'S.yaml' } })}
      />
      <button data-testid="run" onClick={() => { void runCheck(); }} />
    </>
  );
}

const fetchMock = jest.fn();

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockResolvedValue({
    ok: true,
    json: async () => ({ violations: [], checkedAt: '2026-10-23T00:00:00.000Z' }),
  });
  (globalThis as unknown as { fetch: unknown }).fetch = fetchMock;
});

describe('useBackendConstraintCheck request body', () => {
  it('sends the effective trips (stored + automatic) as schedule.tripList', async () => {
    const { getByTestId } = render(<AppProvider><Harness /></AppProvider>);
    await act(async () => { getByTestId('load').click(); });
    await act(async () => { getByTestId('run').click(); });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/check-constraints');
    const body = JSON.parse(init.body);

    const trips = body.schedule.tripList as Trip[];
    expect(trips.map(t => [t.worker, t.region, t.startDate, t.endDate])).toEqual([
      ['w1', 'r1', '2026-03-01', '2026-03-08'], // stored
      ['w1', 'r1', '2026-09-01', '2026-09-04'], // derived from the worked days
    ]);
    expect(trips[0]!._id).toBe('trip:stored1');
    expect(trips[1]!._id).toMatch(/^auto:/);

    // the rest of the schedule and the env config go through unchanged
    expect(body.schedule.assignmentList).toHaveLength(1);
    expect(body.schedule.assignmentList[0]).toMatchObject({ worker: 'w1', operationTask: 'o1' });
    expect(body.schedule.planRange).toEqual(SCHEDULE.planRange);
    expect(body.envConfig.regionList).toEqual(ENV_CONFIG.regionList);
  });

  it('sends an empty tripList (not undefined) when there are no trips', async () => {
    const Empty = () => {
      const { dispatch } = useAppContext();
      const { runCheck } = useBackendConstraintCheck();
      return (
        <>
          <button
            data-testid="load"
            onClick={() => dispatch({
              type: 'LOAD_FILES',
              payload: { schedule: { ...SCHEDULE, assignmentList: [], tripList: undefined } as ScheduleData, envConfig: ENV_CONFIG, envPath: 'E.yaml', schedulePath: 'S.yaml' },
            })}
          />
          <button data-testid="run" onClick={() => { void runCheck(); }} />
        </>
      );
    };
    const { getByTestId } = render(<AppProvider><Empty /></AppProvider>);
    await act(async () => { getByTestId('load').click(); });
    await act(async () => { getByTestId('run').click(); });

    const body = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(body.schedule.tripList).toEqual([]);
  });
});
