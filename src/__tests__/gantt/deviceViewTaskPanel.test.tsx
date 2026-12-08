/** @jest-environment jsdom */
import { useEffect } from 'react';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DeviceViewGantt } from '../../components/GanttChart/DeviceViewGantt';
import { AppProvider, useAppContext } from '../../context/AppContext';
import { EnvConfig } from '../../types/envConfig';
import { ScheduleData } from '../../types/schedule';

const envConfig: EnvConfig = {
  workflowList: [],
  fabList: [],
  regionList: [],
  customerCompanyList: [],
  workerCompanyList: [],
  workerList: [{ id: 'w1', name: 'Worker', unavailableDates: [] }],
  transiteDayMap: [],
};

const schedule: ScheduleData = {
  planRange: { startDate: '2025-09-01', endDate: '2025-09-07' },
  workflowTaskList: [
    {
      id: 'module1', name: 'Module 1', workflow: 'wf1',
      phaseTaskList: [
        {
          id: 'phase1', name: 'P1', phase: 'p1', startDate: '2025-09-01', endDate: '2025-09-07',
          operationTaskList: [{ id: 'task1', name: 'Mech', operation: 'op1', workloadHours: 10, minWorkerNum: 2, maxWorkerNum: 5 }],
        },
        {
          id: 'phase2', name: 'P2', phase: 'p2', startDate: '2025-09-01', endDate: '2025-09-07',
          operationTaskList: [{ id: 'task2', name: 'Mech', operation: 'op2', workloadHours: 20, minWorkerNum: 4, maxWorkerNum: 8 }],
        },
      ],
    },
    {
      id: 'module2', name: 'Module 2', workflow: 'wf1',
      phaseTaskList: [{
        id: 'phase1', name: 'P1', phase: 'p1', startDate: '2025-09-01', endDate: '2025-09-07',
        operationTaskList: [{ id: 'task3', name: 'Mech', operation: 'op1', workloadHours: 30, minWorkerNum: 1, maxWorkerNum: 9 }],
      }],
    },
  ],
  assignmentList: [
    { worker: 'w1', operationTask: 'task1', startDate: '2025-09-01', endDate: '2025-09-01', planFlexibility: 'Flexible', workDateList: [] },
    { worker: 'w1', operationTask: 'task2', startDate: '2025-09-03', endDate: '2025-09-03', planFlexibility: 'Flexible', workDateList: [] },
    { worker: 'w1', operationTask: 'task3', startDate: '2025-09-05', endDate: '2025-09-05', planFlexibility: 'Flexible', workDateList: [] },
  ],
};

function Harness() {
  const { state, dispatch } = useAppContext();
  useEffect(() => {
    dispatch({ type: 'LOAD_FILES', payload: { schedule, envConfig, envPath: 'env.yaml', schedulePath: 'schedule.yaml' } });
  }, [dispatch]);
  return (
    <>
      <DeviceViewGantt dates={['2025-09-01', '2025-09-03', '2025-09-05', '2025-09-07']} />
      <output data-testid="schedule">{JSON.stringify(state.schedule)}</output>
    </>
  );
}

it('keeps task worker limits and workload independent when switching phases and modules', async () => {
  const user = userEvent.setup();
  render(<AppProvider><Harness /></AppProvider>);

  await user.click(screen.getByTitle('Module 1'));
  await user.click(screen.getByTitle('Module 2'));
  await user.click(screen.getByTitle(/Mech\s+2025-09-01 〜 2025-09-01/));

  let inputs = screen.getAllByRole('spinbutton');
  await user.clear(inputs[0]);
  await user.type(inputs[0], '3');
  await user.clear(inputs[1]);
  await user.type(inputs[1], '6');
  await user.clear(inputs[2]);
  await user.type(inputs[2], '11');

  await user.click(screen.getByTitle(/Mech\s+2025-09-03 〜 2025-09-03/));
  inputs = screen.getAllByRole('spinbutton');
  expect(inputs.map(input => (input as HTMLInputElement).value)).toEqual(['4', '8', '20']);

  await user.click(screen.getByTitle(/Mech\s+2025-09-05 〜 2025-09-05/));
  inputs = screen.getAllByRole('spinbutton');
  expect(inputs.map(input => (input as HTMLInputElement).value)).toEqual(['1', '9', '30']);

  await user.click(screen.getByTitle(/Mech\s+2025-09-01 〜 2025-09-01/));
  inputs = screen.getAllByRole('spinbutton');
  expect(inputs.map(input => (input as HTMLInputElement).value)).toEqual(['3', '6', '11']);

  const saved = JSON.parse(screen.getByTestId('schedule').textContent!) as ScheduleData;
  expect(saved.workflowTaskList[0].phaseTaskList[0].operationTaskList[0]).toMatchObject({
    minWorkerNum: 3, maxWorkerNum: 6, workloadHours: 11,
  });
  expect(saved.workflowTaskList[0].phaseTaskList[1].operationTaskList[0]).toMatchObject({
    minWorkerNum: 4, maxWorkerNum: 8, workloadHours: 20,
  });
  expect(saved.workflowTaskList[1].phaseTaskList[0].operationTaskList[0]).toMatchObject({
    minWorkerNum: 1, maxWorkerNum: 9, workloadHours: 30,
  });
});