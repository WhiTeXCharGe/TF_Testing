/**
 * @jest-environment jsdom
 *
 * A task with a gap is drawn as several bars that still behave as one task.
 */
import { useEffect } from 'react';
import { render, screen, fireEvent, act } from '@testing-library/react';
import { AppProvider, useAppContext } from '../../context/AppContext';
import { WorkerViewGantt } from '../../components/GanttChart/WorkerViewGantt';
import { ScheduleData } from '../../types/schedule';
import { EnvConfig } from '../../types/envConfig';
import { generateDateRange } from '../../utils/dateUtils';

const ENV_CONFIG: EnvConfig = {
  workflowList: [], fabList: [], regionList: [], customerCompanyList: [], workerCompanyList: [],
  workerList: [{ id: 'w1', name: 'Worker One', unavailableDates: [] }],
  transiteDayMap: [],
};

const task = (operationTask: string, worked: string[]) => ({
  worker: 'w1', operationTask, startDate: `2026-01-${worked[0]}`, endDate: `2026-01-${worked[worked.length - 1]}`,
  workDateList: worked.map(d => ({ date: `2026-01-${d}`, hour: 8 })),
  planFlexibility: 'Flexible' as const, description: '',
});

const SCHEDULE: ScheduleData = {
  planRange: { startDate: '2026-01-01', endDate: '2026-01-31' },
  workflowTaskList: [{
    id: 'wt1', workflow: 'wf1',
    phaseTaskList: [{
      id: 'pt1', phase: 'ph1', startDate: '2026-01-01', endDate: '2026-01-31',
      operationTaskList: [
        { id: 'ot1', operation: 'op1', workloadHours: 10, colorCode: 'FF0000' },
        { id: 'ot2', operation: 'op1', workloadHours: 10, colorCode: '00FF00' },
      ],
    }],
  }],
  // 05 Jan 2026 is a Monday. ot1 has a gap on 07-08, where ot2 works.
  assignmentList: [task('ot1', ['05', '06', '09', '12']), task('ot2', ['07', '08'])],
};

const DATES = generateDateRange('2026-01-01', '2026-01-31');
const CELL = 22;

let latest: ReturnType<typeof useAppContext> | null = null;

function Harness() {
  const ctx = useAppContext();
  latest = ctx;
  const { state, dispatch } = ctx;
  useEffect(() => {
    dispatch({ type: 'LOAD_FILES', payload: { schedule: SCHEDULE, envConfig: ENV_CONFIG, envPath: 'e.yaml', schedulePath: 's.yaml' } });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  if (!state.schedule) return null;
  return <WorkerViewGantt dates={DATES} />;
}

const bars = (index: number) => {
  const all = screen.getAllByTestId('assignment-bar')
    .sort((a, b) => Number(a.dataset.startIndex) - Number(b.dataset.startIndex));
  // ot1 is the first and the last bar, ot2 the one in its gap
  return index === 0 ? [all[0], all[2]] : [all[1]];
};
const handle = (bar: HTMLElement, side: 'start' | 'end') => bar.querySelector(`[data-handle="${side}"]`) as HTMLElement | null;
const days = () => latest!.state.schedule!.assignmentList[0].workDateList.map(w => w.date.slice(8)).join(',');
const range = () => {
  const a = latest!.state.schedule!.assignmentList[0];
  return `${a.startDate.slice(8)}-${a.endDate.slice(8)}`;
};
const drag = (from: HTMLElement, dayCount: number, release = true) => {
  fireEvent.mouseDown(from, { clientX: 100, clientY: 20 });
  act(() => { fireEvent.mouseMove(window, { clientX: 100 + dayCount * CELL, clientY: 20 }); });
  if (release) act(() => { fireEvent.mouseUp(window); });
};

const setup = () => render(<AppProvider><Harness /></AppProvider>);

describe('WorkerViewGantt: a task drawn in pieces', () => {
  it('can be resized only at its very first and very last end', () => {
    setup();
    const [first, last] = bars(0);
    expect([!!handle(first, 'start'), !!handle(first, 'end')]).toEqual([true, false]);
    expect([!!handle(last, 'start'), !!handle(last, 'end')]).toEqual([false, true]);
    expect([!!handle(bars(1)[0], 'start'), !!handle(bars(1)[0], 'end')]).toEqual([true, true]);
  });

  it('moves as one task when any piece is dragged', () => {
    setup();
    drag(bars(0)[1], 7);
    expect(days()).toBe('12,13,16,19');
    expect(range()).toBe('12-19');
  });

  it('stops at the edge of the view as a whole task, whichever piece is dragged', () => {
    setup();
    drag(bars(0)[0], 25);
    expect(days()).toBe('24,25,28,31');
    expect(range()).toBe('24-31');
    drag(bars(0)[1], -30);
    expect(days()).toBe('01,02,05,08');
    expect(range()).toBe('01-08');
  });

  it('previews every piece while moving', () => {
    setup();
    drag(bars(0)[1], 7, false);
    expect(screen.getAllByTestId('drag-preview').map(e => e.style.left).sort()).toEqual([`${11 * CELL}px`, `${15 * CELL}px`].sort());
    act(() => { fireEvent.mouseUp(window); });
  });

  it('keeps the gap when the end is extended', () => {
    setup();
    drag(handle(bars(0)[1], 'end')!, 2);
    expect(days()).toBe('05,06,09,12,13,14');
    expect(range()).toBe('05-14');
  });

  it('ends on the last worked day when the end is shortened', () => {
    setup();
    drag(handle(bars(0)[1], 'end')!, -2);
    expect(days()).toBe('05,06,09');
    expect(range()).toBe('05-09');
  });

  it('keeps the gap when the start is extended', () => {
    setup();
    drag(handle(bars(0)[0], 'start')!, -3);
    expect(days()).toBe('02,05,06,09,12');
    expect(range()).toBe('02-12');
  });
});
