/**
 * @jest-environment jsdom
 *
 * TripBar draws one trip (stored Fixed / stored Flexible / automatic) as the
 * thin FI -> FO bar at the bottom of a worker row.
 */
import { render, screen, fireEvent } from '@testing-library/react';
import { TripBar } from '../../components/GanttChart/WorkerTimelineGrid';
import type { TripView } from '../../components/GanttChart/workerViewModel';
import { generateDateRange } from '../../utils/dateUtils';
import { UI } from '../../config/uiText';

const DATES = generateDateRange('2026-01-05', '2026-01-15'); // 11 days
const COLOR = '#4FC3F7';

const trip = (over: Partial<TripView> = {}): TripView => ({
  _id: 'trip:w1:r1:2026-01-07',
  worker: 'w1',
  startDate: '2026-01-07',
  endDate: '2026-01-10',
  region: 'r1',
  planFlexibility: 'Fixed',
  derived: false,
  ...over,
});

const renderBar = (t: TripView, dates = DATES) =>
  render(<TripBar trip={t} dates={dates} color={COLOR} regionName="Kansai" />);

const px = (v: string) => parseFloat(v);
const barOf = (c: HTMLElement) => c.firstElementChild as HTMLElement;

describe('TripBar look', () => {
  it('Fixed: solid colour, opacity 1, 2px darker solid border, FI and FO in rectangles', () => {
    renderBar(trip());
    const bar = screen.getByTestId('trip-bar');
    const fill = screen.getByTestId('trip-bar-fill');
    expect(bar.getAttribute('data-flex')).toBe('fixed');
    expect(bar.getAttribute('data-trip-id')).toBe('trip:w1:r1:2026-01-07');
    expect(fill.style.opacity).toBe('1');
    expect(fill.style.borderWidth).toBe('2px');
    expect(fill.style.borderStyle).toBe('solid');
    expect(fill.style.borderColor).not.toBe('');
    expect(fill.style.borderColor).not.toBe(fill.style.backgroundColor);
    expect(bar.style.pointerEvents).toBe('auto');
    expect(bar.textContent).not.toContain('🔒');
    for (const id of ['trip-label-fi', 'trip-label-fo']) {
      expect(screen.getByTestId(id).getAttribute('data-shape')).toBe('rect');
      expect(screen.getByTestId(id).style.borderRadius).toBe('0');
      expect(screen.getByTestId(id).style.borderStyle).toBe('solid');
    }
  });

  it('Flexible (stored): opacity 0.55, 2px dashed border in the region colour, FI and FO in circles', () => {
    renderBar(trip({ planFlexibility: 'Flexible' }));
    const bar = screen.getByTestId('trip-bar');
    const fill = screen.getByTestId('trip-bar-fill');
    expect(bar.getAttribute('data-flex')).toBe('flexible');
    expect(fill.style.opacity).toBe('0.55');
    expect(fill.style.borderWidth).toBe('2px');
    expect(fill.style.borderStyle).toBe('dashed');
    expect(fill.style.borderColor).toBe(COLOR.toLowerCase());
    for (const id of ['trip-label-fi', 'trip-label-fo']) {
      expect(screen.getByTestId(id).getAttribute('data-shape')).toBe('circle');
      expect(screen.getByTestId(id).style.borderRadius).toBe('50%');
      expect(screen.getByTestId(id).style.width).toBe(screen.getByTestId(id).style.height);
    }
  });

  it('automatic (derived): opacity 0.35, dashed border', () => {
    renderBar(trip({ _id: 'auto:w1:r1:2026-01-07', planFlexibility: 'Flexible', derived: true }));
    const bar = screen.getByTestId('trip-bar');
    const fill = screen.getByTestId('trip-bar-fill');
    expect(bar.getAttribute('data-flex')).toBe('auto');
    expect(fill.style.opacity).toBe('0.35');
    expect(fill.style.borderStyle).toBe('dashed');
    expect(fill.style.borderWidth).toBe('2px');
    expect(screen.getByTestId('trip-label-fi').getAttribute('data-shape')).toBe('circle');
  });

  it('opacity, background and border are on the fill only; the outer bar carries none', () => {
    renderBar(trip({ _id: 'auto:w1:r1:x', derived: true, planFlexibility: 'Flexible' }));
    const bar = screen.getByTestId('trip-bar');
    expect(bar.style.opacity).toBe('');
    expect(bar.style.backgroundColor).toBe('');
    expect(bar.style.border).toBe('');
    expect(bar.style.pointerEvents).toBe('auto');
    const fill = screen.getByTestId('trip-bar-fill');
    expect(fill.parentElement).toBe(bar);
    expect(fill.children).toHaveLength(0);
    expect(fill.style.opacity).toBe('0.35');
  });

  it('labels and tooltip are not inside the faded element and are not faded themselves', () => {
    renderBar(trip({ _id: 'auto:w1:r1:x', derived: true, planFlexibility: 'Flexible' }));
    const fill = screen.getByTestId('trip-bar-fill');
    const bar = screen.getByTestId('trip-bar');
    fireEvent.mouseEnter(bar);
    const label = screen.getByText('FI');
    const tip = screen.getByText(/Kansai/);
    for (const el of [label, tip]) {
      expect(fill.contains(el)).toBe(false);
      for (let n: HTMLElement | null = el; n; n = n.parentElement) {
        const op = n.style.opacity;
        expect(op === '' || op === '1').toBe(true);
      }
    }
  });

  it('a derived trip is "auto" even if its planFlexibility says Fixed', () => {
    renderBar(trip({ _id: 'auto:w1:r1:x', derived: true, planFlexibility: 'Fixed' }));
    expect(screen.getByTestId('trip-bar').getAttribute('data-flex')).toBe('auto');
  });
});

describe('TripBar tooltip', () => {
  const hover = () => {
    fireEvent.mouseEnter(screen.getByTestId('trip-bar'));
    return screen.getByTestId('trip-bar').lastElementChild!.textContent;
  };

  it('Fixed shows the region and the 固定 word, without a lock', () => {
    renderBar(trip());
    expect(hover()).toBe(`Kansai  2026-01-07 → 2026-01-10  ${UI.tripFixedLabel}`);
    expect(UI.tripFixedLabel).toBe('固定');
  });

  it('Flexible shows 可変', () => {
    renderBar(trip({ planFlexibility: 'Flexible' }));
    expect(hover()).toBe(`Kansai  2026-01-07 → 2026-01-10  ${UI.tripFlexibleLabel}`);
    expect(UI.tripFlexibleLabel).toBe('可変');
  });

  it('automatic shows 自動', () => {
    renderBar(trip({ _id: 'auto:w1:r1:2026-01-07', derived: true, planFlexibility: 'Flexible' }));
    expect(hover()).toBe(`Kansai  2026-01-07 → 2026-01-10  ${UI.tripAutoLabel}`);
    expect(UI.tripAutoLabel).toBe('自動');
  });

  it('is hidden until hovered', () => {
    renderBar(trip());
    const bar = screen.getByTestId('trip-bar');
    expect(bar.children).toHaveLength(3); // fill, FI, FO
    fireEvent.mouseEnter(bar);
    expect(bar.children).toHaveLength(4);
    fireEvent.mouseLeave(bar);
    expect(bar.children).toHaveLength(3);
  });
});

describe('TripBar edit hooks', () => {
  it('renders no drag zones without onDragStart (read-only)', () => {
    renderBar(trip());
    expect(screen.queryByTestId('trip-drag-fi')).toBeNull();
    expect(screen.queryByTestId('trip-drag-fo')).toBeNull();
  });

  it('renders a zone only for an end that is inside the visible range', () => {
    const { rerender } = render(
      <TripBar trip={trip({ startDate: '2026-01-02', endDate: '2026-01-07' })} dates={DATES} color={COLOR} regionName="K" onDragStart={() => {}} />,
    );
    expect(screen.queryByTestId('trip-drag-fi')).toBeNull();
    expect(screen.getByTestId('trip-drag-fo')).toBeTruthy();
    rerender(
      <TripBar trip={trip({ startDate: '2026-01-13', endDate: '2026-01-20' })} dates={DATES} color={COLOR} regionName="K" onDragStart={() => {}} />,
    );
    expect(screen.getByTestId('trip-drag-fi')).toBeTruthy();
    expect(screen.queryByTestId('trip-drag-fo')).toBeNull();
  });

  it('mouse down on the FI or FO word starts a drag of that end', () => {
    const onDragStart = jest.fn();
    render(<TripBar trip={trip()} dates={DATES} color={COLOR} regionName="K" onDragStart={onDragStart} />);
    fireEvent.mouseDown(screen.getByTestId('trip-label-fi'));
    fireEvent.mouseDown(screen.getByTestId('trip-label-fo'));
    expect(onDragStart.mock.calls.map(c => c[2])).toEqual(['fi', 'fo']);
  });

  it('mouse down on the same-day FI/FO word starts a drag of either end', () => {
    const onDragStart = jest.fn();
    render(<TripBar trip={trip({ startDate: '2026-01-08', endDate: '2026-01-08' })} dates={DATES} color={COLOR} regionName="K" onDragStart={onDragStart} />);
    fireEvent.mouseDown(screen.getByTestId('trip-label-fifo'));
    expect(onDragStart.mock.calls[0][2]).toBe('either');
  });

  it('the words do not show the drag cursor when the bar is read-only', () => {
    renderBar(trip());
    expect(screen.getByTestId('trip-label-fi').style.cursor).toBe('default');
  });

  it('reports the right-click with the trip and click point, and prevents the browser menu', () => {
    const onContextMenu = jest.fn();
    render(<TripBar trip={trip()} dates={DATES} color={COLOR} regionName="K" onContextMenu={onContextMenu} />);
    const notPrevented = fireEvent.contextMenu(screen.getByTestId('trip-bar'), { clientX: 12, clientY: 34 });
    expect(notPrevented).toBe(false);
    expect(onContextMenu).toHaveBeenCalledWith(expect.objectContaining({ _id: 'trip:w1:r1:2026-01-07' }), 12, 34);
  });
});

describe('TripBar geometry', () => {
  it('spans the FI..FO cells at the bottom of the row and labels FI and FO', () => {
    const { container } = renderBar(trip());
    const bar = barOf(container);
    const cell = px(bar.style.width) / 4; // 07..10 = 4 cells
    expect(cell).toBeGreaterThan(0);
    expect(px(bar.style.left)).toBe(cell * 2); // 2026-01-07 is index 2
    expect(bar.style.bottom).toBe('1px');
    expect(bar.style.height).toBe('6px');
    expect(screen.getByText('FI', { exact: false })).toBeTruthy();
    expect(screen.getByText('FO')).toBeTruthy();
  });

  it('same-day trip shows a single FI/FO label', () => {
    renderBar(trip({ startDate: '2026-01-08', endDate: '2026-01-08', planFlexibility: 'Flexible' }));
    expect(screen.getByText('FI/FO')).toBeTruthy();
    expect(screen.queryByText('FO')).toBeNull();
    expect(screen.queryByText('FI')).toBeNull();
  });

  it('same-day trip frames FI/FO: rectangle when Fixed, round when Flexible', () => {
    const day = { startDate: '2026-01-08', endDate: '2026-01-08' };
    const { rerender } = renderBar(trip(day));
    expect(screen.getByTestId('trip-label-fifo').getAttribute('data-shape')).toBe('rect');
    rerender(<TripBar trip={trip({ ...day, planFlexibility: 'Flexible' })} dates={DATES} color={COLOR} regionName="K" />);
    expect(screen.getByTestId('trip-label-fifo').getAttribute('data-shape')).toBe('circle');
    expect(screen.getByTestId('trip-label-fifo').style.borderRadius).toBe('50%');
  });

  it('clips at the start of the range: no FI label, bar starts at the first column', () => {
    const { container } = renderBar(trip({ startDate: '2026-01-02', endDate: '2026-01-07' }));
    const bar = barOf(container);
    expect(px(bar.style.left)).toBe(0);
    const cell = px(bar.style.width) / 3; // 05,06,07 = 3 cells
    expect(cell).toBeGreaterThan(0);
    expect(bar.textContent).not.toContain('FI');
    expect(bar.textContent).not.toContain('🔒');
    expect(bar.textContent).toContain('FO');
  });

  it('clips at the end of the range: no FO label, bar ends at the last column', () => {
    const { container } = renderBar(trip({ startDate: '2026-01-13', endDate: '2026-01-20' }));
    const bar = barOf(container);
    const cell = px(bar.style.width) / 3; // 13,14,15 = 3 cells
    expect(px(bar.style.left)).toBe(cell * 8);
    expect(bar.textContent).toContain('FI');
    expect(bar.textContent).not.toContain('FO');
  });

  it('a trip spanning the whole range shows neither label', () => {
    const { container } = renderBar(trip({ startDate: '2025-12-30', endDate: '2026-02-01' }));
    const bar = barOf(container);
    expect(px(bar.style.left)).toBe(0);
    expect(px(bar.style.width) / DATES.length).toBeGreaterThan(0);
    expect(bar.textContent).toBe('');
  });

  it('draws nothing when completely before the visible range', () => {
    renderBar(trip({ startDate: '2025-12-20', endDate: '2025-12-31' }));
    expect(screen.queryByTestId('trip-bar')).toBeNull();
  });

  it('draws nothing when completely after the visible range', () => {
    renderBar(trip({ startDate: '2026-02-01', endDate: '2026-02-10' }));
    expect(screen.queryByTestId('trip-bar')).toBeNull();
  });
});

// ── Integration: WorkerViewGantt draws effective trips only when the toggle is on ──
import { useEffect } from 'react';
import { act } from '@testing-library/react';
import { AppProvider, useAppContext } from '../../context/AppContext';
import { WorkerViewGantt } from '../../components/GanttChart/WorkerViewGantt';
import type { ScheduleData } from '../../types/schedule';
import type { EnvConfig } from '../../types/envConfig';

const ENV = {
  workflowList: [],
  fabList: [{ id: 'fab1', name: 'F', region: 'r1' }],
  regionList: [{ id: 'r1', name: 'Kansai' }],
  customerCompanyList: [],
  workerCompanyList: [],
  workerList: [{ id: 'w1', name: 'W1', unavailableDates: [] }, { id: 'w2', name: 'W2', unavailableDates: [] }],
  transiteDayMap: [],
} as unknown as EnvConfig;

const SCHEDULE: ScheduleData = {
  planRange: { startDate: '2026-01-05', endDate: '2026-01-15' },
  workflowTaskList: [{
    id: 'wt1', workflow: 'wf1', fab: 'fab1',
    phaseTaskList: [{
      id: 'pt1', phase: 'ph1', startDate: '2026-01-05', endDate: '2026-01-15',
      operationTaskList: [{ id: 'ot1', operation: 'op1', workloadHours: 10, colorCode: 'FF0000' }],
    }],
  }],
  assignmentList: [
    { worker: 'w1', operationTask: 'ot1', startDate: '2026-01-08', endDate: '2026-01-09', workDateList: [], planFlexibility: 'Flexible', description: '' },
    { worker: 'w2', operationTask: 'ot1', startDate: '2026-01-08', endDate: '2026-01-09', workDateList: [], planFlexibility: 'Flexible', description: '' },
  ],
  tripList: [
    { _id: 'trip:w1:r1:2026-01-07', worker: 'w1', startDate: '2026-01-07', endDate: '2026-01-10', region: 'r1', planFlexibility: 'Fixed' },
  ],
};

let dispatchRef: ReturnType<typeof useAppContext>['dispatch'];
function Harness() {
  const { state, dispatch } = useAppContext();
  dispatchRef = dispatch;
  useEffect(() => {
    dispatch({ type: 'LOAD_FILES', payload: { schedule: SCHEDULE, envConfig: ENV, envPath: 'e.yaml', schedulePath: 's.yaml' } });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  if (!state.schedule) return null;
  return <WorkerViewGantt dates={DATES} />;
}

describe('WorkerViewGantt trip bars', () => {
  it('draws stored + automatic trips only when the 出入国バー toggle is on', () => {
    render(<AppProvider><Harness /></AppProvider>);
    expect(screen.queryAllByTestId('trip-bar')).toHaveLength(0);

    act(() => { dispatchRef({ type: 'TOGGLE_FLIGHT_STINTS' }); });
    const bars = screen.getAllByTestId('trip-bar');
    expect(bars.map(b => b.getAttribute('data-flex')).sort()).toEqual(['auto', 'fixed']);
    expect(bars.find(b => b.getAttribute('data-flex') === 'fixed')!.getAttribute('data-trip-id'))
      .toBe('trip:w1:r1:2026-01-07');
    expect(bars.find(b => b.getAttribute('data-flex') === 'auto')!.getAttribute('data-trip-id'))
      .toBe('auto:w2:r1:2026-01-07');

    act(() => { dispatchRef({ type: 'TOGGLE_FLIGHT_STINTS' }); });
    expect(screen.queryAllByTestId('trip-bar')).toHaveLength(0);
  });
});

describe('WorkerViewGantt same-day trip drag', () => {
  const sameDay: ScheduleData = {
    ...SCHEDULE,
    tripList: [
      { _id: 'trip:w1:r1:2026-01-08', worker: 'w1', startDate: '2026-01-08', endDate: '2026-01-08', region: 'r1', planFlexibility: 'Flexible' },
    ],
    // the worker needs one worked day to get a row; it lies inside the stored trip
    assignmentList: [{ ...SCHEDULE.assignmentList[0], startDate: '2026-01-08', endDate: '2026-01-08' }],
  };

  function SameDay() {
    const { state, dispatch } = useAppContext();
    useEffect(() => {
      dispatch({ type: 'LOAD_FILES', payload: { schedule: sameDay, envConfig: ENV, envPath: 'e.yaml', schedulePath: 's.yaml' } });
      dispatch({ type: 'TOGGLE_FLIGHT_STINTS' });
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);
    if (!state.schedule) return null;
    return <WorkerViewGantt dates={DATES} />;
  }

  const dragWord = (dx: number) => {
    render(<AppProvider><SameDay /></AppProvider>);
    fireEvent.mouseDown(screen.getByTestId('trip-label-fifo'), { clientX: 100, button: 0 });
    fireEvent.mouseMove(window, { clientX: 100 + dx });
    const preview = screen.getByTestId('trip-drag-preview');
    const result = [preview.getAttribute('data-start-date'), preview.getAttribute('data-end-date'), preview.getAttribute('data-valid')];
    fireEvent.mouseUp(window);
    return result;
  };

  it('dragging left moves FI', () => {
    expect(dragWord(-44)).toEqual(['2026-01-06', '2026-01-08', 'true']);
  });

  it('dragging right moves FO', () => {
    expect(dragWord(44)).toEqual(['2026-01-08', '2026-01-10', 'true']);
  });
});

