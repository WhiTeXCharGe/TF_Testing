/**
 * @jest-environment jsdom
 *
 * Trip editing: the right-click popup (FI/FO dates, 固定/可変, OK/キャンセル/削除)
 * and dragging the FI/FO ends of a trip bar. Runs against the real AppProvider
 * and asserts on the resulting state (tripList) so the dispatched payloads are
 * observed exactly as the reducer applied them.
 */
import { useEffect } from 'react';
import { render, screen, fireEvent, act, within } from '@testing-library/react';
import { AppProvider, useAppContext } from '../../context/AppContext';
import { WorkerViewGantt } from '../../components/GanttChart/WorkerViewGantt';
import { generateDateRange } from '../../utils/dateUtils';
import { UI } from '../../config/uiText';
import type { ScheduleData, Trip } from '../../types/schedule';
import type { EnvConfig } from '../../types/envConfig';
import type { AppState, SessionRole, SessionStatus } from '../../types/appState';

const DATES = generateDateRange('2026-01-05', '2026-01-15');
const CELL = 22; // DATE_CELL_WIDTH in WorkerTimelineGrid

const ENV = {
  workflowList: [],
  fabList: [{ id: 'fab1', name: 'F', region: 'r1' }],
  regionList: [{ id: 'r1', name: 'Kansai' }],
  customerCompanyList: [],
  workerCompanyList: [],
  workerList: [{ id: 'w1', name: 'W1', unavailableDates: [] }, { id: 'w2', name: 'W2', unavailableDates: [] }],
  transiteDayMap: [],
} as unknown as EnvConfig;

const STORED: Trip = {
  _id: 'trip:w1:r1:2026-01-07',
  worker: 'w1',
  startDate: '2026-01-07',
  endDate: '2026-01-10',
  region: 'r1',
  planFlexibility: 'Fixed',
  description: 'keep me',
};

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
  tripList: [STORED],
};

let latest: AppState;
let dispatchRef: ReturnType<typeof useAppContext>['dispatch'];

function Harness({ role, status = 'open' }: { role?: SessionRole; status?: SessionStatus }) {
  const { state, dispatch } = useAppContext();
  latest = state;
  dispatchRef = dispatch;
  useEffect(() => {
    dispatch({ type: 'LOAD_FILES', payload: { schedule: SCHEDULE, envConfig: ENV, envPath: 'e.yaml', schedulePath: 's.yaml' } });
    dispatch({ type: 'TOGGLE_FLIGHT_STINTS' });
    if (role) {
      dispatch({ type: 'SET_SESSION', payload: { id: 's1', name: 'T', role, connectionStatus: 'connected', participants: [], status } });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  if (!state.schedule) return null;
  return <WorkerViewGantt dates={DATES} />;
}

const renderGantt = (role?: SessionRole, status?: SessionStatus) =>
  render(<AppProvider><Harness role={role} status={status} /></AppProvider>);

const barById = (id: string) =>
  screen.getAllByTestId('trip-bar').find(b => b.getAttribute('data-trip-id') === id)!;
const storedBar = () => barById(STORED._id);
const autoBar = () => barById('auto:w2:r1:2026-01-07');
const tripList = () => latest.schedule!.tripList ?? [];

const openPopup = (bar: HTMLElement, x = 300, y = 200) => {
  fireEvent.contextMenu(bar, { clientX: x, clientY: y });
  return screen.getByTestId('trip-popup');
};
const fiInput = () => screen.getByLabelText(UI.tripPopupFiLabel) as HTMLInputElement;
const foInput = () => screen.getByLabelText(UI.tripPopupFoLabel) as HTMLInputElement;
const setDate = (el: HTMLInputElement, v: string) => fireEvent.change(el, { target: { value: v } });
const btn = (name: string) => screen.getByRole('button', { name });

describe('TripPopup', () => {
  it('opens on right-click of a stored trip with its values, anchored at the click point', () => {
    renderGantt();
    const popup = openPopup(storedBar(), 300, 200);
    expect(popup.style.left).toBe('300px');
    expect(popup.style.top).toBe('200px');
    expect(popup.textContent).toContain('W1');
    expect(popup.textContent).toContain('Kansai');
    expect(fiInput().value).toBe('2026-01-07');
    expect(foInput().value).toBe('2026-01-10');
    expect(fiInput().type).toBe('date');
    expect(btn(UI.tripFixedLabel).getAttribute('aria-pressed')).toBe('true');
    expect(btn(UI.tripFlexibleLabel).getAttribute('aria-pressed')).toBe('false');
  });

  it('opens for an automatic trip, defaulting to 可変', () => {
    renderGantt();
    openPopup(autoBar());
    expect(fiInput().value).toBe('2026-01-07');
    expect(foInput().value).toBe('2026-01-10');
    expect(btn(UI.tripFlexibleLabel).getAttribute('aria-pressed')).toBe('true');
    expect(btn(UI.tripFixedLabel).getAttribute('aria-pressed')).toBe('false');
  });

  it('a stored trip with a flexibility other than Fixed shows as 可変', () => {
    renderGantt();
    act(() => {
      dispatchRef({ type: 'UPSERT_TRIP', payload: { ...STORED, planFlexibility: 'Unknown' as never } });
    });
    openPopup(storedBar());
    expect(btn(UI.tripFlexibleLabel).getAttribute('aria-pressed')).toBe('true');
  });

  it('OK upserts the stored trip with the edited dates and flexibility, keeping _id and description', () => {
    renderGantt();
    openPopup(storedBar());
    setDate(fiInput(), '2026-01-06');
    setDate(foInput(), '2026-01-12');
    fireEvent.click(btn(UI.tripFlexibleLabel));
    fireEvent.click(btn(UI.tripPopupOk));

    expect(screen.queryByTestId('trip-popup')).toBeNull();
    const t = tripList().find(x => x._id === STORED._id)!;
    expect(tripList()).toHaveLength(1);
    expect(t).toEqual({ ...STORED, startDate: '2026-01-06', endDate: '2026-01-12', planFlexibility: 'Flexible' });
  });

  it('editing dates alone does not change 固定/可変', () => {
    renderGantt();
    openPopup(storedBar());
    setDate(foInput(), '2026-01-11');
    fireEvent.click(btn(UI.tripPopupOk));
    expect(tripList()[0].planFlexibility).toBe('Fixed');
    expect(tripList()[0].endDate).toBe('2026-01-11');
  });

  it('OK on an automatic trip materialises it with the deterministic id from its ORIGINAL start', () => {
    renderGantt();
    openPopup(autoBar());
    setDate(fiInput(), '2026-01-06'); // start moved: id still uses 01-07
    setDate(foInput(), '2026-01-12');
    fireEvent.click(btn(UI.tripPopupOk));

    expect(tripList()).toHaveLength(2);
    const t = tripList().find(x => x.worker === 'w2')!;
    expect(t).toEqual({
      _id: 'trip:w2:r1:2026-01-07',
      worker: 'w2',
      region: 'r1',
      startDate: '2026-01-06',
      endDate: '2026-01-12',
      planFlexibility: 'Flexible',
    });
    expect('derived' in t).toBe(false);
    // It is now a stored (non-automatic) bar.
    expect(barById('trip:w2:r1:2026-01-07').getAttribute('data-flex')).toBe('flexible');
    expect(screen.queryAllByTestId('trip-bar').some(b => b.getAttribute('data-trip-id')!.startsWith('auto:w2'))).toBe(false);
  });

  it('materialising honours the 固定 toggle', () => {
    renderGantt();
    openPopup(autoBar());
    fireEvent.click(btn(UI.tripFixedLabel));
    fireEvent.click(btn(UI.tripPopupOk));
    const t = tripList().find(x => x.worker === 'w2')!;
    expect(t.planFlexibility).toBe('Fixed');
    expect(t.startDate).toBe('2026-01-07');
    expect(t.endDate).toBe('2026-01-10');
  });

  it('offers 削除 only for stored trips and DELETE_TRIP removes it', () => {
    renderGantt();
    openPopup(autoBar());
    expect(screen.queryByRole('button', { name: UI.tripPopupDelete })).toBeNull();
    fireEvent.keyDown(document, { key: 'Escape' });

    openPopup(storedBar());
    fireEvent.click(btn(UI.tripPopupDelete));
    expect(screen.queryByTestId('trip-popup')).toBeNull();
    expect(tripList()).toHaveLength(0);
  });

  it('FI after FO disables OK and shows the message; FI = FO is allowed', () => {
    renderGantt();
    const before = tripList();
    openPopup(storedBar());
    expect(screen.queryByText(UI.tripPopupRangeError)).toBeNull();
    expect(UI.tripPopupRangeError).toBe('FIはFOと同じ日か前の日付にしてください');

    setDate(fiInput(), '2026-01-10'); // equal to FO: a one-day trip
    expect(screen.queryByText(UI.tripPopupRangeError)).toBeNull();
    expect(btn(UI.tripPopupOk)).toBeEnabled();

    setDate(fiInput(), '2026-01-12'); // after FO
    expect(screen.getByText(UI.tripPopupRangeError)).toBeTruthy();
    expect(btn(UI.tripPopupOk)).toBeDisabled();
    fireEvent.click(btn(UI.tripPopupOk));
    expect(screen.getByTestId('trip-popup')).toBeTruthy();
    expect(tripList()).toBe(before);

    setDate(fiInput(), '2026-01-08'); // valid again
    expect(screen.queryByText(UI.tripPopupRangeError)).toBeNull();
    expect(btn(UI.tripPopupOk)).toBeEnabled();
  });

  it('a malformed 5-digit-year date disables OK and dispatches nothing', () => {
    renderGantt();
    const before = tripList();
    openPopup(storedBar());
    setDate(foInput(), '20265-01-10');
    expect(screen.getByText(UI.tripPopupRangeError)).toBeTruthy();
    expect(btn(UI.tripPopupOk)).toBeDisabled();
    fireEvent.click(btn(UI.tripPopupOk));
    expect(screen.getByTestId('trip-popup')).toBeTruthy();
    expect(tripList()).toBe(before);
  });

  it('an emptied date also disables OK', () => {
    renderGantt();
    openPopup(storedBar());
    setDate(fiInput(), '');
    expect(btn(UI.tripPopupOk)).toBeDisabled();
  });

  it('キャンセル, Esc and an outside click close it without dispatching', () => {
    renderGantt();
    const before = tripList();

    openPopup(storedBar());
    setDate(foInput(), '2026-01-14');
    fireEvent.click(btn(UI.tripPopupCancel));
    expect(screen.queryByTestId('trip-popup')).toBeNull();

    openPopup(storedBar());
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByTestId('trip-popup')).toBeNull();

    openPopup(storedBar());
    fireEvent.mouseDown(within(screen.getByTestId('trip-popup')).getByText(UI.tripPopupFiLabel));
    expect(screen.getByTestId('trip-popup')).toBeTruthy(); // inside click stays open
    fireEvent.mouseDown(document.body);
    expect(screen.queryByTestId('trip-popup')).toBeNull();

    expect(tripList()).toBe(before);
  });

  it('closes by itself when its stored trip is deleted elsewhere', () => {
    renderGantt();
    openPopup(storedBar());
    act(() => { dispatchRef({ type: 'DELETE_TRIP', payload: STORED._id }); });
    expect(screen.queryByTestId('trip-popup')).toBeNull();
    expect(tripList()).toHaveLength(0);
  });

  describe.each([
    ['view role', 'view' as SessionRole, undefined],
    ['locked session', 'edit' as SessionRole, 'lock' as SessionStatus],
  ])('read-only (%s)', (_name, role, status) => {
    it('shows the values with disabled inputs/toggle, only 閉じる, and dispatches nothing', () => {
      renderGantt(role, status);
      const before = tripList();
      openPopup(storedBar());
      expect(fiInput()).toBeDisabled();
      expect(foInput()).toBeDisabled();
      expect(fiInput().value).toBe('2026-01-07');
      expect(btn(UI.tripFixedLabel)).toBeDisabled();
      expect(btn(UI.tripFlexibleLabel)).toBeDisabled();
      expect(screen.queryByRole('button', { name: UI.tripPopupOk })).toBeNull();
      expect(screen.queryByRole('button', { name: UI.tripPopupCancel })).toBeNull();
      expect(screen.queryByRole('button', { name: UI.tripPopupDelete })).toBeNull();
      expect(screen.queryByText(UI.tripPopupRangeError)).toBeNull();

      fireEvent.click(btn(UI.tripPopupClose));
      expect(screen.queryByTestId('trip-popup')).toBeNull();
      expect(tripList()).toBe(before);
    });

    it('has no drag zones and a drag attempt dispatches nothing', () => {
      renderGantt(role, status);
      const scheduleBefore = latest.schedule;
      const before = tripList();
      expect(screen.queryByTestId('trip-drag-fi')).toBeNull();
      expect(screen.queryByTestId('trip-drag-fo')).toBeNull();
      expect(storedBar().querySelectorAll('[data-testid^="trip-drag-"]')).toHaveLength(0);
      // Where the FO zone would be in the editable case: bar's right edge,
      // on the bar itself and on each of its children.
      for (const target of [storedBar(), ...Array.from(storedBar().children) as HTMLElement[]]) {
        fireEvent.mouseDown(target, { clientX: 100, button: 0 });
        fireEvent.mouseMove(window, { clientX: 100 + CELL * 2 });
        expect(screen.queryByTestId('trip-drag-preview')).toBeNull();
        fireEvent.mouseUp(window);
      }
      expect(tripList()).toBe(before);
      expect(latest.schedule).toBe(scheduleBefore); // no action reached the reducer
    });
  });
});

describe('popup outside-click close (capture phase)', () => {
  it('closes on mousedown on an assignment bar (whose handler stops propagation), a trip drag zone, and document.body; not on a mousedown inside', () => {
    renderGantt();

    openPopup(storedBar());
    fireEvent.mouseDown(screen.getByLabelText(UI.tripPopupFiLabel));
    fireEvent.mouseDown(screen.getByTestId('trip-popup'));
    expect(screen.getByTestId('trip-popup')).toBeTruthy();

    fireEvent.mouseDown(screen.getAllByTestId('assignment-bar')[0], { clientX: 5, button: 0 });
    fireEvent.mouseUp(window);
    expect(screen.queryByTestId('trip-popup')).toBeNull();

    openPopup(storedBar());
    fireEvent.mouseDown(within(autoBar()).getByTestId('trip-drag-fo'), { clientX: 5, button: 0 });
    fireEvent.mouseUp(window);
    expect(screen.queryByTestId('trip-popup')).toBeNull();

    openPopup(storedBar());
    fireEvent.mouseDown(document.body);
    expect(screen.queryByTestId('trip-popup')).toBeNull();
  });

  it('the popup takes focus on open: FI input when editable, 閉じる when read-only', () => {
    const { unmount } = renderGantt();
    openPopup(storedBar());
    expect(document.activeElement).toBe(fiInput());
    expect(screen.getByRole('dialog', { name: UI.tripPopupAriaLabel })).toBeTruthy();
    unmount();

    renderGantt('view');
    openPopup(storedBar());
    expect(document.activeElement).toBe(btn(UI.tripPopupClose));
  });
});

describe('trip edit edge cases', () => {
  it('materialising gets the ~2 id when a stored trip already uses the deterministic id', () => {
    renderGantt();
    act(() => {
      // Stored trip for w2 elsewhere that already owns the id the derived trip would take.
      dispatchRef({
        type: 'UPSERT_TRIP',
        payload: { _id: 'trip:w2:r1:2026-01-07', worker: 'w2', region: 'r1', startDate: '2026-01-13', endDate: '2026-01-14', planFlexibility: 'Flexible' },
      });
    });
    openPopup(autoBar());
    setDate(foInput(), '2026-01-11');
    fireEvent.click(btn(UI.tripPopupOk));
    const ids = tripList().map(t => t._id).sort();
    expect(ids).toEqual(['trip:w1:r1:2026-01-07', 'trip:w2:r1:2026-01-07', 'trip:w2:r1:2026-01-07~2']);
    const t = tripList().find(x => x._id === 'trip:w2:r1:2026-01-07~2')!;
    expect(t.startDate).toBe('2026-01-07');
    expect(t.endDate).toBe('2026-01-11');
    // The pre-existing stored trip is untouched.
    expect(tripList().find(x => x._id === 'trip:w2:r1:2026-01-07')!.endDate).toBe('2026-01-14');
  });

  it('dragging an end past the last/first visible date clamps to it', () => {
    renderGantt();
    const zoneFo = within(storedBar()).getByTestId('trip-drag-fo');
    fireEvent.mouseDown(zoneFo, { clientX: 100, button: 0 });
    fireEvent.mouseMove(window, { clientX: 100 + CELL * 40 });
    expect(screen.getByTestId('trip-drag-preview').getAttribute('data-end-date')).toBe('2026-01-15');
    fireEvent.mouseUp(window);
    expect(tripList()[0]).toEqual({ ...STORED, endDate: '2026-01-15' });

    const zoneFi = within(storedBar()).getByTestId('trip-drag-fi');
    fireEvent.mouseDown(zoneFi, { clientX: 100, button: 0 });
    fireEvent.mouseMove(window, { clientX: 100 - CELL * 40 });
    expect(screen.getByTestId('trip-drag-preview').getAttribute('data-start-date')).toBe('2026-01-05');
    fireEvent.mouseUp(window);
    expect(tripList()[0]).toEqual({ ...STORED, startDate: '2026-01-05', endDate: '2026-01-15' });
  });

  it('a negative FO move works (shortens the trip)', () => {
    renderGantt();
    fireEvent.mouseDown(within(storedBar()).getByTestId('trip-drag-fo'), { clientX: 100, button: 0 });
    fireEvent.mouseMove(window, { clientX: 100 - CELL * 2 });
    fireEvent.mouseUp(window);
    expect(tripList()[0]).toEqual({ ...STORED, endDate: '2026-01-08' });
  });

  it('unmounting during a drag removes the window listeners and dispatches nothing', () => {
    const removeSpy = jest.spyOn(window, 'removeEventListener');
    const { unmount } = renderGantt();
    const scheduleBefore = latest.schedule;
    fireEvent.mouseDown(within(storedBar()).getByTestId('trip-drag-fo'), { clientX: 100, button: 0 });
    fireEvent.mouseMove(window, { clientX: 100 + CELL * 2 });
    expect(screen.getByTestId('trip-drag-preview')).toBeTruthy();
    removeSpy.mockClear();
    unmount();
    const removed = removeSpy.mock.calls.map(c => c[0]);
    expect(removed).toContain('mousemove');
    expect(removed).toContain('mouseup');
    fireEvent.mouseMove(window, { clientX: 100 + CELL * 5 });
    fireEvent.mouseUp(window);
    expect(latest.schedule).toBe(scheduleBefore);
    removeSpy.mockRestore();
  });

  it('a new drag first cleans up a previous one whose mouseup was missed', () => {
    const removeSpy = jest.spyOn(window, 'removeEventListener');
    renderGantt();
    fireEvent.mouseDown(within(storedBar()).getByTestId('trip-drag-fo'), { clientX: 100, button: 0 });
    fireEvent.mouseMove(window, { clientX: 100 + CELL });
    removeSpy.mockClear();
    fireEvent.mouseDown(within(storedBar()).getByTestId('trip-drag-fi'), { clientX: 100, button: 0 });
    expect(removeSpy.mock.calls.map(c => c[0])).toEqual(expect.arrayContaining(['mousemove', 'mouseup']));
    fireEvent.mouseMove(window, { clientX: 100 - CELL });
    fireEvent.mouseUp(window);
    expect(tripList()[0]).toEqual({ ...STORED, startDate: '2026-01-06' }); // only the second drag counts
    removeSpy.mockRestore();
  });

  it('becoming read-only mid-drag: mouse up dispatches nothing', () => {
    renderGantt();
    const scheduleBefore = latest.schedule;
    fireEvent.mouseDown(within(storedBar()).getByTestId('trip-drag-fo'), { clientX: 100, button: 0 });
    fireEvent.mouseMove(window, { clientX: 100 + CELL * 2 });
    act(() => {
      dispatchRef({ type: 'SET_SESSION', payload: { id: 's1', name: 'T', role: 'view', connectionStatus: 'connected', participants: [], status: 'open' } });
    });
    fireEvent.mouseUp(window);
    expect(latest.schedule).toBe(scheduleBefore);
  });
});

describe('trip bar end dragging', () => {
  const drag = (zone: HTMLElement, days: number) => {
    fireEvent.mouseDown(zone, { clientX: 100, clientY: 50, button: 0 });
    fireEvent.mouseMove(window, { clientX: 100 + days * CELL, clientY: 50 });
  };

  it('renders 6px ew-resize zones at the FI and FO ends', () => {
    renderGantt();
    const fi = screen.getAllByTestId('trip-drag-fi')[0];
    const fo = screen.getAllByTestId('trip-drag-fo')[0];
    for (const z of [fi, fo]) {
      expect(z.style.width).toBe('6px');
      expect(z.style.cursor).toBe('ew-resize');
    }
    expect(fi.style.left).toBe('0px');
    expect(fo.style.right).toBe('0px');
    expect(storedBar().contains(fi)).toBe(true);
  });

  it('dragging the FO end changes only FO and shows a dashed preview meanwhile', () => {
    renderGantt();
    const zone = within(storedBar()).getByTestId('trip-drag-fo');
    drag(zone, 2);
    const preview = screen.getByTestId('trip-drag-preview');
    expect(preview.getAttribute('data-start-date')).toBe('2026-01-07');
    expect(preview.getAttribute('data-end-date')).toBe('2026-01-12');
    expect(preview.style.border).toContain('dashed');
    expect(tripList()[0].endDate).toBe('2026-01-10'); // not committed yet

    fireEvent.mouseUp(window);
    expect(screen.queryByTestId('trip-drag-preview')).toBeNull();
    expect(tripList()).toHaveLength(1);
    expect(tripList()[0]).toEqual({ ...STORED, endDate: '2026-01-12' });
  });

  it('dragging the FI end changes only FI (and keeps 固定)', () => {
    renderGantt();
    drag(within(storedBar()).getByTestId('trip-drag-fi'), -1);
    fireEvent.mouseUp(window);
    expect(tripList()[0]).toEqual({ ...STORED, startDate: '2026-01-06' });
  });

  it('dragging an automatic trip materialises it with the deterministic id and 可変', () => {
    renderGantt();
    drag(within(autoBar()).getByTestId('trip-drag-fo'), 3);
    fireEvent.mouseUp(window);
    const t = tripList().find(x => x.worker === 'w2')!;
    expect(t).toEqual({
      _id: 'trip:w2:r1:2026-01-07',
      worker: 'w2',
      region: 'r1',
      startDate: '2026-01-07',
      endDate: '2026-01-13',
      planFlexibility: 'Flexible',
    });
  });

  it('dragging the FI of an automatic trip keeps the id of the ORIGINAL start', () => {
    renderGantt();
    drag(within(autoBar()).getByTestId('trip-drag-fi'), -2);
    fireEvent.mouseUp(window);
    const t = tripList().find(x => x.worker === 'w2')!;
    expect(t._id).toBe('trip:w2:r1:2026-01-07');
    expect(t.startDate).toBe('2026-01-05');
    expect(t.endDate).toBe('2026-01-10');
  });

  it('a drag that ends with FI after FO dispatches nothing (preview marked invalid)', () => {
    renderGantt();
    const before = tripList();
    drag(within(storedBar()).getByTestId('trip-drag-fo'), -4); // FO -> 06 < FI
    expect(screen.getByTestId('trip-drag-preview').getAttribute('data-valid')).toBe('false');
    fireEvent.mouseUp(window);
    expect(tripList()).toBe(before);

    drag(within(storedBar()).getByTestId('trip-drag-fi'), 4); // FI -> 11 > FO
    fireEvent.mouseUp(window);
    expect(tripList()).toBe(before);
  });

  it('dragging FO onto the FI day makes a one-day trip', () => {
    renderGantt();
    drag(within(storedBar()).getByTestId('trip-drag-fo'), -3); // FO -> 07 == FI
    expect(screen.getByTestId('trip-drag-preview').getAttribute('data-valid')).toBe('true');
    fireEvent.mouseUp(window);
    const t = tripList().find(x => x._id === STORED._id)!;
    expect([t.startDate, t.endDate]).toEqual(['2026-01-07', '2026-01-07']);
  });

  it('a click without movement does nothing: no change, no popup, no selection', () => {
    renderGantt();
    const before = tripList();
    const selBefore = latest.selectedAssignmentIndex;
    const zone = within(storedBar()).getByTestId('trip-drag-fo');
    fireEvent.mouseDown(zone, { clientX: 100, button: 0 });
    fireEvent.mouseUp(window);
    fireEvent.click(zone);
    expect(screen.queryByTestId('trip-popup')).toBeNull();
    expect(screen.queryByTestId('trip-drag-preview')).toBeNull();
    expect(tripList()).toBe(before);
    expect(latest.selectedAssignmentIndex).toBe(selBefore);
  });

  it('moving and coming back to the start day commits nothing', () => {
    renderGantt();
    const before = tripList();
    const zone = within(storedBar()).getByTestId('trip-drag-fo');
    drag(zone, 2);
    fireEvent.mouseMove(window, { clientX: 100 });
    expect(screen.queryByTestId('trip-drag-preview')).toBeNull();
    fireEvent.mouseUp(window);
    expect(tripList()).toBe(before);
  });

  it('sub-day movement rounds to zero days and commits nothing', () => {
    renderGantt();
    const before = tripList();
    drag(within(storedBar()).getByTestId('trip-drag-fo'), 0.4);
    fireEvent.mouseUp(window);
    expect(tripList()).toBe(before);
  });

  it('a right-button mouse down does not start a drag', () => {
    renderGantt();
    const before = tripList();
    const zone = within(storedBar()).getByTestId('trip-drag-fo');
    fireEvent.mouseDown(zone, { clientX: 100, button: 2 });
    fireEvent.mouseMove(window, { clientX: 100 + CELL * 2 });
    fireEvent.mouseUp(window);
    expect(screen.queryByTestId('trip-drag-preview')).toBeNull();
    expect(tripList()).toBe(before);
  });

  it('the window listeners are gone after mouse up', () => {
    renderGantt();
    drag(within(storedBar()).getByTestId('trip-drag-fo'), 1);
    fireEvent.mouseUp(window);
    const after = tripList();
    fireEvent.mouseMove(window, { clientX: 100 + CELL * 5 });
    fireEvent.mouseUp(window);
    expect(tripList()).toBe(after);
    expect(screen.queryByTestId('trip-drag-preview')).toBeNull();
  });
});
