import { reducer } from '../../context/reducer';
import { AppState, UndoEntry, DEFAULT_WORKER_VIEW_FILTER, DEFAULT_MODULE_VIEW_FILTER, DEFAULT_WORKER_COLUMN_FILTER } from '../../types/appState';
import { ScheduleData, Trip } from '../../types/schedule';
import { EnvConfig } from '../../types/envConfig';
import { generateId } from '../../utils/id';

// ── Minimal fixtures ──────────────────────────────────────────────────────────

const EMPTY_SCHEDULE: ScheduleData = {
  planRange: { startDate: '2025-09-01', endDate: '2025-09-30' },
  workflowTaskList: [
    {
      id: 'wt001', name: 'Module A', workflow: 'wf_std', fab: 'fab1',
      phaseTaskList: [
        {
          id: 'wt001_p0', phase: 'p1', startDate: '2025-09-01', endDate: '2025-09-15',
          operationTaskList: [
            { id: 'wt001_p0_o0', operation: 'op1', workloadHours: 80 },
          ],
        },
      ],
    },
  ],
  assignmentList: [
    {
      worker: 'w001', operationTask: 'wt001_p0_o0',
      startDate: '2025-09-01', endDate: '2025-09-05',
      planFlexibility: 'Flexible', workDateList: [],
    },
  ],
};

const EMPTY_ENV: EnvConfig = {
  workflowList: [],
  fabList: [{ id: 'fab1', name: 'Fab 1', unavailableDates: [] }],
  regionList: [],
  customerCompanyList: [],
  workerCompanyList: [],
  workerList: [{ id: 'w001', name: 'Worker One', unavailableDates: [] }],
  transiteDayMap: [],
};

const BASE_STATE: AppState = {
  envConfig: EMPTY_ENV,
  schedule: EMPTY_SCHEDULE,
  currentView: 'worker',
  violations: [],
  myPendingUndo: [],
  myPendingRedo: [],
  selectedAssignmentIndex: null,
  selectedUnavailableInfo: null,
  expandedDeviceIds: new Set(),
  workerViewFilter: { ...DEFAULT_WORKER_VIEW_FILTER },
  moduleViewFilter: { ...DEFAULT_MODULE_VIEW_FILTER },
  workerColumnFilter: { ...DEFAULT_WORKER_COLUMN_FILTER },
  workerDateCellFilter: { date: '', tasks: [] },
  currentEnvPath: null,
  currentSchedulePath: null,
  savedScheduleRef: null,
  savedEnvConfigRef: null,
  errorMessage: null,
  isTaskAddDialogOpen: false,
  isFileOpenDialogOpen: false,
  isNewScheduleDialogOpen: false,
  isSendToSchedulerDialogOpen: false,
  isConstraintDialogOpen: false,
  isConstraintChecking: false,
  backendViolations: [],
  constraintCheckedAt: null,
  showFlightStints: false,
  scrollToSelectedAssignment: false,
  session: null,
  sessionDialog: null,
};

// ── SWITCH_VIEW ───────────────────────────────────────────────────────────────

describe('SWITCH_VIEW', () => {
  it('switches to device view', () => {
    const next = reducer(BASE_STATE, { type: 'SWITCH_VIEW', payload: 'device' });
    expect(next.currentView).toBe('device');
  });
  it('clears selectedAssignmentIndex on view switch', () => {
    const state = { ...BASE_STATE, selectedAssignmentIndex: 0 };
    const next = reducer(state, { type: 'SWITCH_VIEW', payload: 'device' });
    expect(next.selectedAssignmentIndex).toBeNull();
  });
});

// ── SELECT_ASSIGNMENT ─────────────────────────────────────────────────────────

describe('SELECT_ASSIGNMENT', () => {
  it('sets selectedAssignmentIndex', () => {
    const next = reducer(BASE_STATE, { type: 'SELECT_ASSIGNMENT', payload: 0 });
    expect(next.selectedAssignmentIndex).toBe(0);
  });
  it('clears selectedAssignmentIndex on null', () => {
    const state = { ...BASE_STATE, selectedAssignmentIndex: 0 };
    const next = reducer(state, { type: 'SELECT_ASSIGNMENT', payload: null });
    expect(next.selectedAssignmentIndex).toBeNull();
  });
  it('clears selectedUnavailableInfo when selecting an assignment', () => {
    const state = { ...BASE_STATE, selectedUnavailableInfo: { workerId: 'w1', startDate: '2025-01-01', endDate: '2025-01-01' } };
    const next = reducer(state, { type: 'SELECT_ASSIGNMENT', payload: 0 });
    expect(next.selectedUnavailableInfo).toBeNull();
  });
});

// ── UPDATE_ASSIGNMENT ─────────────────────────────────────────────────────────

describe('UPDATE_ASSIGNMENT', () => {
  it('updates an assignment field', () => {
    const next = reducer(BASE_STATE, {
      type: 'UPDATE_ASSIGNMENT',
      payload: { index: 0, updates: { endDate: '2025-09-10' } },
    });
    expect(next.schedule!.assignmentList[0].endDate).toBe('2025-09-10');
  });
  it('does nothing for out-of-bounds index', () => {
    const next = reducer(BASE_STATE, {
      type: 'UPDATE_ASSIGNMENT',
      payload: { index: 99, updates: { worker: 'w002' } },
    });
    expect(next.schedule!.assignmentList[0].worker).toBe('w001');
  });
});

// ── DELETE_ASSIGNMENT ─────────────────────────────────────────────────────────

describe('DELETE_ASSIGNMENT', () => {
  it('removes the assignment at the given index', () => {
    const next = reducer(BASE_STATE, { type: 'DELETE_ASSIGNMENT', payload: 0 });
    expect(next.schedule!.assignmentList).toHaveLength(0);
  });
  it('clears selectedAssignmentIndex', () => {
    const state = { ...BASE_STATE, selectedAssignmentIndex: 0 };
    const next = reducer(state, { type: 'DELETE_ASSIGNMENT', payload: 0 });
    expect(next.selectedAssignmentIndex).toBeNull();
  });
});

// ── Undo/redo bookkeeping (RECORD/CONSUME) ──────────────────────────────────

describe('RECORD_UNDO_ENTRY / CONSUME_UNDO_ENTRY / CONSUME_REDO_ENTRY', () => {
  const ENTRY: UndoEntry = { kind: 'planRange', before: { startDate: '2025-01-01', endDate: '2025-01-31' }, after: { startDate: '2025-02-01', endDate: '2025-02-28' } };

  it('RECORD_UNDO_ENTRY appends to myPendingUndo and clears myPendingRedo', () => {
    const state = { ...BASE_STATE, myPendingRedo: [ENTRY] };
    const next = reducer(state, { type: 'RECORD_UNDO_ENTRY', payload: ENTRY });
    expect(next.myPendingUndo).toEqual([ENTRY]);
    expect(next.myPendingRedo).toEqual([]);
  });

  it('RECORD_UNDO_ENTRY caps at MAX_UNDO_STACK', () => {
    const many = Array.from({ length: 100 }, () => ENTRY);
    const state = { ...BASE_STATE, myPendingUndo: many };
    const next = reducer(state, { type: 'RECORD_UNDO_ENTRY', payload: ENTRY });
    expect(next.myPendingUndo).toHaveLength(100);
  });

  it('CONSUME_UNDO_ENTRY moves the most recent entry from myPendingUndo to myPendingRedo', () => {
    const other: UndoEntry = { ...ENTRY, before: { startDate: '2025-03-01', endDate: '2025-03-31' } };
    const state = { ...BASE_STATE, myPendingUndo: [ENTRY, other] };
    const next = reducer(state, { type: 'CONSUME_UNDO_ENTRY' });
    expect(next.myPendingUndo).toEqual([ENTRY]);
    expect(next.myPendingRedo).toEqual([other]);
  });

  it('CONSUME_UNDO_ENTRY does nothing when myPendingUndo is empty', () => {
    const next = reducer(BASE_STATE, { type: 'CONSUME_UNDO_ENTRY' });
    expect(next).toBe(BASE_STATE);
  });

  it('CONSUME_REDO_ENTRY moves the most recent entry from myPendingRedo to myPendingUndo', () => {
    const state = { ...BASE_STATE, myPendingRedo: [ENTRY] };
    const next = reducer(state, { type: 'CONSUME_REDO_ENTRY' });
    expect(next.myPendingRedo).toEqual([]);
    expect(next.myPendingUndo).toEqual([ENTRY]);
  });
});

// ── SET_WORKER_VIEW_FILTER ────────────────────────────────────────────────────

describe('SET_WORKER_VIEW_FILTER', () => {
  it('merges partial filter', () => {
    const next = reducer(BASE_STATE, {
      type: 'SET_WORKER_VIEW_FILTER',
      payload: { barName: 'Module A' },
    });
    expect(next.workerViewFilter.barName).toBe('Module A');
    expect(next.workerViewFilter.moduleIds).toEqual([]);
  });
  it('sets moduleIds', () => {
    const next = reducer(BASE_STATE, {
      type: 'SET_WORKER_VIEW_FILTER',
      payload: { moduleIds: ['wt001', 'wt002'] },
    });
    expect(next.workerViewFilter.moduleIds).toEqual(['wt001', 'wt002']);
  });
  it('sets date range', () => {
    const next = reducer(BASE_STATE, {
      type: 'SET_WORKER_VIEW_FILTER',
      payload: { startDate: '2025-09-01', endDate: '2025-09-15' },
    });
    expect(next.workerViewFilter.startDate).toBe('2025-09-01');
    expect(next.workerViewFilter.endDate).toBe('2025-09-15');
  });
});

// ── SET_MODULE_VIEW_FILTER ────────────────────────────────────────────────────

describe('SET_MODULE_VIEW_FILTER', () => {
  it('merges partial filter', () => {
    const next = reducer(BASE_STATE, {
      type: 'SET_MODULE_VIEW_FILTER',
      payload: { workerIds: ['w001'] },
    });
    expect(next.moduleViewFilter.workerIds).toEqual(['w001']);
    expect(next.moduleViewFilter.fabIds).toEqual([]);
  });
});

// ── Dialog open/close ─────────────────────────────────────────────────────────

describe('Dialog actions', () => {
  it('OPEN_TASK_ADD_DIALOG sets isTaskAddDialogOpen true', () => {
    const next = reducer(BASE_STATE, { type: 'OPEN_TASK_ADD_DIALOG' });
    expect(next.isTaskAddDialogOpen).toBe(true);
  });
  it('CLOSE_TASK_ADD_DIALOG sets isTaskAddDialogOpen false', () => {
    const state = { ...BASE_STATE, isTaskAddDialogOpen: true };
    const next = reducer(state, { type: 'CLOSE_TASK_ADD_DIALOG' });
    expect(next.isTaskAddDialogOpen).toBe(false);
  });
  it('OPEN_FILE_DIALOG sets isFileOpenDialogOpen true', () => {
    const next = reducer(BASE_STATE, { type: 'OPEN_FILE_DIALOG' });
    expect(next.isFileOpenDialogOpen).toBe(true);
  });
  it('OPEN_NEW_SCHEDULE_DIALOG sets isNewScheduleDialogOpen true', () => {
    const next = reducer(BASE_STATE, { type: 'OPEN_NEW_SCHEDULE_DIALOG' });
    expect(next.isNewScheduleDialogOpen).toBe(true);
  });
});

// ── SET_ERROR ─────────────────────────────────────────────────────────────────

describe('SET_ERROR', () => {
  it('sets errorMessage', () => {
    const next = reducer(BASE_STATE, { type: 'SET_ERROR', payload: 'Something went wrong' });
    expect(next.errorMessage).toBe('Something went wrong');
  });
  it('clears errorMessage with null', () => {
    const state = { ...BASE_STATE, errorMessage: 'error' };
    const next = reducer(state, { type: 'SET_ERROR', payload: null });
    expect(next.errorMessage).toBeNull();
  });
});

// ── ADD_WORKFLOW_TASKS ────────────────────────────────────────────────────────

describe('ADD_WORKFLOW_TASKS', () => {
  it('adds new workflow tasks', () => {
    const newTask = { id: 'wt002', name: 'Module B', workflow: 'wf_std', phaseTaskList: [] };
    const next = reducer(BASE_STATE, { type: 'ADD_WORKFLOW_TASKS', payload: [newTask] });
    expect(next.schedule!.workflowTaskList).toHaveLength(2);
    expect(next.schedule!.workflowTaskList[1].id).toBe('wt002');
  });
  it('ignores duplicate IDs', () => {
    const dupTask = { id: 'wt001', name: 'Module A Dup', workflow: 'wf_std', phaseTaskList: [] };
    const next = reducer(BASE_STATE, { type: 'ADD_WORKFLOW_TASKS', payload: [dupTask] });
    expect(next.schedule!.workflowTaskList).toHaveLength(1);
  });
});

// ── Live collaboration session ─────────────────────────────────────────────

describe('SET_SESSION', () => {
  it('sets the session', () => {
    const session = { id: 's1', name: 'Test Session', role: 'edit' as const, connectionStatus: 'connecting' as const, participants: [] };
    const next = reducer(BASE_STATE, { type: 'SET_SESSION', payload: session });
    expect(next.session).toEqual(session);
  });

  it('clears the session', () => {
    const state = { ...BASE_STATE, session: { id: 's1', name: 'Test Session', role: 'edit' as const, connectionStatus: 'connected' as const, participants: [] } };
    const next = reducer(state, { type: 'SET_SESSION', payload: null });
    expect(next.session).toBeNull();
  });
});

describe('SET_SESSION_BASELINE', () => {
  it('replaces schedule/envConfig/currentView, resets undo/redo and selection', () => {
    const ENTRY: UndoEntry = { kind: 'planRange', before: { startDate: '2025-01-01', endDate: '2025-01-31' }, after: { startDate: '2025-02-01', endDate: '2025-02-28' } };
    const state = {
      ...BASE_STATE,
      myPendingUndo: [ENTRY],
      myPendingRedo: [ENTRY],
      selectedAssignmentIndex: 0,
      selectedUnavailableInfo: { workerId: 'w001', startDate: '2025-09-01', endDate: '2025-09-02' },
    };
    const newSchedule = { ...EMPTY_SCHEDULE, planRange: { startDate: '2026-01-01', endDate: '2026-01-31' } };
    const next = reducer(state, { type: 'SET_SESSION_BASELINE', payload: { schedule: newSchedule, envConfig: EMPTY_ENV, currentView: 'device' } });
    expect(next.schedule?.planRange).toEqual(newSchedule.planRange);
    expect(next.currentView).toBe('device');
    expect(next.myPendingUndo).toEqual([]);
    expect(next.myPendingRedo).toEqual([]);
    expect(next.selectedAssignmentIndex).toBeNull();
    expect(next.selectedUnavailableInfo).toBeNull();
  });
});

describe('SET_SESSION_CONNECTION_STATUS', () => {
  it('updates connectionStatus on an existing session', () => {
    const state = { ...BASE_STATE, session: { id: 's1', name: 'Test Session', role: 'edit' as const, connectionStatus: 'connecting' as const, participants: [] } };
    const next = reducer(state, { type: 'SET_SESSION_CONNECTION_STATUS', payload: 'connected' });
    expect(next.session?.connectionStatus).toBe('connected');
  });

  it('is a no-op when there is no session', () => {
    const next = reducer(BASE_STATE, { type: 'SET_SESSION_CONNECTION_STATUS', payload: 'connected' });
    expect(next.session).toBeNull();
  });
});

describe('SET_SESSION_PARTICIPANTS', () => {
  it('updates participants on an existing session', () => {
    const state = { ...BASE_STATE, session: { id: 's1', name: 'Test Session', role: 'edit' as const, connectionStatus: 'connected' as const, participants: [] } };
    const participants = [{ id: 'p1', name: 'Alice', role: 'edit' as const }];
    const next = reducer(state, { type: 'SET_SESSION_PARTICIPANTS', payload: participants });
    expect(next.session?.participants).toEqual(participants);
  });
});

describe('OPEN_SESSION_DIALOG / CLOSE_SESSION_DIALOG', () => {
  it('opens the requested dialog and closes to null', () => {
    const opened = reducer(BASE_STATE, { type: 'OPEN_SESSION_DIALOG', payload: 'join' });
    expect(opened.sessionDialog).toBe('join');
    const closed = reducer(opened, { type: 'CLOSE_SESSION_DIALOG' });
    expect(closed.sessionDialog).toBeNull();
  });

  it('switches straight between kinds', () => {
    const create = reducer(BASE_STATE, { type: 'OPEN_SESSION_DIALOG', payload: 'create' });
    expect(create.sessionDialog).toBe('create');
    const update = reducer(create, { type: 'OPEN_SESSION_DIALOG', payload: 'update' });
    expect(update.sessionDialog).toBe('update');
  });
});

describe('SET_SESSION_NAME', () => {
  it('updates the name on an existing session', () => {
    const state = { ...BASE_STATE, session: { id: 's1', name: 'Old Name', role: 'edit' as const, connectionStatus: 'connected' as const, participants: [] } };
    const next = reducer(state, { type: 'SET_SESSION_NAME', payload: 'New Name' });
    expect(next.session?.name).toBe('New Name');
  });

  it('is a no-op when there is no session', () => {
    const next = reducer(BASE_STATE, { type: 'SET_SESSION_NAME', payload: 'New Name' });
    expect(next.session).toBeNull();
  });
});

// ── Assignment _id backfill ───────────────────────────────────────────────────

describe('Assignment _id backfill', () => {
  it('LOAD_FILES assigns _id to every assignment that lacks one', () => {
    const schedule = { ...EMPTY_SCHEDULE, assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0] }] };
    const next = reducer(BASE_STATE, {
      type: 'LOAD_FILES',
      payload: { schedule, envConfig: EMPTY_ENV, envPath: 'e.yaml', schedulePath: 's.yaml' },
    });
    expect(next.schedule?.assignmentList[0]._id).toEqual(expect.any(String));
  });

  it('LOAD_FILES preserves an existing _id instead of generating a new one', () => {
    const schedule = { ...EMPTY_SCHEDULE, assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0], _id: 'keep-me' }] };
    const next = reducer(BASE_STATE, {
      type: 'LOAD_FILES',
      payload: { schedule, envConfig: EMPTY_ENV, envPath: 'e.yaml', schedulePath: 's.yaml' },
    });
    expect(next.schedule?.assignmentList[0]._id).toBe('keep-me');
  });

  it('SET_SESSION_BASELINE assigns _id to every assignment that lacks one', () => {
    const schedule = { ...EMPTY_SCHEDULE, assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0] }] };
    const next = reducer(BASE_STATE, {
      type: 'SET_SESSION_BASELINE',
      payload: { schedule, envConfig: EMPTY_ENV, currentView: 'worker' },
    });
    expect(next.schedule?.assignmentList[0]._id).toEqual(expect.any(String));
  });

  it('MERGE_DATA assigns _id to newly merged-in assignments', () => {
    const state = { ...BASE_STATE, schedule: EMPTY_SCHEDULE };
    const incoming = { ...EMPTY_SCHEDULE, assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0], operationTask: 'wt001_p0_o0', worker: 'w002' }] };
    const next = reducer(state, { type: 'MERGE_DATA', payload: { schedule: incoming } });
    const merged = next.schedule?.assignmentList.find(a => a.worker === 'w002');
    expect(merged?._id).toEqual(expect.any(String));
  });

  // Cross-participant sync (RESTORE_ASSIGNMENT_FIELDS/REVERT_MERGE) and the
  // conflict-aware undo check both key on Assignment._id — for that to work
  // once forwarded to another participant, every client has to compute the
  // SAME id for the "same" baseline-loaded assignment on their own, with no
  // network coordination. That only holds if the id is deterministic from
  // the assignment's own content, not randomly minted per client.
  describe('_id is deterministic — same input, computed independently, same id', () => {
    it('two separate LOAD_FILES calls on identical data produce identical ids (simulating two different clients)', () => {
      const scheduleA = { ...EMPTY_SCHEDULE, assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0] }] };
      const scheduleB = { ...EMPTY_SCHEDULE, assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0] }] };
      const nextA = reducer(BASE_STATE, { type: 'LOAD_FILES', payload: { schedule: scheduleA, envConfig: EMPTY_ENV, envPath: 'e.yaml', schedulePath: 's.yaml' } });
      const nextB = reducer(BASE_STATE, { type: 'LOAD_FILES', payload: { schedule: scheduleB, envConfig: EMPTY_ENV, envPath: 'e.yaml', schedulePath: 's.yaml' } });
      expect(nextA.schedule?.assignmentList[0]._id).toBe(nextB.schedule?.assignmentList[0]._id);
    });

    it('two separate SET_SESSION_BASELINE applications of the identical baseline (creator + a joiner) produce identical ids', () => {
      const baselineA = { ...EMPTY_SCHEDULE, assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0] }] };
      const baselineB = { ...EMPTY_SCHEDULE, assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0] }] };
      const creator = reducer(BASE_STATE, { type: 'SET_SESSION_BASELINE', payload: { schedule: baselineA, envConfig: EMPTY_ENV, currentView: 'worker' } });
      const joiner = reducer(BASE_STATE, { type: 'SET_SESSION_BASELINE', payload: { schedule: baselineB, envConfig: EMPTY_ENV, currentView: 'worker' } });
      expect(creator.schedule?.assignmentList[0]._id).toBe(joiner.schedule?.assignmentList[0]._id);
    });

    it('different assignments (different worker/task/dates) get different ids', () => {
      const schedule = {
        ...EMPTY_SCHEDULE,
        assignmentList: [
          { ...EMPTY_SCHEDULE.assignmentList[0], worker: 'w001' },
          { ...EMPTY_SCHEDULE.assignmentList[0], worker: 'w002' },
        ],
      };
      const next = reducer(BASE_STATE, { type: 'LOAD_FILES', payload: { schedule, envConfig: EMPTY_ENV, envPath: 'e.yaml', schedulePath: 's.yaml' } });
      const [id1, id2] = next.schedule!.assignmentList.map(a => a._id);
      expect(id1).not.toBe(id2);
    });

    it('true duplicates (identical worker/task/dates twice) still get distinct ids, deterministically by order', () => {
      const schedule = {
        ...EMPTY_SCHEDULE,
        assignmentList: [
          { ...EMPTY_SCHEDULE.assignmentList[0] },
          { ...EMPTY_SCHEDULE.assignmentList[0] },
        ],
      };
      const nextA = reducer(BASE_STATE, { type: 'LOAD_FILES', payload: { schedule: { ...schedule, assignmentList: schedule.assignmentList.map(a => ({ ...a })) }, envConfig: EMPTY_ENV, envPath: 'e.yaml', schedulePath: 's.yaml' } });
      const nextB = reducer(BASE_STATE, { type: 'LOAD_FILES', payload: { schedule: { ...schedule, assignmentList: schedule.assignmentList.map(a => ({ ...a })) }, envConfig: EMPTY_ENV, envPath: 'e.yaml', schedulePath: 's.yaml' } });
      const idsA = nextA.schedule!.assignmentList.map(a => a._id);
      const idsB = nextB.schedule!.assignmentList.map(a => a._id);
      expect(idsA[0]).not.toBe(idsA[1]); // distinct within one load
      expect(idsA).toEqual(idsB); // but still identical across independent loads of the same data
    });
  });

  it('LOAD_FILES keeps schedule and savedScheduleRef pointing at the same object (dirty-check invariant)', () => {
    const schedule = { ...EMPTY_SCHEDULE, assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0] }] };
    const next = reducer(BASE_STATE, {
      type: 'LOAD_FILES',
      payload: { schedule, envConfig: EMPTY_ENV, envPath: 'e.yaml', schedulePath: 's.yaml' },
    });
    expect(next.schedule).toBe(next.savedScheduleRef);
  });

  it('SET_SESSION_BASELINE keeps schedule and savedScheduleRef pointing at the same object (dirty-check invariant)', () => {
    const schedule = { ...EMPTY_SCHEDULE, assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0] }] };
    const next = reducer(BASE_STATE, {
      type: 'SET_SESSION_BASELINE',
      payload: { schedule, envConfig: EMPTY_ENV, currentView: 'worker' },
    });
    expect(next.schedule).toBe(next.savedScheduleRef);
  });
});

// ── Trip _id backfill ─────────────────────────────────────────────────────────

describe('Trip _id backfill', () => {
  const tripSchedule = (): ScheduleData => ({
    ...EMPTY_SCHEDULE,
    assignmentList: [{ ...EMPTY_SCHEDULE.assignmentList[0] }],
    tripList: [
      { _id: '', worker: 'w1', startDate: '2025-09-07', endDate: '2025-09-13', region: 'r2', planFlexibility: 'Flexible' },
      { _id: '', worker: 'w1', startDate: '2025-09-07', endDate: '2025-09-20', region: 'r2', planFlexibility: 'Fixed' },
    ],
  });
  const expectedIds = ['trip:w1:r2:2025-09-07', 'trip:w1:r2:2025-09-07~2'];

  it('LOAD_FILES assigns deterministic trip ids and keeps schedule === savedScheduleRef', () => {
    const next = reducer(BASE_STATE, {
      type: 'LOAD_FILES',
      payload: { schedule: tripSchedule(), envConfig: EMPTY_ENV, envPath: 'e.yaml', schedulePath: 's.yaml' },
    });
    expect(next.schedule?.tripList?.map(t => t._id)).toEqual(expectedIds);
    expect(next.schedule).toBe(next.savedScheduleRef);
  });

  it('SET_SESSION_BASELINE assigns deterministic trip ids and keeps schedule === savedScheduleRef', () => {
    const next = reducer(BASE_STATE, {
      type: 'SET_SESSION_BASELINE',
      payload: { schedule: tripSchedule(), envConfig: EMPTY_ENV, currentView: 'worker' },
    });
    expect(next.schedule?.tripList?.map(t => t._id)).toEqual(expectedIds);
    expect(next.schedule).toBe(next.savedScheduleRef);
  });

  it('leaves tripList absent when the schedule has none', () => {
    const next = reducer(BASE_STATE, {
      type: 'LOAD_FILES',
      payload: { schedule: { ...EMPTY_SCHEDULE }, envConfig: EMPTY_ENV, envPath: 'e.yaml', schedulePath: 's.yaml' },
    });
    expect(next.schedule?.tripList).toBeUndefined();
    expect('tripList' in next.schedule!).toBe(false);
  });
});

// ── Undo/redo revert-vehicle actions (RESTORE_ASSIGNMENT_FIELDS,
// REMOVE_WORKFLOW_TASKS_BY_ID, RESTORE_WORKER_UNAVAILABLE_DATES, REVERT_MERGE) ──
// These are dispatched only by undoEntries.ts's buildRevertAction, but the
// reducer cases themselves had no direct coverage — only indirect coverage
// via undoEntries.test.ts asserting buildRevertAction *constructs* them.

describe('RESTORE_ASSIGNMENT_FIELDS', () => {
  it('restores multiple assignments to different field values, leaving other assignments and other fields untouched', () => {
    const schedule: ScheduleData = {
      ...EMPTY_SCHEDULE,
      assignmentList: [
        { _id: 'a1', worker: 'w001', operationTask: 'wt001_p0_o0', startDate: '2025-09-01', endDate: '2025-09-05', planFlexibility: 'Reluctant', workDateList: [] },
        { _id: 'a2', worker: 'w001', operationTask: 'wt001_p0_o0', startDate: '2025-09-06', endDate: '2025-09-07', planFlexibility: 'Reluctant', workDateList: [] },
        { _id: 'a3', worker: 'w001', operationTask: 'wt001_p0_o0', startDate: '2025-09-08', endDate: '2025-09-09', planFlexibility: 'Reluctant', workDateList: [] },
      ],
    };
    const state = { ...BASE_STATE, schedule };
    const next = reducer(state, {
      type: 'RESTORE_ASSIGNMENT_FIELDS',
      payload: [
        { assignmentId: 'a1', updates: { planFlexibility: 'Flexible' } },
        { assignmentId: 'a2', updates: { planFlexibility: 'Fixed' } },
      ],
    });
    expect(next.schedule!.assignmentList.find(a => a._id === 'a1')?.planFlexibility).toBe('Flexible');
    expect(next.schedule!.assignmentList.find(a => a._id === 'a2')?.planFlexibility).toBe('Fixed');
    // Untouched assignment keeps its original value
    expect(next.schedule!.assignmentList.find(a => a._id === 'a3')?.planFlexibility).toBe('Reluctant');
    // Other fields on the touched assignments are untouched
    expect(next.schedule!.assignmentList.find(a => a._id === 'a1')?.startDate).toBe('2025-09-01');
    expect(next.schedule!.assignmentList.find(a => a._id === 'a2')?.startDate).toBe('2025-09-06');
  });
});

describe('REMOVE_WORKFLOW_TASKS_BY_ID', () => {
  it('removes only the targeted workflow task by id', () => {
    const schedule: ScheduleData = {
      ...EMPTY_SCHEDULE,
      workflowTaskList: [
        ...EMPTY_SCHEDULE.workflowTaskList,
        { id: 'wt002', name: 'Module B', workflow: 'wf_std', phaseTaskList: [] },
      ],
    };
    const state = { ...BASE_STATE, schedule };
    const next = reducer(state, { type: 'REMOVE_WORKFLOW_TASKS_BY_ID', payload: ['wt002'] });
    expect(next.schedule!.workflowTaskList).toHaveLength(1);
    expect(next.schedule!.workflowTaskList[0].id).toBe('wt001');
  });
});

describe('RESTORE_WORKER_UNAVAILABLE_DATES', () => {
  it('restores one worker\'s unavailableDates, leaving other workers untouched', () => {
    const envConfig: EnvConfig = {
      ...EMPTY_ENV,
      workerList: [
        { id: 'w001', name: 'Worker One', unavailableDates: [{ single: { days: ['2025-09-01'] } }] },
        { id: 'w002', name: 'Worker Two', unavailableDates: [{ single: { days: ['2025-09-05'] } }] },
      ],
    };
    const state = { ...BASE_STATE, envConfig };
    const next = reducer(state, {
      type: 'RESTORE_WORKER_UNAVAILABLE_DATES',
      payload: { workerId: 'w001', unavailableDates: [{ single: { days: ['2025-09-10'] } }] },
    });
    expect(next.envConfig!.workerList.find(w => w.id === 'w001')?.unavailableDates).toEqual([{ single: { days: ['2025-09-10'] } }]);
    expect(next.envConfig!.workerList.find(w => w.id === 'w002')?.unavailableDates).toEqual([{ single: { days: ['2025-09-05'] } }]);
  });
});

describe('REVERT_MERGE', () => {
  it('removes exactly the targeted workflow tasks, assignments, and envConfig ids across multiple lists', () => {
    const schedule: ScheduleData = {
      ...EMPTY_SCHEDULE,
      workflowTaskList: [
        ...EMPTY_SCHEDULE.workflowTaskList,
        { id: 'wt002', name: 'Module B', workflow: 'wf_std', phaseTaskList: [] },
        { id: 'wt003', name: 'Module C', workflow: 'wf_std', phaseTaskList: [] },
      ],
      assignmentList: [
        { _id: 'a1', worker: 'w001', operationTask: 'wt001_p0_o0', startDate: '2025-09-01', endDate: '2025-09-05', planFlexibility: 'Flexible', workDateList: [] },
        { _id: 'a2', worker: 'w002', operationTask: 'wt001_p0_o0', startDate: '2025-09-06', endDate: '2025-09-07', planFlexibility: 'Flexible', workDateList: [] },
      ],
    };
    const envConfig: EnvConfig = {
      ...EMPTY_ENV,
      fabList: [...EMPTY_ENV.fabList, { id: 'fab2', name: 'Fab 2', unavailableDates: [] }],
      workerList: [
        ...EMPTY_ENV.workerList,
        { id: 'w002', name: 'Worker Two', unavailableDates: [] },
      ],
    };
    const state = { ...BASE_STATE, schedule, envConfig };
    const next = reducer(state, {
      type: 'REVERT_MERGE',
      payload: {
        workflowTaskIds: ['wt002'],
        assignmentIds: ['a2'],
        envConfigIds: { fabList: ['fab2'], workerList: ['w002'] },
      },
    });
    // Targeted items removed
    expect(next.schedule!.workflowTaskList.some(wt => wt.id === 'wt002')).toBe(false);
    expect(next.schedule!.assignmentList.some(a => a._id === 'a2')).toBe(false);
    expect(next.envConfig!.fabList.some(f => f.id === 'fab2')).toBe(false);
    expect(next.envConfig!.workerList.some(w => w.id === 'w002')).toBe(false);
    // Untargeted items in the same lists survive
    expect(next.schedule!.workflowTaskList.some(wt => wt.id === 'wt001')).toBe(true);
    expect(next.schedule!.workflowTaskList.some(wt => wt.id === 'wt003')).toBe(true);
    expect(next.schedule!.assignmentList.some(a => a._id === 'a1')).toBe(true);
    expect(next.envConfig!.fabList.some(f => f.id === 'fab1')).toBe(true);
    expect(next.envConfig!.workerList.some(w => w.id === 'w001')).toBe(true);
  });
});

// ── UPSERT_TRIP / DELETE_TRIP ─────────────────────────────────────────────────

describe('UPSERT_TRIP / DELETE_TRIP', () => {
  const trip = (over: Partial<Trip> = {}): Trip => ({
    _id: 'trip:w001:r1:2025-09-01', worker: 'w001', startDate: '2025-09-01', endDate: '2025-09-10',
    region: 'r1', planFlexibility: 'Flexible', ...over,
  });
  const withTrips = (tripList?: Trip[]): AppState => ({
    ...BASE_STATE,
    schedule: tripList ? { ...EMPTY_SCHEDULE, tripList } : EMPTY_SCHEDULE,
  });

  it('appends a new trip, creating the list when missing, with a new schedule object', () => {
    const next = reducer(BASE_STATE, { type: 'UPSERT_TRIP', payload: trip() });
    expect(next.schedule).not.toBe(BASE_STATE.schedule);
    expect(next.schedule!.tripList).toEqual([trip()]);
    expect(BASE_STATE.schedule!.tripList).toBeUndefined();
  });

  it('replaces the trip with the same _id in place (position kept)', () => {
    const t1 = trip();
    const t2 = trip({ _id: 'trip:w001:r2:2025-09-20', region: 'r2', startDate: '2025-09-20', endDate: '2025-09-25' });
    const state = withTrips([t1, t2]);
    const edited = trip({ endDate: '2025-09-15', planFlexibility: 'Fixed' });
    const next = reducer(state, { type: 'UPSERT_TRIP', payload: edited });
    expect(next.schedule!.tripList).toEqual([edited, t2]);
    expect(next.schedule).not.toBe(state.schedule);
  });

  it('appends when the _id differs', () => {
    const t1 = trip();
    const t2 = trip({ _id: 'trip:w001:r1:2025-09-20', startDate: '2025-09-20', endDate: '2025-09-25' });
    const next = reducer(withTrips([t1]), { type: 'UPSERT_TRIP', payload: t2 });
    expect(next.schedule!.tripList).toEqual([t1, t2]);
  });

  it('ignores invalid trips (start >= end, empty worker or region) and a missing schedule', () => {
    const state = withTrips([trip()]);
    expect(reducer(state, { type: 'UPSERT_TRIP', payload: trip({ startDate: '2025-09-10', endDate: '2025-09-10' }) })).toBe(state);
    expect(reducer(state, { type: 'UPSERT_TRIP', payload: trip({ startDate: '2025-09-11', endDate: '2025-09-10' }) })).toBe(state);
    expect(reducer(state, { type: 'UPSERT_TRIP', payload: trip({ worker: '' }) })).toBe(state);
    expect(reducer(state, { type: 'UPSERT_TRIP', payload: trip({ region: '' }) })).toBe(state);
    expect(reducer(state, { type: 'UPSERT_TRIP', payload: trip({ _id: '' }) })).toBe(state);
    const noSchedule = { ...BASE_STATE, schedule: null };
    expect(reducer(noSchedule, { type: 'UPSERT_TRIP', payload: trip() })).toBe(noSchedule);
  });

  it('ignores a trip with a malformed (5-digit-year) date and a null payload', () => {
    const state = withTrips([trip()]);
    expect(reducer(state, { type: 'UPSERT_TRIP', payload: trip({ endDate: '20255-09-30' }) })).toBe(state);
    expect(reducer(state, { type: 'UPSERT_TRIP', payload: trip({ startDate: '20255-09-01', endDate: '20255-09-30' }) })).toBe(state);
    expect(reducer(state, { type: 'UPSERT_TRIP', payload: null as unknown as Trip })).toBe(state);
  });

  it('DELETE_TRIP removes by id, and is a no-op when the id is absent', () => {
    const t1 = trip();
    const t2 = trip({ _id: 'trip:w001:r1:2025-09-20', startDate: '2025-09-20', endDate: '2025-09-25' });
    const state = withTrips([t1, t2]);
    const next = reducer(state, { type: 'DELETE_TRIP', payload: t1._id });
    expect(next.schedule!.tripList).toEqual([t2]);
    expect(next.schedule).not.toBe(state.schedule);
    expect(reducer(state, { type: 'DELETE_TRIP', payload: 'nope' })).toBe(state);
    expect(reducer(BASE_STATE, { type: 'DELETE_TRIP', payload: 'nope' })).toBe(BASE_STATE);
    const noSchedule = { ...BASE_STATE, schedule: null };
    expect(reducer(noSchedule, { type: 'DELETE_TRIP', payload: 'x' })).toBe(noSchedule);
  });
});
