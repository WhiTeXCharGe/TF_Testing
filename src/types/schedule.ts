export type PlanFlexibility = 'Flexible' | 'Reluctant' | 'Fixed';

export interface PlanRange {
  startDate: string; // YYYY-MM-DD
  endDate: string;
}

export interface WorkDate {
  date: string; // YYYY-MM-DD
  hour: number;
}

export interface Assignment {
  // Session-local stable identity (see src/utils/id.ts) — never read or
  // written by yamlService.ts, which only serializes the named fields
  // below; purely an in-memory concern for undo/redo conflict detection.
  _id?: string;
  worker: string;
  operationTask: string;
  startDate: string;
  endDate: string;
  workDateList: WorkDate[];
  planFlexibility: PlanFlexibility;
  description?: string;
}

// workload_hours is the canonical field (Timefold output)
// workload_days * HOURS_PER_DAY is the conversion for older YAMLs
export interface OperationTask {
  id: string;
  name?: string;
  description?: string;
  operation: string;
  workloadHours: number;
  // This task's own headcount limits (min_worker_num / max_worker_num). Absent
  // means the EnvConfig operation's limits apply.
  minWorkerNum?: number;
  maxWorkerNum?: number;
  // The soft "recommended" range, a separate pair the editor only carries through.
  recommendsWorkerMin?: number;
  recommendsWorkerMax?: number;
  colorCode?: string;
}

export interface PhaseTask {
  id: string;
  name?: string;
  description?: string;
  phase: string;
  startDate: string;
  endDate: string;
  operationTaskList: OperationTask[];
}

export interface WorkflowTask {
  id: string;
  name?: string;
  description?: string;
  // Absent on misc tasks (empty phaseTaskList) — misc_task_list no longer
  // carries a workflow, so only regular workflow_task_list entries set it.
  workflow?: string;
  fab?: string;
  region?: string;
  colorCode?: string;
  phaseTaskList: PhaseTask[];
}

// A stored FI/FO trip of one worker (Schedule.yaml `trip_list`).
export interface Trip {
  // Session-local, deterministic (see src/utils/tripIds.ts); never written to YAML.
  _id: string;
  worker: string;
  startDate: string; // FI, YYYY-MM-DD
  endDate: string;   // FO, YYYY-MM-DD
  region: string;
  planFlexibility: PlanFlexibility; // UI uses 'Fixed' | 'Flexible'
  description?: string;
}

export interface ScheduleData {
  planRange: PlanRange;
  workflowTaskList: WorkflowTask[];
  assignmentList: Assignment[];
  tripList?: Trip[];
}
