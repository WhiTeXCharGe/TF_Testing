import { EnvConfig, Operation } from '../types/envConfig';

/**
 * The EnvConfig operation behind an operation task, looked up the way the
 * solver does it (ScheduleParser.java): the task's own workflow first, since
 * two workflows may reuse an operation id with different limits, then any
 * workflow that has the id.
 */
export function findOperation(
  envConfig: EnvConfig,
  workflowId: string | undefined,
  operationId: string,
): Operation | undefined {
  const inWorkflow = (workflows: EnvConfig['workflowList']) =>
    workflows.flatMap(wf => wf.phaseList).flatMap(ph => ph.operationList).find(op => op.id === operationId);
  return inWorkflow(envConfig.workflowList.filter(wf => wf.id === workflowId)) ?? inWorkflow(envConfig.workflowList);
}

/** A worker limit counts only when it is a positive number; 0 or absent means "not set". */
export function workerLimit(value: unknown): number | undefined {
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}
