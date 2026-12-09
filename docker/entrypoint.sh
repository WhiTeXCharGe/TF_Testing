#!/usr/bin/env bash
# Container entrypoint for the Timefold solver (web/Timefold version).
#
# Flow:
#   1. Validate /work/input/EnvConfig.yaml + Schedule.yaml
#   2. Copy Schedule.yaml → /work/output/result_Schedule.yaml (solver mutates in place)
#   3. Run solver (optional /work/input/SolverParams.yaml → TF_PARAMS_FILE; TF_* env vars are inherited)
#      It also writes /work/output/trip_warnings.txt when the trip_list has warnings.
#   4. Maintain /work/status/<RUN_ID>.json with full spec schema throughout
#
# Cancel = SIGTERM (docker stop, ACA Job stop)
#   → writes status=Cancelled, exits 143
set -euo pipefail

RUN_ID="${RUN_ID:-local-$(date +%Y%m%d_%H%M%S)}"
INPUT_DIR="${INPUT_DIR:-/work/input}"
OUTPUT_DIR="${OUTPUT_DIR:-/work/output}"
STATUS_DIR="${STATUS_DIR:-/work/status}"
# Exported so the java solver process (which writes its own progress updates
# into STATUS_FILE while solving — see solver.StatusReporter.writeRunningStatus)
# resolves the same run/paths as this script.
export RUN_ID INPUT_DIR OUTPUT_DIR STATUS_DIR

ENV_FILE="${INPUT_DIR}/EnvConfig.yaml"
SCHED_FILE_IN="${INPUT_DIR}/Schedule.yaml"
SCHED_FILE_OUT="${OUTPUT_DIR}/result_Schedule.yaml"
STATUS_FILE="${STATUS_DIR}/${RUN_ID}.json"

mkdir -p "${STATUS_DIR}"

# ─── helpers ─────────────────────────────────────────────────────────────────

now_iso() { date -u +%Y-%m-%dT%H:%M:%S.000Z; }
STARTED_AT="$(now_iso)"

# Atomic write: write to .tmp then rename so readers never see partial JSON.
_write_json() {
  local tmp="${STATUS_FILE}.tmp"
  cat > "${tmp}"
  mv -f "${tmp}" "${STATUS_FILE}"
}

write_running() {
  local stage="${1:-1}" progress="${2:-0}"
  _write_json <<EOF
{
  "runId":      "${RUN_ID}",
  "status":     "Running",
  "stage":      ${stage},
  "progress":   ${progress},
  "startedAt":  "${STARTED_AT}",
  "updatedAt":  "$(now_iso)",
  "finishedAt": null,
  "error":      null,
  "output":     null
}
EOF
}

write_completed() {
  _write_json <<EOF
{
  "runId":      "${RUN_ID}",
  "status":     "Completed",
  "stage":      1,
  "progress":   1,
  "startedAt":  "${STARTED_AT}",
  "updatedAt":  "$(now_iso)",
  "finishedAt": "$(now_iso)",
  "error":      null,
  "output":     "${SCHED_FILE_OUT}"
}
EOF
}

write_failed() {
  # write_failed <error_type> <message> <stage_or_null>
  local err_type="$1"
  local err_msg="$2"
  local stage="${3:-null}"
  local msg_escaped
  msg_escaped=$(printf '%s' "${err_msg}" | sed 's/\\/\\\\/g; s/"/\\"/g')
  _write_json <<EOF
{
  "runId":      "${RUN_ID}",
  "status":     "Failed",
  "stage":      ${stage},
  "progress":   0,
  "startedAt":  "${STARTED_AT}",
  "updatedAt":  "$(now_iso)",
  "finishedAt": "$(now_iso)",
  "error":      {"type": "${err_type}", "message": "${msg_escaped}"},
  "output":     null
}
EOF
}

write_cancelled() {
  local stage="${CURRENT_STAGE:-1}" progress="${CURRENT_PROGRESS:-0}"
  _write_json <<EOF
{
  "runId":      "${RUN_ID}",
  "status":     "Cancelled",
  "stage":      ${stage},
  "progress":   ${progress},
  "startedAt":  "${STARTED_AT}",
  "updatedAt":  "$(now_iso)",
  "finishedAt": "$(now_iso)",
  "error":      null,
  "output":     null
}
EOF
}

# ─── cancel handling ──────────────────────────────────────────────────────────

on_term() {
  echo "[entrypoint] caught SIGTERM — marking Cancelled" >&2
  write_cancelled
  if [[ -n "${SOLVER_PID:-}" ]] && kill -0 "${SOLVER_PID}" 2>/dev/null; then
    kill -TERM "${SOLVER_PID}" 2>/dev/null || true
  fi
  exit 143
}
trap on_term SIGTERM SIGINT

# ─── input validation ────────────────────────────────────────────────────────

if [[ ! -f "${ENV_FILE}" ]]; then
  write_failed "InvalidInputData" "EnvConfig.yaml not found at ${ENV_FILE}" "null"
  exit 2
fi
if [[ ! -f "${SCHED_FILE_IN}" ]]; then
  write_failed "InvalidInputData" "Schedule.yaml not found at ${SCHED_FILE_IN}" "null"
  exit 2
fi

# ─── prepare output copy ─────────────────────────────────────────────────────

mkdir -p "${OUTPUT_DIR}"

if ! cp -f "${SCHED_FILE_IN}" "${SCHED_FILE_OUT}"; then
  write_failed "OutputError" "Cannot create output file at ${SCHED_FILE_OUT}" "null"
  exit 3
fi

# ─── solver parameters ───────────────────────────────────────────────────────
# Optional /work/input/SolverParams.yaml (top-level map, e.g. "stage1_minutes: 30"). The java process reads it
# through TF_PARAMS_FILE. An explicitly set TF_PARAMS_FILE wins. Any TF_* variable of the container environment
# (TF_STAGE1_MINUTES, TF_STAGE2_ENABLED, ...) is inherited by java and beats the file; see README "Parameters".
PARAMS_FILE_IN="${INPUT_DIR}/SolverParams.yaml"
if [[ -z "${TF_PARAMS_FILE:-}" && -f "${PARAMS_FILE_IN}" ]]; then
  export TF_PARAMS_FILE="${PARAMS_FILE_IN}"
fi
if [[ -n "${TF_PARAMS_FILE:-}" ]]; then
  echo "[entrypoint] params file: ${TF_PARAMS_FILE}"
fi

# ─── solve ───────────────────────────────────────────────────────────────────

CURRENT_STAGE=1
CURRENT_PROGRESS=0
write_running 1 0
echo "[entrypoint] solve started (runId=${RUN_ID})"

# The solver writes its log files (score_progress.txt, solver_log.txt, *_score.txt, load_log.txt) into the working
# directory: run it from the output folder so they end up next to the result.
cd "${OUTPUT_DIR}"
java -Xms1g -Xmx"${JVM_MAX_HEAP:-6g}" \
     -cp '/app/lib/*' \
     com.yourorg.scheduler.Main \
     "${ENV_FILE}" \
     "${SCHED_FILE_OUT}" &
SOLVER_PID=$!
# "wait" returns the child's exit code; under "set -e" a bare wait would end the script on a non-zero code before
# write_failed runs, so the status would stay Running. A trapped SIGTERM still interrupts the wait and runs on_term.
wait "${SOLVER_PID}" && SOLVER_EXIT=0 || SOLVER_EXIT=$?

if [[ "${SOLVER_EXIT}" -eq 5 ]]; then
  # Main.EXIT_INVALID_INPUT: trip_validation=strict and the trip_list has problems; the solver wrote trip_warnings.txt
  write_failed "InvalidInputData" "trip_list invalid, see ${OUTPUT_DIR}/trip_warnings.txt" "null"
  exit 5
fi
if [[ "${SOLVER_EXIT}" -ne 0 ]]; then
  write_failed "SolverError" "solver exited with code ${SOLVER_EXIT}" "1"
  exit "${SOLVER_EXIT}"
fi

# ─── verify output ───────────────────────────────────────────────────────────

if [[ ! -f "${SCHED_FILE_OUT}" ]]; then
  write_failed "OutputError" "Solver finished but result_Schedule.yaml is missing at ${SCHED_FILE_OUT}" "1"
  exit 4
fi

# trip_warnings.txt is written by the solver next to the result, only when there is something to report.
if [[ -f "${OUTPUT_DIR}/trip_warnings.txt" ]]; then
  echo "[entrypoint] trip warnings: ${OUTPUT_DIR}/trip_warnings.txt"
fi

write_completed
echo "[entrypoint] done — result at ${SCHED_FILE_OUT}"
