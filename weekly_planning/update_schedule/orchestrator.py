from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Protocol

from common import plan_settings, week_folders
from common.excel_vba_sharepoint import (
    ExcelComRunner,
    ExcelVbaError,
    ExcelVbaPreSaveError,
)
from update_schedule.paths import ApplicationPaths
from update_schedule.macro import publish_macro
from update_schedule import problem_messages
from update_schedule.run_state import (
    InvalidStateTransitionError,
    RunDirectory,
    RunDirectoryMutex,
    RunStateError,
    StateUnknownError,
    UpdateStateStore,
    UpdateStatus,
    select_latest_run,
    validate_run_inputs,
)
from update_schedule.workbook_store import (
    FileSystemWorkbookStore,
    FileSystemWorkbookTarget,
    PublicationOutcomeUnknown,
    SharePointWorkbookTarget,
    WorkbookStore,
    WorkbookTarget,
)
from update_schedule.workbook_compare import compare_workbooks_ignoring_copy_changes


class ReceiveResultLike(Protocol):
    status: str


class WriteResultLike(Protocol):
    output_path: Path
    warning_count: int
    conflict_count: int
    problems: tuple


@dataclass(frozen=True)
class ExistingTools:
    receive_result: Callable[..., ReceiveResultLike]
    create_flexible_schedule: Callable[..., None]
    write_su_others: Callable[..., WriteResultLike]


@dataclass(frozen=True)
class UpdateResult:
    status: Literal["completed", "not_finished", "already_applied"]
    run_directory: Path
    workbook_path: Path | str
    warning_count: int
    conflict_count: int
    warnings: tuple[str, ...]
    problems: tuple[str, ...] = ()          # 3-3が上書きした内容・反映できなかった内容（日本語）
    problem_log: Path | None = None


class ToolLoadError(RunStateError):
    """Raised when an existing workflow script cannot be loaded."""


class PostPublishStateError(RunStateError):
    """Raised when publication succeeded but applied state could not be recorded."""


class RecoveryError(RunStateError):
    """Raised when processing failed and the workbook/state could not be safely restored."""


def _load_module(module_name: str, script_path: Path):
    if not script_path.is_file():
        raise ToolLoadError(f"Required workflow script not found: {script_path}")
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ToolLoadError(f"Cannot create a module loader for {script_path}")

    module = importlib.util.module_from_spec(spec)
    previous_module = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as error:
        if previous_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous_module
        raise ToolLoadError(f"Cannot load workflow script {script_path}: {error}") from error
    return module


def load_existing_tools(application_directory: Path) -> ExistingTools:
    """アプリ配置ディレクトリにある3-1〜3-3の既存関数APIを読み込む。"""
    application_directory = Path(application_directory)
    if (application_directory / "weekly_planning" / "common").is_dir():
        application_directory = application_directory / "weekly_planning"
    receive_module = _load_module(
        "_update_schedule_receive_from_timefold",
        application_directory
        / "3-1receive_from_timefold"
        / "receive_from_timefold.py",
    )
    extract_module = _load_module(
        "_update_schedule_extract_flexible_schedule",
        application_directory
        / "3-2extract_flexible_schedule"
        / "extract_flexible_schedule.py",
    )
    write_module = _load_module(
        "_update_schedule_write_su_others",
        application_directory / "3-3write_su_others" / "write_su_others.py",
    )
    for module, attribute, script in (
        (receive_module, "receive_result", "3-1"),
        (extract_module, "create_flexible_schedule", "3-2"),
        (write_module, "write_su_others", "3-3"),
    ):
        if not callable(getattr(module, attribute, None)):
            raise ToolLoadError(
                f"{script} script does not expose callable {attribute}: "
                f"{module.__file__}"
            )
    return ExistingTools(
        receive_result=receive_module.receive_result,
        create_flexible_schedule=extract_module.create_flexible_schedule,
        write_su_others=write_module.write_su_others,
    )


def _validate_run_id(run: RunDirectory) -> None:
    try:
        info = json.loads(run.run_info.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RunStateError(
            f"Cannot read valid run_info.json at {run.run_info}: {error}"
        ) from error
    run_id = info.get("runId") if isinstance(info, dict) else None
    if not isinstance(run_id, str) or not run_id.strip():
        raise RunStateError(
            f"run_info.json must contain a non-empty runId for 3-1: {run.run_info}"
        )


def _same_bytes(first: Path, second: Path) -> bool:
    with first.open("rb") as left, second.open("rb") as right:
        while True:
            left_chunk = left.read(1024 * 1024)
            right_chunk = right.read(1024 * 1024)
            if left_chunk != right_chunk:
                return False
            if not left_chunk:
                return True


def _require_output(path: Path, label: str) -> None:
    if not path.is_file():
        raise RunStateError(f"{label} was not generated: {path}")


def _require_target_sheet(path: Path, sheet_name: str) -> None:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, keep_links=False)
    try:
        if sum(sheet.title == sheet_name for sheet in workbook.worksheets) != 1:
            raise RunStateError(f"Target worksheet {sheet_name!r} not found: {path}")
    finally:
        workbook.close()


def _restore_after_failure(
    store: WorkbookStore,
    lock: object,
    state: UpdateStateStore,
    original_error: Exception,
) -> None:
    try:
        store.release(lock, published=False)
    except Exception as restore_error:
        raise RecoveryError(
            f"{original_error}; failed to restore the workbook lock. "
            f"Inspect the selected workbook and its _SU_Others.xlsx lock file: "
            f"{restore_error}"
        ) from original_error

    try:
        current = state.read()
        if current is UpdateStatus.IN_PROGRESS:
            state.mark_ready_after_restore(workbook_restored=True)
        elif current is not UpdateStatus.READY:
            raise InvalidStateTransitionError(
                f"Restored workbook but state remains {current.value}"
            )
    except Exception as state_error:
        raise RecoveryError(
            f"{original_error}; the workbook was restored, but the run state "
            f"could not be made safely retryable: {state_error}"
        ) from original_error


def _release_without_update(
    store: WorkbookStore,
    lock: object,
    reason: str,
    original_error: Exception | None = None,
) -> None:
    try:
        store.release(lock, published=False)
    except Exception as release_error:
        detail = f"{reason}; failed to restore the workbook lock: {release_error}"
        if original_error is not None:
            detail = f"{original_error}; {detail}"
        raise RecoveryError(detail) from original_error or release_error


def run_update(
    paths: ApplicationPaths,
    selected_workbook: str | Path,
    *,
    store: WorkbookStore | None = None,
    vba_runner: ExcelComRunner | None = None,
    tools: ExistingTools | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> UpdateResult:
    """対象回をロックし、既存3-1〜3-3を実行してブックを公開する。"""
    paths.prepare()
    macro_warning = publish_macro(paths.application_directory)
    run = select_latest_run(paths.work_directory)
    with RunDirectoryMutex(run.directory):
        return _run_update_locked(
            paths,
            selected_workbook,
            run,
            store,
            vba_runner,
            tools,
            on_stage,
            macro_warning,
        )


def _run_update_locked(
    paths: ApplicationPaths,
    selected_workbook: str | Path,
    run: RunDirectory,
    store: WorkbookStore | None,
    vba_runner: ExcelComRunner | None,
    tools: ExistingTools | None,
    on_stage: Callable[[str], None] | None,
    macro_warning: str | None,
) -> UpdateResult:
    """対象回のMutexを保持した状態で02処理を実行する。"""
    is_url = isinstance(selected_workbook, str) and selected_workbook.casefold().startswith(
        "https://"
    )
    if vba_runner is not None and (not is_url or store is not None):
        raise RunStateError("Excel VBA requires a SharePoint URL and no workbook store")
    if is_url:
        assert isinstance(selected_workbook, str)
        workbook_reference: Path | str = selected_workbook
    else:
        workbook_reference = Path(selected_workbook)

    state = UpdateStateStore(run)
    if vba_runner is not None:
        status = state.read()
        if status is UpdateStatus.APPLIED:
            return UpdateResult("already_applied", run.directory, workbook_reference, 0, 0, ())
        if status is not UpdateStatus.READY:
            raise StateUnknownError(
                f"Run is {status.value}; automatic recovery is disabled: {run.status_file}"
            )
        settings = plan_settings.load(path=paths.config_file)
        sheet_name = settings.text("su_sheet", "予定表_2026")
        lock = None
    else:
        sheet_name = None
        if is_url:
            assert isinstance(selected_workbook, str)
            if store is None:
                raise RunStateError("SharePoint workbook requires a SharePoint store")
            target: WorkbookTarget = SharePointWorkbookTarget(selected_workbook)
        else:
            target = FileSystemWorkbookTarget(Path(selected_workbook))
            workbook_reference = target.path

        store = store or FileSystemWorkbookStore()
        workbook_name = store.workbook_name(target)
        validate_run_inputs(run, selected_workbook, resolved_name=workbook_name)
        _validate_run_id(run)
        tools = tools or load_existing_tools(paths.application_directory)
        lock = store.acquire(target)
        try:
            status = state.read()
        except Exception as error:
            _release_without_update(
                store, lock, "Run state is unknown; update was not started", error
            )
            raise

        if status is UpdateStatus.APPLIED:
            _release_without_update(
                store, lock, "Run was already applied; update was not started"
            )
            return UpdateResult(
                status="already_applied",
                run_directory=run.directory,
                workbook_path=workbook_reference,
                warning_count=0,
                conflict_count=0,
                warnings=(),
            )
        if status is UpdateStatus.IN_PROGRESS:
            _release_without_update(
                store, lock, "Run is in_progress; automatic recovery is disabled"
            )
            raise StateUnknownError(
                f"Run is in_progress; automatic recovery is disabled: "
                f"{state.run.status_file}"
            )
        if status is not UpdateStatus.READY:
            _release_without_update(
                store, lock, f"Run state is {status.value}; update was not started"
            )
            raise StateUnknownError(
                f"Run has an unknown state; automatic recovery is disabled: "
                f"{state.run.status_file}"
            )

    release_attempted = False
    workbook_restored = False
    in_progress = False
    save_attempted = False
    ready_attempted = False
    worker_operation_active = False
    expected_result: Path | None = None
    try:
        state.archive_intermediates()
        state.mark_in_progress()
        in_progress = True
        warnings: list[str] = []
        if vba_runner is not None:
            assert isinstance(selected_workbook, str) and sheet_name is not None
            worker_operation_active = True
            inspected = vba_runner.inspect(selected_workbook)
            worker_operation_active = False
            validate_run_inputs(run, selected_workbook, resolved_name=inspected.name)
            _validate_run_id(run)
            tools = tools or load_existing_tools(paths.application_directory)
            suffix = inspected.extension
            work_copy = run.steps / f"02_SU_Others{suffix}"
            worker_operation_active = True
            expected_info = vba_runner.save_copy_as_local(selected_workbook, work_copy)
            worker_operation_active = False
            if expected_info != inspected:
                raise RunStateError("Workbook information changed during retrieval")
            _require_output(work_copy, "SharePoint workbook copy")
            reference_copy = run.workbook_for_suffix(suffix)
            _require_target_sheet(reference_copy, sheet_name)
            _require_target_sheet(work_copy, sheet_name)
            changed = compare_workbooks_ignoring_copy_changes(reference_copy, work_copy)["changed"]
        else:
            assert store is not None and lock is not None
            suffix = Path(workbook_name).suffix.casefold()
            work_copy = run.steps / f"02_SU_Others{suffix}"
            store.download_locked(lock, work_copy)
            reference_copy = run.workbook_for_suffix(suffix)
            warnings: list[str] = [macro_warning] if macro_warning else []
            changed = not _same_bytes(reference_copy, work_copy)
        if changed:
            warnings.append(
                f"{reference_copy} と {work_copy} の内容が異なります。"
                "自動計画中にブックが編集された可能性があります。"
            )

        if on_stage is not None:
            on_stage("結果取得中")
        receive_result = tools.receive_result(
            run_info_path=run.run_info,
            output_dir=run.steps,
            config_path=paths.config_file,
            watch_seconds=0,
        )
        if receive_result.status == "not_finished":
            if vba_runner is None:
                assert store is not None and lock is not None
                release_attempted = True
                store.release(lock, published=False)
                workbook_restored = True
            try:
                ready_attempted = True
                if vba_runner is not None:
                    state.mark_ready_after_no_change(change_confirmed_absent=True)
                else:
                    state.mark_ready_after_restore(workbook_restored=True)
            except Exception as error:
                raise RecoveryError(
                    f"Run is not finished and no result was published, but "
                    f"the state could not be reset to ready: {error}"
                ) from error
            return UpdateResult(
                status="not_finished",
                run_directory=run.directory,
                workbook_path=workbook_reference,
                warning_count=0,
                conflict_count=0,
                warnings=tuple(warnings),
            )
        if receive_result.status != "completed":
            raise RunStateError(
                f"3-1 returned an unsupported status: {receive_result.status!r}"
            )
        schedule_path = run.steps / "04_Schedule.yaml"
        env_path = run.steps / "04_EnvConfig.yaml"
        _require_output(schedule_path, "3-1 Schedule")
        _require_output(env_path, "3-1 EnvConfig")

        if on_stage is not None:
            on_stage("FlexibleSchedule生成中")
        flexible_schedule = run.steps / "FlexibleSchedule.yaml"
        tools.create_flexible_schedule(
            schedule_path=schedule_path,
            env_path=env_path,
            output_path=flexible_schedule,
        )
        _require_output(flexible_schedule, "3-2 FlexibleSchedule")

        if on_stage is not None:
            on_stage("Excel反映中")
        previous = week_folders.previous_week(paths.work_directory, run.directory.name)
        start_status = week_folders.read_status(run.directory)
        if "previous_week" in start_status:
            previous_name = start_status["previous_week"]
            if previous_name is None:
                previous = None
            elif (isinstance(previous_name, str) and len(previous_name) == 8
                  and previous_name.isdigit() and previous_name < run.directory.name):
                previous = paths.work_directory / previous_name
            else:
                raise RunStateError(f"Invalid previous_week in StartSchedule status: {previous_name!r}")
        previous_inputs = week_folders.previous_week_inputs(previous) if previous is not None else None
        if previous is not None and previous_inputs is None:
            raise RunStateError(f"Previous flexible schedule inputs are unavailable: {previous}")
        sheet_argument = {"sheet": sheet_name} if vba_runner is not None else {}
        expected_result = run.result_for_suffix(suffix)
        write_result = tools.write_su_others(
            schedule_path=flexible_schedule,
            env_path=env_path,
            su_others_path=work_copy,
            output_dir=run.output,
            flexible_work_path=run.flexible_work,
            write_report=False,
            output_name=expected_result.name,
            previous_flexible_path=previous_inputs[0] if previous_inputs is not None else None,
            previous_env_path=previous_inputs[1] if previous_inputs is not None else None,
            **sheet_argument,
        )
        if Path(write_result.output_path).resolve() != expected_result.resolve():
            raise RunStateError(
                f"3-3 returned an unexpected workbook path: "
                f"{write_result.output_path}; expected {expected_result}"
            )
        _require_output(expected_result, "3-3 rewritten workbook")
        if write_result.warning_count < 0 or write_result.conflict_count < 0:
            raise RunStateError("3-3 returned negative warning/conflict counts")
        # 競合があっても反映は止めない。内容は画面とstepsのログに残す。
        problems = tuple(problem_messages.message(p) for p in getattr(write_result, "problems", ()))
        problem_log = None
        if problems:
            try:
                problem_log = problem_messages.write_log(run.steps, problems, str(workbook_reference))
            except OSError as error:
                warnings.append(f"反映エラーのログを保存できませんでした: {error}")

        if vba_runner is not None:
            assert isinstance(selected_workbook, str) and sheet_name is not None
            save_attempted = True
            worker_operation_active = True
            save_result = vba_runner.save_sheet_and_verify(
                selected_workbook, expected_result, sheet_name, work_copy, expected_info
            )
            worker_operation_active = False
            if save_result.target_sheet_changed:
                warnings.append(
                    "取得後に対象シートが変更された可能性があります。"
                    "変更内容は統合せず、結果シートに差し替えました。"
                )
        else:
            assert store is not None and lock is not None
            store.publish(lock, expected_result)
    except Exception as error:
        if vba_runner is not None:
            if ready_attempted or not in_progress:
                raise
            stopped = (
                error.worker_stopped and error.excel_stopped
                if isinstance(error, ExcelVbaError)
                else not worker_operation_active
            )
            no_change = not save_attempted or (
                isinstance(error, ExcelVbaPreSaveError) and error.publication_status == "error"
            )
            if stopped and no_change:
                try:
                    state.mark_ready_after_no_change(change_confirmed_absent=True)
                except Exception as state_error:
                    raise RecoveryError(
                        f"{error}; no workbook change was confirmed, but ready "
                        f"could not be recorded: {state_error}"
                    ) from error
            else:
                detail = (
                    f"{error}; do not retry automatically. Inspect URL={workbook_reference}, "
                    f"result={expected_result}, state={state.run.status_file}"
                )
                if isinstance(error, ExcelVbaError):
                    detail += (
                        f"; publication_status={error.publication_status}, "
                        f"worker_stopped={error.worker_stopped}, excel_stopped={error.excel_stopped}"
                    )
                    if error.macro_result is not None:
                        detail += f", save_completed={error.macro_result.get('save_completed')}"
                    raise type(error)(
                        detail, publication_status=error.publication_status,
                        worker_stopped=error.worker_stopped, excel_stopped=error.excel_stopped,
                        macro_result=error.macro_result,
                    ) from error
                raise StateUnknownError(detail) from error
            raise
        if isinstance(error, PublicationOutcomeUnknown):
            raise
        if release_attempted:
            if workbook_restored:
                raise
            raise RecoveryError(
                f"{error}; workbook restoration was attempted but its outcome "
                "is unknown. Do not retry automatically."
            ) from error
        release_attempted = True
        assert store is not None and lock is not None
        _restore_after_failure(store, lock, state, error)
        raise

    try:
        state.mark_applied()
    except Exception as error:
        inspect_target = (
            f"result {expected_result}" if vba_runner is not None else "the locked workbook"
        )
        raise PostPublishStateError(
            f"Workbook was published to {workbook_reference}, but recording applied state "
            f"failed and its state is unknown. Do not retry automatically; inspect "
            f"{state.run.status_file} and {inspect_target}. Cause: {error}"
        ) from error

    if vba_runner is None:
        assert store is not None and lock is not None
        try:
            store.release(lock, published=True)
        except Exception as error:
            warnings.append(
                "反映は完了しましたが、ロックファイルを解除できませんでした。"
                "対象と同じ場所の _SU_Others.xlsx と反映先を確認してください。"
                f"原因: {error}"
            )

    return UpdateResult(
        status="completed",
        run_directory=run.directory,
        workbook_path=workbook_reference,
        warning_count=write_result.warning_count,
        conflict_count=write_result.conflict_count,
        warnings=tuple(warnings),
        problems=problems,
        problem_log=problem_log,
    )