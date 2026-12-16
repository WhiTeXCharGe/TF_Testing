from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from common.week_folders import RUN_INFO_FILE, UPDATE_STATUS_FILE


_DATE_FOLDER = re.compile(r"^\d{8}$")
_INTERMEDIATE_NAMES = (
    "02_SU_Others.xlsx",
    "02_SU_Others.xlsm",
    "04_Schedule.yaml",
    "04_EnvConfig.yaml",
    "FlexibleSchedule.yaml",
    "3-3_write_errors.txt",
    "02_SU_Others_rewritten.xlsx",   # written here by older versions
    "02_SU_Others_rewritten.xlsm",
)
RESULT_NAME = "result_SU_Others"     # the reflected workbook: output/result_SU_Others.xlsx|.xlsm
_RESULT_FILES = (f"{RESULT_NAME}.xlsx", f"{RESULT_NAME}.xlsm")


class RunStateError(RuntimeError):
    """Raised when a planning run cannot safely be selected or processed."""


class StateUnknownError(RunStateError):
    """Raised when persisted update state is missing in an unsafe context or invalid."""


class InvalidStateTransitionError(RunStateError):
    """Raised when a requested update-state transition is not permitted."""


class HistoryArchiveError(RunStateError):
    """Raised when intermediate files cannot be archived safely."""


class RunExecutionLockedError(RunStateError):
    """Raised when another 02_UpdateSchedule process already owns the selected run."""


class UpdateStatus(str, Enum):
    READY = "ready"
    IN_PROGRESS = "in_progress"
    APPLIED = "applied"


class RunDirectoryMutex:
    """同一PC・同一対象回だけを排他する非待機Windows名前付きMutex。"""

    _WAIT_OBJECT_0 = 0
    _WAIT_ABANDONED = 0x80
    _WAIT_TIMEOUT = 0x102

    def __init__(self, directory: Path) -> None:
        normalized = os.path.normcase(os.path.abspath(Path(directory).resolve()))
        digest = hashlib.sha256(normalized.encode("utf-16le")).hexdigest()
        self.name = f"Global\\PlanAssist.UpdateSchedule.{digest}"
        self._handle = None
        self._acquired = False

    def __enter__(self):
        if sys.platform != "win32":
            raise RunExecutionLockedError(
                "02_UpdateSchedule's run mutex requires Windows"
            )

        kernel32 = self._kernel32()
        ctypes.set_last_error(0)
        self._handle = kernel32.CreateMutexW(None, False, self.name)
        if not self._handle:
            error = ctypes.WinError(ctypes.get_last_error())
            raise RunExecutionLockedError(
                f"Cannot create update-run mutex {self.name}: {error}"
            )

        result = kernel32.WaitForSingleObject(self._handle, 0)
        if result in (self._WAIT_OBJECT_0, self._WAIT_ABANDONED):
            self._acquired = True
            return self
        if result == self._WAIT_TIMEOUT:
            error = RunExecutionLockedError(
                "Another 02_UpdateSchedule process is already running for the "
                "same Work run. Wait for it to finish, then retry."
            )
        else:
            wait_error = ctypes.WinError(ctypes.get_last_error())
            error = RunExecutionLockedError(
                f"Cannot acquire update-run mutex {self.name}: {wait_error}"
            )
        self.__exit__(type(error), error, None)
        raise error

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if self._handle:
            kernel32 = self._kernel32()
            failures = []
            try:
                if self._acquired and not kernel32.ReleaseMutex(self._handle):
                    failures.append(f"ReleaseMutex: {ctypes.WinError(ctypes.get_last_error())}")
            finally:
                if not kernel32.CloseHandle(self._handle):
                    failures.append(f"CloseHandle: {ctypes.WinError(ctypes.get_last_error())}")
                self._handle = None
                self._acquired = False
            if failures:
                details = "; ".join(failures)
                message = (
                    f"Cannot release update-run mutex {self.name}: {details}. "
                    "The update may have completed; check its state before retrying."
                )
                if exc_value is not None:
                    message = f"{exc_value}; {message}"
                raise RunStateError(message) from exc_value
        return False

    @staticmethod
    def _kernel32():
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_wchar_p,
        )
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = (
            ctypes.c_void_p,
            ctypes.c_ulong,
        )
        kernel32.WaitForSingleObject.restype = ctypes.c_ulong
        kernel32.ReleaseMutex.argtypes = (ctypes.c_void_p,)
        kernel32.ReleaseMutex.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.restype = ctypes.c_int
        return kernel32


@dataclass(frozen=True)
class RunDirectory:
    directory: Path

    @property
    def steps(self) -> Path:
        return self.directory / "steps"

    @property
    def output(self) -> Path:
        """対象回の出力フォルダ(反映結果のSU_Othersを置く場所)のパスを返す。"""
        return self.directory / "output"

    def result_for_suffix(self, suffix: str) -> Path:
        """指定された拡張子に対応する反映結果のブックのパスを返す。"""
        normalized_suffix = suffix.casefold()
        if normalized_suffix not in {".xlsx", ".xlsm"}:
            raise ValueError(f"Unsupported workbook extension: {suffix}")
        return self.output / f"{RESULT_NAME}{normalized_suffix}"

    @property
    def flexible_work(self) -> Path:
        """対象回のFlexibleWorkファイルのパスを返す。"""
        return self.steps / "FlexibleWork.yaml"

    @property
    def run_info(self) -> Path:
        """対象回のrun_info.jsonのパスを返す。"""
        return self.steps / RUN_INFO_FILE

    @property
    def env_config(self) -> Path:
        """対象回のEnvConfigファイルのパスを返す。"""
        return self.steps / "03_EnvConfig.yaml"

    @property
    def status_file(self) -> Path:
        """対象回の反映状態ファイルのパスを返す。"""
        return self.steps / UPDATE_STATUS_FILE

    def workbook_for_suffix(self, suffix: str) -> Path:
        """指定された拡張子に対応する自動計画開始時のブックコピーを返す。"""
        normalized_suffix = suffix.casefold()
        if normalized_suffix not in {".xlsx", ".xlsm"}:
            raise ValueError(f"Unsupported workbook extension: {suffix}")
        return self.directory / "input" / f"01_SU_Others{normalized_suffix}"


def _date_from_directory_name(name: str) -> datetime | None:
    """YYYYMMDD形式の名前を検証し、有効な日付ならdatetimeを返す。"""
    if not _DATE_FOLDER.fullmatch(name):
        return None
    try:
        parsed = datetime.strptime(name, "%Y%m%d")
    except ValueError:
        return None
    if f"{parsed.year:04d}{parsed.month:02d}{parsed.day:02d}" != name:
        return None
    return parsed


def select_latest_run(work_root: Path) -> RunDirectory:
    """Work直下からsteps/run_info.jsonを持つ最新の有効な日付フォルダを選ぶ。"""
    work_root = Path(work_root)
    if not work_root.is_dir():
        raise FileNotFoundError(f"Work directory not found: {work_root}")

    candidates: list[tuple[datetime, Path]] = []
    for entry in work_root.iterdir():
        if not entry.is_dir():
            continue
        run_date = _date_from_directory_name(entry.name)
        if run_date is not None and RunDirectory(entry).run_info.is_file():
            candidates.append((run_date, entry))

    if not candidates:
        raise RunStateError(
            f"No valid Work/YYYYMMDD run containing steps/run_info.json was found in {work_root}"
        )
    _, latest_directory = max(candidates, key=lambda candidate: candidate[0])
    return RunDirectory(latest_directory)


def _require_readable_file(path: Path, label: str) -> None:
    """必須ファイルが存在し、読み取り可能であることを確認する。"""
    if not path.is_file():
        raise RunStateError(f"Required {label} file not found: {path}")
    try:
        with path.open("rb") as input_file:
            input_file.read(1)
    except OSError as error:
        raise RunStateError(f"Cannot read {label} file {path}: {error}") from error


def validate_run_inputs(
    run: RunDirectory,
    selected_workbook: str | Path,
    *,
    resolved_name: str | None = None,
) -> None:
    """選択ブックと対象回の必須ファイル、形式、EnvConfig参照を検証する。"""
    remote_reference = isinstance(
        selected_workbook, str
    ) and selected_workbook.casefold().startswith("https://")
    workbook_name = resolved_name or Path(str(selected_workbook)).name
    suffix = Path(workbook_name).suffix.casefold()
    if suffix not in {".xlsx", ".xlsm"}:
        raise RunStateError(
            f"Selected workbook must have an .xlsx or .xlsm extension: "
            f"{workbook_name}"
        )
    if not remote_reference:
        local_workbook = Path(selected_workbook)
        if not local_workbook.is_absolute():
            raise RunStateError(
                f"Selected workbook path must be absolute: {local_workbook}"
            )
        _require_readable_file(local_workbook, "selected workbook")

    _require_readable_file(run.workbook_for_suffix(suffix), "initial workbook copy")
    _require_readable_file(run.flexible_work, "FlexibleWork")
    _require_readable_file(run.run_info, "run_info")
    _require_readable_file(run.env_config, "EnvConfig")

    try:
        info: Any = json.loads(run.run_info.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RunStateError(f"Cannot read valid run_info.json at {run.run_info}: {error}") from error
    if not isinstance(info, dict):
        raise RunStateError(f"run_info.json must contain a JSON object: {run.run_info}")

    env_file = info.get("envFile")
    if not isinstance(env_file, str) or not env_file.strip():
        raise RunStateError(
            f"run_info.json must specify envFile for {run.env_config}"
        )
    env_path = Path(env_file).expanduser()
    if not env_path.is_absolute():
        raise RunStateError(
            f"run_info.json envFile must be an absolute path: {env_file}"
        )
    if os.path.normcase(os.path.abspath(env_path)) != os.path.normcase(
        os.path.abspath(run.env_config)
    ):
        raise RunStateError(
            f"run_info.json envFile must refer to this run's EnvConfig: "
            f"expected {run.env_config}, got {env_path}"
        )


class UpdateStateStore:
    def __init__(self, run: RunDirectory) -> None:
        """状態を管理する対象回を設定する。"""
        self.run = run

    def read(self) -> UpdateStatus:
        """状態ファイルを検証して状態を返し、初回ならready相当を返す。"""
        path = self.run.status_file
        status_temps = self._status_temporary_files()
        if status_temps:
            names = ", ".join(item.name for item in status_temps)
            raise StateUnknownError(
                f"Uncommitted update_status temporary file(s) exist in "
                f"{self.run.steps}: {names}"
            )
        if path.is_symlink():
            raise StateUnknownError(
                f"update_status.json must not be a symbolic link: {path}"
            )
        if not path.exists():
            intermediates = self._intermediate_files()
            if intermediates:
                names = ", ".join(item.name for item in intermediates)
                raise StateUnknownError(
                    f"update_status.json is missing while intermediate files exist "
                    f"in {self.run.steps} or {self.run.output}: {names}"
                )
            return UpdateStatus.READY
        if not path.is_file():
            raise StateUnknownError(
                f"update_status.json exists but is not a regular file: {path}"
            )

        try:
            data: Any = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise StateUnknownError(
                f"Cannot read valid update_status.json at {path}: {error}"
            ) from error
        if not isinstance(data, dict) or not isinstance(data.get("status"), str):
            raise StateUnknownError(
                f"update_status.json has an unknown format: {path}"
            )
        try:
            return UpdateStatus(data["status"])
        except ValueError as error:
            raise StateUnknownError(
                f"update_status.json has an unknown status "
                f"{data['status']!r}: {path}"
            ) from error

    def mark_in_progress(self) -> None:
        """ready状態から処理中へ遷移し、状態を永続化する。"""
        current = self.read()
        if current is not UpdateStatus.READY:
            raise InvalidStateTransitionError(
                f"Cannot mark {current.value} run as in_progress"
            )
        self._write(UpdateStatus.IN_PROGRESS)

    def mark_ready_after_restore(self, *, workbook_restored: bool) -> None:
        """元ブックの復元を確認してから処理中状態をreadyへ戻す。"""
        if not workbook_restored:
            raise InvalidStateTransitionError(
                "Cannot mark the run ready because the original workbook was not restored"
            )
        self._mark_ready("after restore")

    def mark_ready_after_no_change(self, *, change_confirmed_absent: bool) -> None:
        """本処理による共有ブック変更がないことを確認してreadyへ戻す。"""
        if not change_confirmed_absent:
            raise InvalidStateTransitionError(
                "Cannot mark the run ready because absence of a workbook change "
                "was not confirmed"
            )
        self._mark_ready("after no change")

    def _mark_ready(self, reason: str) -> None:
        """処理中状態の共通検証を行い、readyへ戻して保存する。"""
        current = self.read()
        if current is not UpdateStatus.IN_PROGRESS:
            raise InvalidStateTransitionError(
                f"Cannot mark {current.value} run as ready {reason}"
            )
        self._write(UpdateStatus.READY)

    def mark_applied(self) -> None:
        """処理中状態を反映済みに遷移させ、状態を永続化する。"""
        current = self.read()
        if current is not UpdateStatus.IN_PROGRESS:
            raise InvalidStateTransitionError(
                f"Cannot mark {current.value} run as applied"
            )
        self._write(UpdateStatus.APPLIED)

    def archive_intermediates(self) -> Path | None:
        """ready状態で残っている02の途中成果物を一意なhistory先へ退避する。"""
        current = self.read()
        if current is not UpdateStatus.READY:
            raise InvalidStateTransitionError(
                f"Cannot archive intermediates for {current.value} run"
            )

        files = self._intermediate_files()
        if not files:
            return None

        history_directory = self.run.directory / "history"
        try:
            history_directory.mkdir(exist_ok=True)
            archive_directory = history_directory / (
                f"{datetime.now().strftime('%Y%m%dT%H%M%S%f')}_{uuid.uuid4().hex}"
            )
            archive_directory.mkdir()
        except OSError as error:
            raise HistoryArchiveError(
                f"Cannot create history archive under {history_directory}: {error}"
            ) from error

        try:
            for source in files:
                if source.is_symlink():
                    raise OSError(f"Refusing to archive a symbolic link: {source}")
                if not source.is_file():
                    raise OSError(
                        f"Refusing to archive a non-file intermediate: {source}"
                    )
                shutil.move(str(source), str(archive_directory / source.name))
        except OSError as error:
            raise HistoryArchiveError(
                f"Could not archive all intermediate files. Partial archive, if any, "
                f"is retained at {archive_directory}: {error}"
            ) from error
        return archive_directory

    def _write(self, status: UpdateStatus) -> None:
        """状態を同一フォルダの一時ファイル経由で安全に置き換えて保存する。"""
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.run.steps,
                prefix=".update_status.",
                suffix=".tmp",
                delete=False,
            ) as output_file:
                temporary_path = Path(output_file.name)
                json.dump(
                    {"status": status.value},
                    output_file,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                output_file.write("\n")
                output_file.flush()
                os.fsync(output_file.fileno())
            os.replace(temporary_path, self.run.status_file)
        except OSError as error:
            raise RunStateError(
                f"Cannot persist {status.value} state to {self.run.status_file}: {error}"
            ) from error
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _intermediate_files(self) -> list[Path]:
        """steps内とoutput内にある既知の02途中成果物を名前順で返す。"""
        candidates = [self.run.steps / name for name in _INTERMEDIATE_NAMES]
        candidates += [self.run.output / name for name in _RESULT_FILES]
        files = [path for path in candidates if path.exists() or path.is_symlink()]
        return sorted(files, key=lambda path: path.name.casefold())

    def _status_temporary_files(self) -> list[Path]:
        """状態書き込みの未完了を示す一時ファイルを名前順で返す。"""
        return sorted(
            self.run.steps.glob(".update_status.*.tmp"),
            key=lambda path: path.name.casefold(),
        )