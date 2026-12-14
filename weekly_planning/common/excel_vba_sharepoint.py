"""Run Excel VBA macros without depending on a GUI executable's standard streams."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from common import excel_vba_worker
from common.plan_settings import Settings
from update_schedule.workbook_store import PublicationOutcomeUnknown, WorkbookStoreError


class ExcelVbaError(WorkbookStoreError):
    def __init__(
        self, message: str, *, publication_status: str, worker_stopped: bool, excel_stopped: bool,
        macro_result: dict[str, Any] | None = None,
    ) -> None:
        """保存結果とワーカー・Excelの終了確認結果を保持する。"""
        super().__init__(message)
        self.publication_status = publication_status
        self.worker_stopped = worker_stopped
        self.excel_stopped = excel_stopped
        self.macro_result = macro_result


class ExcelVbaPreSaveError(ExcelVbaError):
    pass


class ExcelVbaPublicationUnknown(ExcelVbaError, PublicationOutcomeUnknown):
    pass


class ExcelVbaVerificationError(ExcelVbaPublicationUnknown):
    pass


@dataclass(frozen=True)
class ExcelMacroResult:
    data: dict[str, Any]


@dataclass(frozen=True)
class ExcelWorkbookInfo:
    name: str
    extension: str
    sheet_names: tuple[str, ...]
    has_vba: bool


@dataclass(frozen=True)
class ExcelSheetSaveResult:
    target_sheet_changed: bool
    auto_save_was_on: bool


def _macro_result(raw: object) -> dict[str, Any]:
    """マクロのJSON文字列を読み込み、共通の結果項目を検証する。"""
    if not isinstance(raw, str):
        raise ValueError("Macro did not return a JSON string")
    data: Any = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Macro result must be a JSON object")
    ok, status = data.get("ok"), data.get("status")
    if type(ok) is not bool or status not in ("ok", "error", "unknown"):
        raise ValueError("Macro result has invalid ok or status")
    if ok != (status == "ok"):
        raise ValueError("Macro result has inconsistent ok and status")
    if not isinstance(data.get("error_code"), str) or not isinstance(data.get("message"), str):
        raise ValueError("Macro result has invalid error_code or message")
    return data


def _excel_stopped(directory: Path) -> tuple[bool, str, bool]:
    """識別情報からExcelを終了確認し、結果・エラー文・識別情報の有無を返す。"""
    path = directory / excel_vba_worker.EXCEL_FILE
    try:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return True, "", False
        identity: Any = json.loads(text)
        if not isinstance(identity, dict) or identity.get("state") != "started":
            raise ValueError("Excel was starting but its process identity was not recorded")
        pid, created = identity.get("pid"), identity.get("created")
        if (
            type(pid) is not int or not 0 < pid <= 0xFFFFFFFF
            or type(created) is not int or not 0 < created <= 0xFFFFFFFFFFFFFFFF
        ):
            raise ValueError("Invalid Excel process identity")
        excel_vba_worker.ensure_excel_stopped(pid, created)
        return True, "", True
    except (OSError, ValueError, RuntimeError) as error:
        return False, f"Excel終了を確認できません。手動で確認し、再実行しないでください: {error}", True


class ExcelComRunner:
    def __init__(self, settings: Settings) -> None:
        """マクロブック、表示設定、タイムアウトを設定から取得する。"""
        self.macro_path = settings.excel_macro_path
        self.visible = settings.excel_visible
        self.timeout = settings.excel_timeout_seconds

    @staticmethod
    def _workbook_info(data: dict[str, Any]) -> ExcelWorkbookInfo:
        name, extension = data.get("name"), data.get("extension")
        sheet_names, has_vba = data.get("sheet_names"), data.get("has_vba")
        if (
            not isinstance(name, str) or not name or Path(name).name != name
            or "/" in name or "\\" in name
            or extension not in (".xlsx", ".xlsm")
            or Path(name).suffix.casefold() != extension
            or not isinstance(sheet_names, list) or not sheet_names
            or not all(isinstance(item, str) and item for item in sheet_names)
            or len(set(sheet_names)) != len(sheet_names)
            or type(has_vba) is not bool
        ):
            raise ExcelVbaPreSaveError(
                "Invalid workbook information returned by Excel",
                publication_status="error", worker_stopped=True, excel_stopped=True,
                macro_result=data,
            )
        return ExcelWorkbookInfo(name, extension, tuple(sheet_names), has_vba)

    def inspect(self, url: str) -> ExcelWorkbookInfo:
        return self._workbook_info(self.run_macro("Inspect", url).data)

    def save_copy_as_local(self, url: str, destination: Path) -> ExcelWorkbookInfo:
        return self._workbook_info(
            self.run_macro("SaveCopyAsLocal", url, str(destination)).data
        )

    def save_sheet_and_verify(
        self, url: str, result_path: Path, sheet_name: str, reference_path: Path,
        expected: ExcelWorkbookInfo,
    ) -> ExcelSheetSaveResult:
        """取得時コピーと比較し、対象シートを保存するマクロを呼び出す。"""
        if not isinstance(url, str) or not url.strip():
            raise ValueError("SharePoint URL is required")
        if not isinstance(sheet_name, str) or not sheet_name:
            raise ValueError("Target sheet name is required")
        if not isinstance(result_path, Path) or not isinstance(reference_path, Path):
            raise ValueError("Workbook paths must be Path objects")
        if (
            not isinstance(expected, ExcelWorkbookInfo)
            or not isinstance(expected.name, str) or not expected.name
            or expected.extension not in (".xlsx", ".xlsm")
            or not isinstance(expected.sheet_names, tuple) or not expected.sheet_names
            or not all(isinstance(name, str) and name for name in expected.sheet_names)
            or type(expected.has_vba) is not bool
        ):
            raise ValueError("Invalid expected workbook information")
        expectation_json = json.dumps({
            "name": expected.name,
            "extension": expected.extension,
            "sheet_names": expected.sheet_names,
            "has_vba": expected.has_vba,
        }, ensure_ascii=True, allow_nan=False)
        result = self.run_macro(
            "SaveWorkbookAndVerify", url, str(result_path), sheet_name, str(reference_path),
            expectation_json,
        ).data
        changed = result.get("target_sheet_changed")
        auto_save_was_on = result.get("auto_save_was_on")
        auto_save_restored = result.get("auto_save_restored")
        if (
            type(changed) is not bool or type(auto_save_was_on) is not bool
            or type(auto_save_restored) is not bool
            or auto_save_restored != auto_save_was_on
            or result.get("save_completed") is not True
        ):
            raise ExcelVbaPublicationUnknown(
                "Invalid sheet save result", publication_status="unknown", worker_stopped=True,
                excel_stopped=True, macro_result=result,
            )
        return ExcelSheetSaveResult(
            target_sheet_changed=changed, auto_save_was_on=auto_save_was_on,
        )

    def run_macro(self, name: str, *arguments: object) -> ExcelMacroResult:
        """専用ワーカーでマクロを実行し、結果とプロセス終了を確認する。"""
        if name not in (
            "Inspect", "SaveCopyAsLocal", "SaveWorkbookAndVerify", "TestSaveAndEnableAutoSave",
        ):
            raise ValueError(f"Unsupported Excel macro: {name}")
        if not self.macro_path.is_file():
            raise ExcelVbaPreSaveError(
                f"Macro workbook not found: {self.macro_path}", publication_status="error",
                worker_stopped=True, excel_stopped=True,
            )
        if arguments and isinstance(arguments[0], str):
            try:
                url = unquote(arguments[0], encoding="utf-8", errors="strict")
            except UnicodeDecodeError as error:
                raise ExcelVbaPreSaveError(
                    "SharePoint URL contains invalid UTF-8 percent encoding",
                    publication_status="error", worker_stopped=True, excel_stopped=True,
                ) from error
            arguments = (url, *arguments[1:])
        request = {
            "name": name, "arguments": arguments,
            "macro_path": str(self.macro_path.resolve()), "visible": self.visible,
        }
        # Validate before launching a process, so serialization failures are pre-save.
        try:
            json.dumps(request, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ExcelVbaPreSaveError(
                f"Invalid macro arguments: {error}", publication_status="error",
                worker_stopped=True, excel_stopped=True,
            ) from error

        try:
            directory = Path(tempfile.mkdtemp(prefix="plan_assist_excel_"))
        except OSError as error:
            raise ExcelVbaPreSaveError(
                f"Cannot create Excel worker directory: {error}", publication_status="error",
                worker_stopped=True, excel_stopped=True,
            ) from error
        process: subprocess.Popen[Any] | None = None
        worker_stopped = True
        excel_stopped = True
        status = "error"
        data: dict[str, Any] | None = None
        try:
            try:
                excel_vba_worker.write_json(directory / excel_vba_worker.REQUEST_FILE, request)
            except OSError as error:
                raise ExcelVbaPreSaveError(
                    f"Cannot write Excel worker request: {error}", publication_status="error",
                    worker_stopped=True, excel_stopped=True,
                ) from error
            command = [sys.executable]
            if getattr(sys, "frozen", False):
                command.append("--excel-vba-worker")
            else:
                command.extend(["-m", "common.excel_vba_worker"])
            command.append(str(directory))
            try:
                process = subprocess.Popen(
                    command, cwd=str(Path(__file__).resolve().parents[1]),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except OSError as error:
                raise ExcelVbaPreSaveError(
                    f"Cannot start Excel worker: {error}", publication_status="error",
                    worker_stopped=True, excel_stopped=True,
                ) from error

            failure = ""
            worker_stopped = False
            try:
                exit_code = process.wait(timeout=self.timeout)
                worker_stopped = True
                if exit_code != 0:
                    failure = f"Excel worker exited with code {exit_code}"
            except (subprocess.TimeoutExpired, OSError) as error:
                if isinstance(error, subprocess.TimeoutExpired):
                    failure = f"Excel worker timed out after {self.timeout} seconds"
                else:
                    failure = f"Cannot wait for Excel worker: {error}"
                try:
                    process.kill()
                    process.wait(timeout=5)
                    worker_stopped = True
                except (OSError, subprocess.TimeoutExpired) as error:
                    failure += f"; worker termination could not be confirmed: {error}"

            excel_stopped, cleanup_error, identity_present = _excel_stopped(directory) if worker_stopped else (
                False, f"ワーカーの終了を確認できません。手動で確認し、再実行しないでください: {directory}", False
            )
            status = "unknown" if name in (
                "SaveWorkbookAndVerify", "TestSaveAndEnableAutoSave",
            ) else "error"
            if not failure:
                try:
                    response: Any = json.loads(
                        (directory / excel_vba_worker.RESULT_FILE).read_text(encoding="utf-8")
                    )
                    if not isinstance(response, dict) or response.get("phase") not in (
                        "before_macro", "macro_started"
                    ):
                        raise ValueError("Invalid worker response")
                    if response["phase"] == "macro_started" and not identity_present:
                        excel_stopped = False
                        cleanup_error = (
                            "Excelの識別情報がありません。手動で確認し、再実行しないでください"
                        )
                    errors = response.get("cleanup_errors")
                    if not isinstance(errors, list) or not all(isinstance(item, str) for item in errors):
                        raise ValueError("Invalid worker cleanup response")
                    worker_error = response.get("error")
                    if worker_error is not None:
                        if not isinstance(worker_error, str) or not worker_error:
                            raise ValueError("Invalid worker error")
                        failure = worker_error
                        if response["phase"] == "before_macro":
                            status = "error"
                    else:
                        if response["phase"] != "macro_started":
                            raise ValueError("Worker result without a macro call")
                        data = _macro_result(response.get("result"))
                        status = data["status"]
                        if status != "ok":
                            failure = f"{data['error_code']}: {data['message']}"
                    if errors:
                        failure = "; ".join(filter(None, (failure, *errors)))
                except (OSError, UnicodeDecodeError, ValueError) as error:
                    failure = f"Invalid or missing worker result: {error}"
            if cleanup_error:
                failure = "; ".join(filter(None, (failure, cleanup_error)))
            if failure:
                error_type = ExcelVbaPublicationUnknown if status == "unknown" else (
                    ExcelVbaPreSaveError if status == "error" else ExcelVbaError
                )
                raise error_type(
                    failure, publication_status=status, worker_stopped=worker_stopped,
                    excel_stopped=excel_stopped, macro_result=data,
                )
            if data is None:
                raise RuntimeError("Excel worker completed without a result")
            return ExcelMacroResult(data)
        finally:
            if worker_stopped:
                active = sys.exc_info()[1]
                try:
                    shutil.rmtree(directory)
                except OSError as error:
                    message = f"Cannot remove Excel worker directory {directory}: {error}"
                    if isinstance(active, ExcelVbaError):
                        raise type(active)(
                            f"{active}; {message}", publication_status=active.publication_status,
                            worker_stopped=active.worker_stopped, excel_stopped=active.excel_stopped,
                            macro_result=active.macro_result,
                        ) from active
                    error_type = ExcelVbaPublicationUnknown if status == "unknown" else (
                        ExcelVbaPreSaveError if status == "error" else ExcelVbaError
                    )
                    raise error_type(
                        message, publication_status=status, worker_stopped=worker_stopped,
                        excel_stopped=excel_stopped, macro_result=data,
                    ) from error
