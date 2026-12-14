"""Run one Excel macro in an isolated process."""

from __future__ import annotations

import ctypes
import gc
import json
import os
import shutil
import sys
import tempfile
from ctypes import wintypes
from pathlib import Path
from typing import Any


REQUEST_FILE = "request.json"
RESULT_FILE = "result.json"
EXCEL_FILE = "excel.json"


def write_json(path: Path, value: object) -> None:
    """JSONを一時ファイルに書き込み、指定先へ原子的に置き換える。"""
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(value, output, ensure_ascii=False, allow_nan=False)
    os.replace(temporary, path)


def _kernel32() -> Any:
    """プロセスの識別・終了に必要なWindows APIを設定して返す。"""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
    )
    kernel.GetProcessTimes.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel.TerminateProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    return kernel


def _creation_time(kernel: Any, handle: int) -> int:
    """プロセスハンドルから作成時刻をFILETIME形式の整数で取得する。"""
    created, exited, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
    if not kernel.GetProcessTimes(
        handle, ctypes.byref(created), ctypes.byref(exited),
        ctypes.byref(kernel_time), ctypes.byref(user_time),
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return (created.dwHighDateTime << 32) | created.dwLowDateTime


def excel_identity(hwnd: int) -> dict[str, int | str]:
    """Excelウィンドウに対応するプロセスのPIDと作成時刻を取得する。"""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetWindowThreadProcessId.argtypes = (
        wintypes.HWND, ctypes.POINTER(wintypes.DWORD),
    )
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    pid = wintypes.DWORD()
    if not user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)) or not pid.value:
        raise ctypes.WinError(ctypes.get_last_error())
    kernel = _kernel32()
    handle = kernel.OpenProcess(0x1000, False, pid.value)  # QUERY_LIMITED_INFORMATION
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return {"state": "started", "pid": pid.value, "created": _creation_time(kernel, handle)}
    finally:
        if not kernel.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())


def ensure_excel_stopped(pid: int, created: int) -> None:
    """PIDと作成時刻が一致するプロセスの終了を待ち、必要なら終了する。"""
    kernel = _kernel32()
    # Keep one handle for identity verification, termination, and the final wait.
    handle = kernel.OpenProcess(0x1000 | 0x00100000 | 0x0001, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER: PID no longer exists
            return
        raise ctypes.WinError(error)
    try:
        if _creation_time(kernel, handle) != created:
            return  # The recorded process has exited and the PID was reused.
        wait = kernel.WaitForSingleObject(handle, 2000)
        if wait == 0:
            return
        if wait != 0x102:
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.TerminateProcess(handle, 1):
            # The process may have exited between the wait and termination.
            if kernel.WaitForSingleObject(handle, 0) != 0:
                raise ctypes.WinError(ctypes.get_last_error())
        if kernel.WaitForSingleObject(handle, 5000) != 0:
            raise RuntimeError(f"Excel process {pid} did not terminate")
    finally:
        if not kernel.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())


def _replacement_details(raw: object) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise ValueError("Replacement preparation did not return a JSON string")
    try:
        data: Any = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"Cannot parse replacement preparation result: {error}") from error
    if not isinstance(data, dict):
        raise ValueError("Replacement preparation result must be a JSON object")
    if data.get("ok") is not True or data.get("status") != "ok":
        return data
    required = ("target_book", "source_book", "sheet_name", "old_sheet_name")
    if not all(isinstance(data.get(key), str) and data[key] for key in required):
        raise ValueError("Replacement preparation is missing workbook or sheet names")
    sheet_count = data.get("target_sheet_count")
    if sheet_count is not None and (type(sheet_count) is not int or sheet_count < 1):
        raise ValueError("Replacement preparation has an invalid sheet count")
    if (
        data.get("replacement_prepared") is not True
        and data.get("external_copy_required") is not True
    ):
        raise ValueError("Replacement preparation result is incomplete")
    return data


def _copy_prepared_sheet(excel: Any, details: dict[str, Any]) -> None:
    target = excel.Workbooks.Item(details["target_book"])
    source = excel.Workbooks.Item(details["source_book"])
    old_sheet = target.Worksheets.Item(details["old_sheet_name"])
    source_sheet = source.Worksheets.Item(details["sheet_name"])
    source_sheet.Copy(Before=old_sheet)
    expected_count = details.get("target_sheet_count")
    if type(expected_count) is not int:
        return
    after_count = target.Sheets.Count
    if after_count != expected_count + 1:
        raise RuntimeError(
            f"Copy returned but sheet count changed from {expected_count} "
            f"to {after_count}"
        )


def _failure_result(code: str, message: str, *, status: str = "error") -> str:
    return json.dumps({
        "ok": False, "status": status, "error_code": code, "message": message,
        "save_completed": False,
    }, ensure_ascii=True, allow_nan=False)


def _merge_abort_result(original: str, abort_result: object) -> str:
    try:
        primary: Any = json.loads(original)
        aborted: Any = json.loads(abort_result)
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise ValueError(f"Abort did not return valid JSON: {error}") from error
    if (
        not isinstance(primary, dict) or not isinstance(aborted, dict)
        or not isinstance(aborted.get("message"), str)
    ):
        raise ValueError("Abort returned an invalid result")
    abort_message = aborted["message"]
    if abort_message and abort_message != primary.get("message"):
        original_message = primary.get("message")
        primary["message"] = (
            f"{original_message}; Abort: {abort_message}"
            if isinstance(original_message, str) and original_message
            else f"Abort: {abort_message}"
        )
    return json.dumps(primary, ensure_ascii=True, allow_nan=False)


def _complete_sheet_save(
    excel: Any, manager_name: str, prepared: object,
) -> tuple[str, list[Any], list[str]]:
    try:
        details = _replacement_details(prepared)
    except (ValueError, TypeError) as error:
        escaped_name = manager_name.replace("'", "''")
        failure = _failure_result(
            "replacement_prepare_failed", f"{type(error).__name__}: {error}"
        )
        try:
            abort_result = excel.Application.Run(
                f"'{escaped_name}'!AbortWorkbookReplacement"
            )
            failure = _merge_abort_result(failure, abort_result)
        except Exception as abort_error:
            return _failure_result(
                "replacement_prepare_unknown",
                f"{type(error).__name__}: {error}; Abort failed: {abort_error}",
                status="unknown",
            ), [], []
        return failure, [], []
    if details.get("replacement_prepared") is True or details.get("external_copy_required") is True:
        required = (
            "target_book", "source_book", "sheet_name", "old_sheet_name", "result_dir",
            "result_copy", "auto_save_was_on", "target_sheet_changed",
        )
        if not all(key in details for key in required):
            escaped_name = manager_name.replace("'", "''")
            failure = _failure_result(
                "replacement_prepare_failed", "Replacement preparation is incomplete"
            )
            try:
                abort_result = excel.Application.Run(
                    f"'{escaped_name}'!AbortWorkbookReplacement"
                )
                failure = _merge_abort_result(failure, abort_result)
            except Exception as abort_error:
                return _failure_result(
                    "replacement_prepare_unknown",
                    f"Replacement preparation is incomplete; Abort failed: {abort_error}",
                    status="unknown",
                ), [], []
            return failure, [], []
    else:
        return prepared if isinstance(prepared, str) else json.dumps(
            details, ensure_ascii=True, allow_nan=False
        ), [], []

    target = source = None
    try:
        target = excel.Workbooks.Item(details["target_book"])
        source = excel.Workbooks.Item(details["source_book"])
        _copy_prepared_sheet(excel, details)
    except Exception as error:
        books = [item for item in (target, source) if item is not None]
        return _failure_result(
            "external_copy_failed", f"{type(error).__name__}: {error}"
        ), books, [details["result_dir"]]

    escaped_name = manager_name.replace("'", "''")
    try:
        result = excel.Application.Run(
            f"'{escaped_name}'!CompleteWorkbookAndVerify"
        )
    except Exception as error:
        return _failure_result(
            "publication_continuation_failed", f"{type(error).__name__}: {error}",
            status="unknown",
        ), [target, source], [details["result_dir"]]
    return result, [], []


def _remove_replacement_directories(paths: list[str]) -> list[str]:
    errors: list[str] = []
    temp_root = Path(tempfile.gettempdir()).resolve()
    for value in paths:
        if not isinstance(value, str) or not value:
            continue
        path = Path(value).resolve()
        if path.parent != temp_root or not path.name.startswith("plan_assist_vba_"):
            errors.append(f"Replacement cleanup refused unexpected path: {path}")
            continue
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            pass
        except OSError as error:
            errors.append(f"Replacement cleanup {path}: {type(error).__name__}: {error}")
    return errors


def run(directory: Path) -> int:
    """要求JSONに従い専用Excelでマクロを実行し、結果JSONを書き出す。"""
    request: Any = json.loads((directory / REQUEST_FILE).read_text(encoding="utf-8"))
    response: dict[str, Any] = {
        "phase": "before_macro", "result": None, "error": None, "cleanup_errors": [],
    }
    excel = workbook = None
    initialized = False
    replacement_books: list[Any] = []
    replacement_directories: list[str] = []
    try:
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        initialized = True
        write_json(directory / EXCEL_FILE, {"state": "starting"})
        excel = win32com.client.DispatchEx("Excel.Application")
        write_json(directory / EXCEL_FILE, excel_identity(excel.Hwnd))
        excel.Visible = request["visible"]
        workbook = excel.Workbooks.Open(request["macro_path"], UpdateLinks=0)
        book_name = workbook.Name.replace("'", "''")
        response["phase"] = "macro_started"
        if request["name"] == "SaveWorkbookAndVerify":
            prepared = excel.Application.Run(
                f"'{book_name}'!PrepareWorkbookReplacement", *request["arguments"]
            )
            response["result"], replacement_books, replacement_directories = (
                _complete_sheet_save(excel, book_name, prepared)
            )
            if replacement_books or replacement_directories:
                try:
                    abort_result = excel.Application.Run(
                        f"'{book_name}'!AbortWorkbookReplacement"
                    )
                    response["result"] = _merge_abort_result(
                        response["result"], abort_result
                    )
                    replacement_books = []
                except Exception as error:
                    response["cleanup_errors"].append(
                        f"Abort: {type(error).__name__}: {error}"
                    )
        else:
            response["result"] = excel.Application.Run(
                f"'{book_name}'!{request['name']}", *request["arguments"]
            )
    except Exception as error:
        response["error"] = f"{type(error).__name__}: {error}"
    finally:
        for book in replacement_books:
            try:
                book.Close(SaveChanges=False)
            except Exception as error:
                response["cleanup_errors"].append(
                    f"Replacement close: {type(error).__name__}: {error}"
                )
        if replacement_directories:
            response["cleanup_errors"].extend(
                _remove_replacement_directories(replacement_directories)
            )
        if workbook is not None:
            try:
                workbook.Close(SaveChanges=False)
            except Exception as error:
                response["cleanup_errors"].append(f"Close: {type(error).__name__}: {error}")
            workbook = None
        if excel is not None:
            try:
                excel.Quit()
            except Exception as error:
                response["cleanup_errors"].append(f"Quit: {type(error).__name__}: {error}")
            excel = None
        if initialized:
            gc.collect()
            try:
                pythoncom.CoUninitialize()
            except Exception as error:
                response["cleanup_errors"].append(f"CoUninitialize: {type(error).__name__}: {error}")
    write_json(directory / RESULT_FILE, response)
    return 0


def main(argv: list[str] | None = None) -> int:
    """一時ディレクトリの引数を受け取り、ワーカーを実行する。"""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise ValueError("Expected the worker temporary directory")
    return run(Path(args[0]))


if __name__ == "__main__":
    sys.exit(main())
