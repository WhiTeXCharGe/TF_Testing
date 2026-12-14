"""file_source: get a file the user named as a local copy -- the name is a path on this PC or a SharePoint link.

    source = FileSource(tenant_id, client_id)
    source.check(text, "SU_Others")                              # cheap check before anything runs; raises SourceError
    got = source.fetch(text, folder, "01_SU_Others", (".xlsm", ".xlsx"))      # -> Fetched(path, name)

The file at the place it came from is never changed: a local file is copied, a SharePoint file is downloaded (read only; no rename,
no lock). One FileSource logs in to SharePoint once and uses that login for every file it fetches.

The SharePoint part is common/file_operation_sharepoint.py, loaded only when a link is used (it needs the libraries msal and
requests, which a program that only uses local files does not need).
"""
from __future__ import annotations

import re
import shutil
from collections import namedtuple
from pathlib import Path

LINK = re.compile(r"^https?://", re.IGNORECASE)
LOCK_PREFIX = "_"          # 02_UpdateSchedule renames SU_Others to _SU_Others while it writes the result

Fetched = namedtuple("Fetched", "path name")      # path: the local copy; name: the file name where it came from


class SourceError(Exception):
    """The file cannot be got; the message says why in words the user can act on."""


def is_link(text):
    return bool(LINK.match(str(text or "").strip()))


class FileSource:
    def __init__(
        self, tenant_id=None, client_id=None, sign_in=None, client_factory=None,
        backend="graph", excel_runner=None,
    ):
        """sign_in(url, code) -> bool: shows the sign-in code to the user (a window that is safe to use from the thread that fetches);
        None = the window of file_operation_sharepoint. client_factory(): a replacement for the SharePoint client (tests).
        excel_runner: the existing ExcelComRunner used for an Excel/VBA fetch (tests may inject a fake)."""
        self.tenant_id = (tenant_id or "").strip()
        self.client_id = (client_id or "").strip()
        self.sign_in = sign_in
        self.client_factory = client_factory
        self.backend = (backend or "graph").strip().lower()
        self.excel_runner = excel_runner
        self._client = None

    # ------------------------------------------------------------------------------------------ before the run
    def check(self, text, label):
        """Raises SourceError when `text` cannot work: no such local file, or a link without the settings or libraries for it."""
        text = str(text or "").strip()
        if not text:
            raise SourceError(f"{label}のファイルが選択されていません")
        if not is_link(text):
            if not Path(text).is_file():
                raise SourceError(f"{label}のファイルが見つかりません: {text}")
            return
        if self.backend not in ("excel_vba", "graph"):
            raise SourceError(f"{label}のSharePoint取得方式が不正です: {self.backend}")
        if self.backend == "excel_vba":
            if self.excel_runner is None:
                raise SourceError(f"{label}のSharePoint取得に必要なExcelランナーが設定されていません")
            macro_path = getattr(self.excel_runner, "macro_path", None)
            if isinstance(macro_path, (str, Path)) and not Path(macro_path).is_file():
                raise SourceError(f"{label}のSharePoint取得に必要な管理用マクロが見つかりません: {macro_path}")
            return
        if not (self.tenant_id and self.client_id):
            raise SourceError(f"{label}にSharePointのリンクが指定されましたが、設定ファイルに tenant_id と client_id が設定されていません")
        if self.client_factory is None:
            try:
                import msal   # noqa: F401
                import requests   # noqa: F401
            except ImportError as e:
                raise SourceError(f"{label}にSharePointのリンクが指定されましたが、ライブラリ {e.name!r} がありません"
                                  f"（python -m pip install msal requests）") from None

    # ------------------------------------------------------------------------------------------ the copy
    def fetch(self, text, folder, stem, suffixes=None):
        """A copy of the file in `folder` named stem + the extension of the original (lower case). `suffixes`: the extensions that
        are accepted (an error otherwise). An old file of that name in `folder` is replaced."""
        text = str(text or "").strip()
        folder = Path(folder)
        if not is_link(text):
            source = Path(text)
            dest = folder / (stem + source.suffix.lower())
            self._accept(source.name, suffixes)
            shutil.copy2(source, dest)
            return Fetched(dest, source.name)
        if self.backend == "excel_vba":
            try:
                inspected = self.excel_runner.inspect(text)
                self._accept(inspected.name, suffixes)
                if inspected.name.startswith(LOCK_PREFIX):
                    raise SourceError(
                        f"SharePoint上のファイル名が {inspected.name} になっています。"
                        "02_UpdateSchedule が結果を書き込み中の可能性があります。しばらくしてからやり直してください。"
                    )
                dest = folder / (stem + inspected.extension.lower())
                if dest.exists():
                    dest.unlink()
                copied = self.excel_runner.save_copy_as_local(text, dest)
                if copied != inspected:
                    raise SourceError(f"SharePointから取得中にファイル情報が変わりました: {inspected.name}")
                if not dest.is_file():
                    raise SourceError(f"Excelで作成されたコピーが見つかりません: {dest}")
            except SourceError:
                raise
            except Exception as e:
                raise SourceError(f"SharePointからExcelでファイルを取得できませんでした（{e}）") from e
            return Fetched(dest, inspected.name)
        try:
            client = self._get_client()
            url = client.get_file_url_from_sharing_link(text)
            name = client.get_file_name(url)
            if name.startswith(LOCK_PREFIX):
                raise SourceError(f"SharePoint上のファイル名が {name} になっています。02_UpdateSchedule が結果を書き込み中のため"
                                  f"ロックされています（またはロックが残っています）。しばらくしてからやり直してください。"
                                  f"続く場合は 02_UpdateSchedule を実行した人に確認してください。")
            self._accept(name, suffixes)
            dest = folder / (stem + Path(name).suffix.lower())
            if dest.exists():
                dest.unlink()
            client.download_file(url, dest)
        except SourceError:
            raise
        except Exception as e:      # the SharePoint client's own errors already carry a message for the user
            kind = "" if type(e).__name__ == "FileOperationSharePointError" else f"{type(e).__name__}: "
            raise SourceError(f"SharePointからファイルを取得できませんでした（{kind}{e}）") from e
        return Fetched(dest, name)

    @staticmethod
    def _accept(name, suffixes):
        if suffixes and Path(name).suffix.lower() not in suffixes:
            raise SourceError(f"ファイルは {' / '.join(suffixes)} のいずれかにしてください: {name}")

    def _get_client(self):
        if self._client is None:
            if self.client_factory is not None:
                self._client = self.client_factory()
            else:
                from common.file_operation_sharepoint import FileOperationSharePoint
                sign_in = self.sign_in
                if sign_in is None:
                    self._client = FileOperationSharePoint(self.tenant_id, self.client_id)
                else:
                    class Client(FileOperationSharePoint):
                        @staticmethod
                        def _show_sign_in_message(verification_uri, user_code):
                            return bool(sign_in(verification_uri, user_code))

                    self._client = Client(self.tenant_id, self.client_id)
        return self._client