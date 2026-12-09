from __future__ import annotations

import shutil
from pathlib import Path

MACRO_FOLDER = "Macro"
MACRO_FILE = "CompareSuOthers.bas"


def macro_source(application_directory: Path) -> Path:
    """アプリ配置ディレクトリ内にある比較マクロ(.bas)のパスを返す。"""
    application_directory = Path(application_directory)
    if (application_directory / "weekly_planning" / "common").is_dir():
        application_directory = application_directory / "weekly_planning"
    return application_directory / "3-3write_su_others" / "vba" / MACRO_FILE


def publish_macro(application_directory: Path) -> str | None:
    """比較マクロを実行ファイルと同じ場所の Macro フォルダへ置く(内容が同じなら何もしない)。

    マクロが置けなくても結果の反映は止めない。失敗した場合は利用者に見せる警告文を返し、成功なら None を返す。
    """
    application_directory = Path(application_directory)
    source = macro_source(application_directory)
    destination = application_directory / MACRO_FOLDER / MACRO_FILE
    try:
        if not source.is_file():
            return f"比較マクロ {MACRO_FILE} が見つからないため、{MACRO_FOLDER} フォルダには置きませんでした: {source}"
        if destination.is_file() and destination.read_bytes() == source.read_bytes():
            return None
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    except OSError as error:
        return f"比較マクロを {destination} に置けませんでした: {error}"
    return None
