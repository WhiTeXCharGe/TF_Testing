"""3-3が上書きした内容・反映できなかった内容を、画面とログ向けの日本語にする。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

LOG_NAME = "3-3_write_errors.txt"

_UNKNOWN = "（内容不明）"


def message(problem) -> str:
    """Problem（3-3）1件を1行の文にする。"""
    kept = problem.kept or _UNKNOWN
    lost = problem.lost or _UNKNOWN
    where = " ".join(part for part in (problem.date, problem.worker) if part)
    if problem.cell:
        where += f"（セル{problem.cell}）"
    texts = {
        "overwritten": f"「{lost}」を「{kept}」で上書きしました",
        "unavailable": f"赤・グレーのセルに「{kept}」を書き込みました",
        "dropped": f"同じ日に予定が2つあります。「{kept}」を反映し、「{lost}」は反映していません",
        "old_not_found": f"先週の「{lost}」のセルが変更されているため、消さずに残しました",
        "no_row": f"予定表に行がないため、「{lost}」{problem.count}件を反映できませんでした",
        "outside": f"予定表の日付の範囲外のため、「{lost}」{problem.count}件を反映できませんでした",
        "no_style": f"コピー元のセルがないため、「{lost}」{problem.count}件を反映できませんでした",
        "previous_warning": f"先週の計画の一部を読み取れませんでした: {lost}",
    }
    text = texts.get(problem.kind, f"{problem.kind}: {lost}")
    return f"{where}: {text}" if where else text


def write_log(folder: Path, messages: Iterable[str], workbook: str) -> Path:
    """メッセージの一覧をfolderに保存し、そのパスを返す。"""
    path = folder / LOG_NAME
    lines = [
        f"予定表の反映エラー  {datetime.now():%Y/%m/%d %H:%M}",
        f"対象: {workbook}",
        "",
        *messages,
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return path
