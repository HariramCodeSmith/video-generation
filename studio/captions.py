"""Subtitle helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable


def _format_timestamp(value: float) -> str:
    hours = int(value // 3600)
    minutes = int((value % 3600) // 60)
    seconds = int(value % 60)
    milliseconds = int((value - int(value)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def write_srt(lines: Iterable[Dict[str, float | str]], dest: str) -> str:
    """Write an SRT caption file from dictionaries with start/end/text keys."""
    output = Path(dest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        for index, data in enumerate(lines, start=1):
            start = float(data["start"])  # type: ignore[arg-type]
            end = float(data["end"])  # type: ignore[arg-type]
            text = str(data["text"])  # type: ignore[arg-type]
            handle.write(f"{index}\n")
            handle.write(f"{_format_timestamp(start)} --> {_format_timestamp(end)}\n")
            handle.write(text.strip() + "\n\n")
    return output.as_posix()
