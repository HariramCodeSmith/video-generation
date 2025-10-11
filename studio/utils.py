"""Shared filesystem and subprocess utilities."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable

from rich.console import Console

console = Console()


def ensure_dir(path: Path | str) -> Path:
    """Create a directory (and parents) if needed and return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def run(cmd: str, cwd: str | Path | None = None) -> None:
    """Run a shell command and raise ``SystemExit`` on failure."""
    console.log(f"[bold cyan]$ {cmd}[/]")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        shell=True,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.stdout:
        console.log(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def ffmpeg_concat(list_file: str, out_file: str, fps: int, bitrate: str = "10M") -> None:
    """Concatenate clips listed in ``list_file`` into ``out_file`` using ffmpeg."""
    run(
        f"ffmpeg -y -f concat -safe 0 -i {list_file} -r {fps} -c:v libx264 "
        f"-pix_fmt yuv420p -b:v {bitrate} {out_file}"
    )


def mix_audio(video_file: str, audio_file: str, out_file: str, bitrate: str = "192k") -> None:
    """Overlay ``audio_file`` onto ``video_file`` without re-encoding video."""
    run(
        f'ffmpeg -y -i "{video_file}" -i "{audio_file}" -c:v copy '
        f'-c:a aac -b:a {bitrate} -shortest "{out_file}"'
    )


def write_concat_list(clips: Iterable[str], dest: str) -> None:
    """Write a temporary file for ffmpeg concat mode."""
    with open(dest, "w", encoding="utf-8") as handle:
        for clip in clips:
            handle.write(f"file '{Path(clip).as_posix()}'\n")


def seconds_to_hhmmss(total_seconds: float) -> str:
    """Format seconds as H:MM:SS for YouTube chapter listings."""
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    return f"{hours:01d}:{minutes:02d}:{seconds:02d}"
