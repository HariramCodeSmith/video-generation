"""Video and audio post-processing helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .utils import ffmpeg_concat, run, write_concat_list


def concat_clips(clips: Iterable[str], out_video: str, fps: int, bitrate: str = "20M") -> str:

    output = Path(out_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    list_file = output.with_suffix(".txt")
    write_concat_list(clips, list_file.as_posix())
    ffmpeg_concat(list_file.as_posix(), output.as_posix(), fps=fps, bitrate=bitrate)
    return output.as_posix()


def add_music_with_ducking(video_in: str, music_file: str, out_video: str, music_vol: float = 0.2) -> str:
    output = Path(out_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    run(
        f'ffmpeg -y -i "{video_in}" -stream_loop -1 -i "{music_file}" '
        f'-filter_complex "[1:a]volume={music_vol}[bg];[0:a][bg]amix=inputs=2:duration=shortest[a]" '
        f'-map 0:v -map "[a]" -c:v copy -shortest "{output.as_posix()}"'
    )
    return output.as_posix()
