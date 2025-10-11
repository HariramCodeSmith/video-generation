"""Text-to-speech helpers with Coqui XTTS fallback to macOS `say`."""

from __future__ import annotations

import importlib.util
import os
import shlex
from pathlib import Path
from typing import List, Optional

from rich.console import Console

console = Console()


def apple_say(text: str, out_path: str, voice: str = "Samantha", rate_wpm: int = 205) -> str:
    """Use the built-in macOS `say` command to render narration."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = (
        f"say -v {shlex.quote(voice)} -r {rate_wpm} -o {shlex.quote(out_path)} "
        f"--data-format=LEF32@22050 {shlex.quote(text)}"
    )
    os.system(cmd)
    return out_path


def _coqui_available() -> bool:
    return importlib.util.find_spec("TTS") is not None


def coqui_tts(text: str, out_path: str, speaker_wav: Optional[str] = None) -> str:
    """Render narration using Coqui XTTS if installed."""
    if not _coqui_available():
        raise RuntimeError("Coqui XTTS is not installed")
    from TTS.api import TTS  # type: ignore

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    if speaker_wav and Path(speaker_wav).exists():
        tts.tts_to_file(text=text, file_path=str(out_path), speaker_wav=speaker_wav, language="en")
    else:
        tts.tts_to_file(text=text, file_path=str(out_path), language="en")
    return out_path


def render_lines(
    lines: List[str],
    out_dir: str,
    voice: str = "Samantha",
    speaker_wav: Optional[str] = None,
) -> str:
    """Render multiple lines and concatenate them into a single WAV file."""
    from pydub import AudioSegment

    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)

    clips: List[AudioSegment] = []
    for index, text in enumerate(lines):
        wav_path = base / f"line_{index:03d}.wav"
        try:
            coqui_tts(text, wav_path.as_posix(), speaker_wav=speaker_wav)
        except Exception as error:  # noqa: BLE001 - want best-effort fallback
            console.log(f"[yellow]Coqui XTTS unavailable ({error}); using macOS say[/]")
            apple_say(text, wav_path.as_posix(), voice=voice)
        clips.append(AudioSegment.from_file(wav_path))

    if not clips:
        silence = base / "silence.wav"
        AudioSegment.silent(duration=500).export(silence, format="wav")
        return silence.as_posix()

    merged = clips[0]
    for segment in clips[1:]:
        merged += AudioSegment.silent(duration=180)
        merged += segment

    output = base / "narration.wav"
    merged.export(output, format="wav")
    return output.as_posix()
