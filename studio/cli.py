"""Command-line interface for generating long-form narrated videos."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, List, Optional

import yaml
import typer
from pydub import AudioSegment
from rich import print
from rich.progress import track

from .captions import write_srt
from .editor import add_music_with_ducking, concat_clips
from .planner import build_plan
from .tts import apple_say, coqui_tts
from .utils import ensure_dir, run, seconds_to_hhmmss
from .writer import write_scene_narration
from .sdxl import generate_image
from .animate import ken_burns, svd

app = typer.Typer(invoke_without_command=True, no_args_is_help=False)


def _normalize_list(value: Optional[Iterable[str] | str]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


@app.callback()
def main(
    config: Optional[Path] = typer.Option(None, "--config", help="YAML file with run parameters"),
    prompt: str = typer.Option("", "--prompt", "-p"),
    minutes: int = typer.Option(20, "--minutes", "-m"),
    workdir: str = typer.Option("runs/episode", "--workdir", "-w"),
    method: str = typer.Option("kenburns", help="Animation method: svd or kenburns"),
    width: int = typer.Option(1280),
    height: int = typer.Option(720),
    fps: int = typer.Option(30),
    music: str = typer.Option("", help="Optional background music file"),
    negative: str = typer.Option("lowres, bad quality, deformed, extra limbs"),
    steps: int = typer.Option(30),
    guidance: float = typer.Option(6.8),
    lora: str = typer.Option("", help="Comma-separated LoRA weights"),
    lora_scale: float = typer.Option(0.9),
    lora_triggers: str = typer.Option("hrm-person,son-person", help="Comma-separated LoRA trigger tokens"),
) -> None:
    random.seed(42)

    if config:
        with open(config, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        prompt = data.get("prompt", prompt)
        minutes = int(data.get("minutes", minutes))
        workdir = data.get("workdir", workdir)
        method = data.get("method", method)
        width = int(data.get("width", width))
        height = int(data.get("height", height))
        fps = int(data.get("fps", fps))
        music = data.get("music", music)
        negative = data.get("negative", negative)
        steps = int(data.get("steps", steps))
        guidance = float(data.get("guidance", guidance))
        lora = data.get("lora", lora)
        lora_scale = float(data.get("lora_scale", lora_scale))
        lora_triggers = data.get("lora_triggers", lora_triggers)

    plan = build_plan(prompt, minutes=minutes)
    workdir_path = Path(workdir)
    images_dir = ensure_dir(workdir_path / "images")
    clips_dir = ensure_dir(workdir_path / "clips")
    audio_dir = ensure_dir(workdir_path / "audio")
    final_dir = ensure_dir(workdir_path / "final")

    print(f"[bold]Title:[/] {plan.title}")
    print(f"[bold]Chapters:[/] {len(plan.chapters)} | Target runtime: {plan.total_seconds}s (~{minutes} min)")

    lora_paths = _normalize_list(lora)
    trigger_tokens = _normalize_list(lora_triggers)

    narration_caps: List[dict] = []
    chapter_cards: List[tuple[float, str]] = []
    timeline = 0.0
    clip_paths: List[str] = []

    for chapter_index, chapter in enumerate(plan.chapters):
        card_image = images_dir / f"chapter_{chapter_index:02d}.png"
        generate_image(
            prompt=(
                f"title card: {chapter.title}, cinematic clean typography, gentle vignette, youtube aesthetic, "
                "dramatic island silhouettes, dinosaurs subtle"
            ),
            out_path=card_image,
            negative=negative,
            steps=steps,
            guidance=guidance,
            lora_weights=lora_paths,
            lora_scale=lora_scale,
            width=width,
            height=height,
        )
        card_clip = clips_dir / f"chapter_{chapter_index:02d}.mp4"
        ken_burns(card_image, card_clip, seconds=4, fps=fps, zoom=1.05)
        clip_paths.append(card_clip.as_posix())
        chapter_cards.append((timeline, chapter.title))
        timeline += 4

        for scene_index, scene in enumerate(track(chapter.scenes, description=f"Chapter {chapter_index + 1}: rendering")):
            lines = write_scene_narration(prompt, chapter.title, scene.title, scene.seconds, scene.beats)

            image_file = images_dir / f"{chapter_index:02d}_{scene_index:02d}.png"
            token_hint = ""
            if lora_paths and trigger_tokens:
                token_hint = " " + " and ".join(trigger_tokens)
            generate_image(
                prompt=f"{scene.prompt_hint}. {prompt}{token_hint}",
                out_path=image_file,
                negative=negative,
                steps=steps,
                guidance=guidance,
                lora_weights=lora_paths,
                lora_scale=lora_scale,
                width=width,
                height=height,
            )

            clip_file = clips_dir / f"{chapter_index:02d}_{scene_index:02d}.mp4"
            animated = None
            if method.lower() == "svd":
                animated = svd(image_file, clip_file, seconds=scene.seconds, fps=fps, motion_strength=1.0)
            if animated is None:
                animated = ken_burns(image_file, clip_file, seconds=scene.seconds, fps=fps, zoom=1.1)
            clip_paths.append(animated)

            per_line = scene.seconds / max(1, len(lines))
            for beat_index, text in enumerate(lines):
                start = timeline + beat_index * per_line
                end = min(timeline + (beat_index + 1) * per_line - 0.2, timeline + scene.seconds)
                narration_caps.append({"start": start, "end": end, "text": text})
            timeline += scene.seconds

    silent_video = final_dir / "video_silent.mp4"
    concat_clips(clip_paths, silent_video.as_posix(), fps=fps, bitrate="10M")

    narration = AudioSegment.silent(duration=0)
    for index, caption in enumerate(narration_caps):
        target_ms = max(200, int((caption["end"] - caption["start"]) * 1000))
        temp_wav = audio_dir / f"line_{index:05d}.wav"
        try:
            coqui_tts(caption["text"], temp_wav.as_posix())
        except Exception:
            apple_say(caption["text"], temp_wav.as_posix())
        clip_audio = AudioSegment.from_file(temp_wav)
        if len(clip_audio) < target_ms:
            clip_audio += AudioSegment.silent(duration=target_ms - len(clip_audio))
        else:
            clip_audio = clip_audio[:target_ms]
        narration += clip_audio + AudioSegment.silent(duration=120)

    narration_file = final_dir / "narration.wav"
    narration.export(narration_file.as_posix(), format="wav")

    narrated_video = final_dir / "video_narr.mp4"
    run(
        f'ffmpeg -y -i "{silent_video.as_posix()}" -i "{narration_file.as_posix()}" '
        f'-filter_complex "[1:a]loudnorm=I=-14:TP=-1.5:LRA=11[a]" '
        f'-map 0:v -map "[a]" -c:v copy -c:a aac -b:a 192k -shortest "{narrated_video.as_posix()}"'
    )


    master_video = narrated_video
    if music and Path(music).exists():
        with_music = final_dir / "with_music.mp4"
        add_music_with_ducking(master_video.as_posix(), music, with_music.as_posix(), music_vol=0.18)
        master_video = with_music

    # --- 4K grading & mastering (always run) ---
    graded_4k = final_dir / "graded_4k.mp4"
    run(
        f'ffmpeg -y -i "{master_video.as_posix()}" '
        f'-vf "scale=3840:2160:flags=lanczos,eq=contrast=1.05:saturation=1.06:gamma=1.02" '
        f'-c:v libx264 -preset medium -pix_fmt yuv420p '
        f'-b:v 55M -maxrate 60M -bufsize 120M '
        f'-c:a copy "{graded_4k.as_posix()}"'
    )
    master_video = graded_4k



    captions_file = final_dir / "captions.srt"
    write_srt(narration_caps, captions_file.as_posix())

    chapters_file = final_dir / "chapters.txt"
    with open(chapters_file, "w", encoding="utf-8") as handle:
        for timestamp, title in chapter_cards:
            handle.write(f"{seconds_to_hhmmss(timestamp)} {title}\n")

    final_mp4 = final_dir / "final.mp4"
    run(f'ffmpeg -y -i "{master_video.as_posix()}" -c copy "{final_mp4.as_posix()}"')

    print(f"[bold green]DONE[/] → {final_mp4}")
    print(f"Captions: {captions_file}")
    print(f"Chapters: {chapters_file}")


if __name__ == "__main__":
    app()
