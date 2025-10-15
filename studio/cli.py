"""Command-line interface for professional YouTube video generation - Optimized for M4 Pro 48GB."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, List, Optional

import yaml
import typer
from pydub import AudioSegment
from rich import print
from rich.progress import track, Progress
from rich.console import Console

from .captions import write_srt
from .editor import (
    add_music_with_ducking, 
    concat_clips, 
    apply_color_grading,
    upscale_to_4k
)
from .planner import build_plan
from .tts import apple_say, coqui_tts
from .utils import ensure_dir, run, seconds_to_hhmmss
from .writer import write_scene_narration
from .wanai import generate_image
from .animate import ken_burns, wanai_motion

app = typer.Typer(invoke_without_command=True, no_args_is_help=False)
console = Console()


def _normalize_list(value: Optional[Iterable[str] | str]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


@app.callback()
def main(
    config: Optional[Path] = typer.Option(None, "--config", help="YAML configuration file"),
    prompt: str = typer.Option("", "--prompt", "-p"),
    minutes: int = typer.Option(20, "--minutes", "-m"),
    workdir: str = typer.Option("runs/episode", "--workdir", "-w"),
    method: str = typer.Option("wanai", help="Animation: wanai or kenburns"),
    width: int = typer.Option(1920, help="Video width (1920 for Full HD, 3840 for 4K)"),
    height: int = typer.Option(1080, help="Video height (1080 for Full HD, 2160 for 4K)"),
    fps: int = typer.Option(30, help="Frame rate (24/30/60)"),
    music: str = typer.Option("", help="Background music file path"),
    negative: str = typer.Option(
        "lowres, bad quality, worst quality, deformed, blurry, watermark",
        help="Negative prompt"
    ),
    steps: int = typer.Option(40, help="Diffusion steps (40-60 for pro quality)"),
    guidance: float = typer.Option(7.5, help="Guidance scale (7.0-8.0 optimal)"),
    lora: str = typer.Option("", help="Comma-separated LoRA weights"),
    lora_scale: float = typer.Option(0.85, help="LoRA strength"),
    lora_triggers: str = typer.Option("", help="LoRA trigger tokens"),
    master_4k: bool = typer.Option(False, "--4k", help="Export 4K master"),
    color_preset: str = typer.Option("cinematic", help="Color grading: cinematic/vibrant/natural/dramatic"),
    high_quality: bool = typer.Option(True, "--hq/--fast", help="Professional quality mode"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Generate professional YouTube videos optimized for M4 Pro 48GB."""
    
    random.seed(seed)

    # Load config file if provided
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
        master_4k = bool(data.get("master_4k", master_4k))
        color_preset = data.get("color_preset", color_preset)
        seed = int(data.get("seed", seed))

    # Validate prompt
    if not prompt or len(prompt.strip()) < 10:
        console.print("[red]Error:[/] Provide a meaningful prompt (--prompt or in config)")
        raise typer.Exit(1)

    # Print production info
    console.rule("[bold cyan]Professional YouTube Video Studio[/]")
    console.print(f"[bold]Quality Mode:[/] {'🎬 Professional' if high_quality else '⚡ Fast'}")
    console.print(f"[bold]Resolution:[/] {width}x{height} @ {fps}fps")
    console.print(f"[bold]Animation:[/] {method.upper()}")
    console.print(f"[bold]Target Duration:[/] {minutes} minutes")
    
    if master_4k:
        console.print("[bold yellow]⚠️  4K mastering enabled - this will take significantly longer[/]")

    plan = build_plan(prompt, minutes=minutes)
    workdir_path = Path(workdir)
    images_dir = ensure_dir(workdir_path / "images")
    clips_dir = ensure_dir(workdir_path / "clips")
    audio_dir = ensure_dir(workdir_path / "audio")
    final_dir = ensure_dir(workdir_path / "final")

    console.print(f"\n[bold]Project:[/] {plan.title}")
    console.print(f"[bold]Chapters:[/] {len(plan.chapters)} chapters, ~{plan.total_seconds}s total")

    lora_paths = _normalize_list(lora)
    trigger_tokens = _normalize_list(lora_triggers)

    # Warn about missing LoRAs
    if lora_paths:
        missing = [p for p in lora_paths if not Path(p).exists()]
        if missing:
            console.print("\n[yellow]Warning: LoRA files not found:[/]")
            for m in missing:
                console.print(f"  - {m}")
            console.print("[yellow]Train LoRAs first: python -m studio.train_lora --config configs/lora_train.yaml[/]")

    narration_caps: List[dict] = []
    chapter_cards: List[tuple[float, str]] = []
    timeline = 0.0
    clip_paths: List[str] = []

    # Production pipeline
    console.rule("[bold cyan]Stage 1: Image Generation & Animation[/]")
    
    with Progress() as progress:
        total_scenes = sum(len(chapter.scenes) for chapter in plan.chapters)
        task = progress.add_task("[cyan]Rendering scenes...", total=total_scenes + len(plan.chapters))
        
        for chapter_index, chapter in enumerate(plan.chapters):
            console.print(f"\n[bold]Chapter {chapter_index + 1}:[/] {chapter.title}")
            
            # Generate chapter title card
            card_image = images_dir / f"chapter_{chapter_index:02d}.png"
            generate_image(
                prompt=(
                    f"professional title card: {chapter.title}, "
                    "elegant typography, cinematic composition, subtle vignette, "
                    "dramatic lighting, YouTube aesthetic, high quality design"
                ),
                out_path=card_image,
                negative=negative + ", text, words, letters, watermark, amateur",
                steps=max(30, steps - 10),
                guidance=guidance,
                lora_weights=None,
                lora_scale=lora_scale,
                width=width,
                height=height,
                seed=seed + chapter_index * 1000,
                high_quality=high_quality,
            )
            
            card_clip = clips_dir / f"chapter_{chapter_index:02d}.mp4"
            ken_burns(
                card_image, 
                card_clip, 
                seconds=4, 
                fps=fps, 
                zoom=1.08,
                high_quality=high_quality
            )
            clip_paths.append(card_clip.as_posix())
            chapter_cards.append((timeline, chapter.title))
            timeline += 4
            progress.advance(task)

            # Generate scenes
            for scene_index, scene in enumerate(chapter.scenes):
                console.print(f"  Scene {scene_index + 1}: {scene.title} ({scene.seconds}s)")
                
                lines = write_scene_narration(
                    prompt, chapter.title, scene.title, scene.seconds, scene.beats
                )

                # Build enhanced prompt with LoRA triggers
                image_file = images_dir / f"{chapter_index:02d}_{scene_index:02d}.png"
                token_hint = ""
                if lora_paths and trigger_tokens:
                    token_hint = " featuring " + " and ".join(trigger_tokens)
                
                # NEW (SIMPLE):
                full_prompt = f"{scene.prompt_hint}{token_hint}, {prompt}"
                
                generate_image(
                    prompt=full_prompt,
                    out_path=image_file,
                    negative=negative,
                    steps=steps,
                    guidance=guidance,
                    lora_weights=lora_paths if lora_paths else None,
                    lora_scale=lora_scale,
                    width=width,
                    height=height,
                    seed=seed + chapter_index * 100 + scene_index,
                    high_quality=high_quality,
                )

                # Animate with fallback
                clip_file = clips_dir / f"{chapter_index:02d}_{scene_index:02d}.mp4"
                animated = None
                
                if method.lower() == "wanai":
                    animated = wanai_motion(
                        image_file, 
                        clip_file, 
                        seconds=scene.seconds, 
                        fps=fps,
                        motion_strength=1.2,
                        high_quality=high_quality
                    )
                
                if animated is None:
                    animated = ken_burns(
                        image_file, 
                        clip_file, 
                        seconds=scene.seconds, 
                        fps=fps,
                        zoom=1.12,
                        high_quality=high_quality
                    )
                
                clip_paths.append(animated)

                # Create caption timings
                per_line = scene.seconds / max(1, len(lines))
                for beat_index, text in enumerate(lines):
                    start = timeline + beat_index * per_line
                    end = min(timeline + (beat_index + 1) * per_line - 0.2, timeline + scene.seconds)
                    narration_caps.append({"start": start, "end": end, "text": text})
                
                timeline += scene.seconds
                progress.advance(task)

    # Concatenate video clips
    console.rule("[bold cyan]Stage 2: Video Assembly[/]")
    console.print("[cyan]Concatenating video clips...[/]")
    silent_video = final_dir / "video_silent.mp4"
    concat_clips(
        clip_paths, 
        silent_video.as_posix(), 
        fps=fps, 
        bitrate="25M" if high_quality else "15M",
        high_quality=high_quality
    )

    # Generate narration audio
    console.print("[cyan]Generating narration audio...[/]")
    narration = AudioSegment.silent(duration=0)
    
    with Progress() as progress:
        audio_task = progress.add_task("[cyan]Creating voiceover...", total=len(narration_caps))
        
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
            progress.advance(audio_task)

    narration_file = final_dir / "narration.wav"
    narration.export(narration_file.as_posix(), format="wav")

    # Mix narration with video
    console.print("[cyan]Mixing audio with video...[/]")
    narrated_video = final_dir / "video_narr.mp4"
    
    if high_quality:
        # Professional loudness normalization
        run(
            f'ffmpeg -y -i "{silent_video.as_posix()}" -i "{narration_file.as_posix()}" '
            f'-filter_complex "'
            f'[1:a]loudnorm=I=-16:TP=-1.5:LRA=11:measured_I=-20:measured_TP=-5:measured_LRA=15:measured_thresh=-30:offset=0[a]'
            f'" '
            f'-map 0:v -map "[a]" '
            f'-c:v copy -c:a aac -b:a 320k -ar 48000 '  # High quality audio
            f'-shortest "{narrated_video.as_posix()}"'
        )
    else:
        run(
            f'ffmpeg -y -i "{silent_video.as_posix()}" -i "{narration_file.as_posix()}" '
            f'-filter_complex "[1:a]loudnorm=I=-16:TP=-1.5:LRA=11[a]" '
            f'-map 0:v -map "[a]" -c:v copy -c:a aac -b:a 256k -shortest "{narrated_video.as_posix()}"'
        )

    master_video = narrated_video

    # Add background music
    if music and Path(music).exists():
        console.print("[cyan]Adding background music with ducking...[/]")
        with_music = final_dir / "with_music.mp4"
        add_music_with_ducking(
            master_video.as_posix(), 
            music, 
            with_music.as_posix(),
            music_vol=0.15,
            high_quality=high_quality
        )
        master_video = with_music

    # Apply color grading
    console.rule("[bold cyan]Stage 3: Color Grading & Mastering[/]")
    console.print(f"[cyan]Applying '{color_preset}' color grade...[/]")
    graded = final_dir / "graded.mp4"
    apply_color_grading(
        master_video.as_posix(),
        graded.as_posix(),
        preset=color_preset,
        high_quality=high_quality
    )
    master_video = graded

    # Optional 4K upscaling
    if master_4k and width < 3840:
        console.print("[cyan]Upscaling to 4K (this will take 15-30 minutes)...[/]")
        graded_4k = final_dir / "master_4k.mp4"
        upscale_to_4k(master_video.as_posix(), graded_4k.as_posix())
        master_video = graded_4k

    # Generate deliverables
    console.rule("[bold cyan]Stage 4: Final Export[/]")
    
    # Generate captions
    captions_file = final_dir / "captions.srt"
    write_srt(narration_caps, captions_file.as_posix())

    # Generate chapters
    chapters_file = final_dir / "chapters.txt"
    with open(chapters_file, "w", encoding="utf-8") as handle:
        for timestamp, title in chapter_cards:
            handle.write(f"{seconds_to_hhmmss(timestamp)} {title}\n")

    # Final copy with optimized settings
    final_mp4 = final_dir / "final.mp4"
    run(f'ffmpeg -y -i "{master_video.as_posix()}" -c copy -movflags +faststart "{final_mp4.as_posix()}"')

    # Success report
    console.rule("[bold green]✓ Production Complete![/]")
    console.print(f"\n[bold green]Final Video:[/] {final_mp4}")
    console.print(f"[bold]Captions:[/] {captions_file}")
    console.print(f"[bold]Chapters:[/] {chapters_file}")
    console.print(f"\n[bold cyan]Specifications:[/]")
    console.print(f"  Resolution: {width}x{height} @ {fps}fps")
    console.print(f"  Duration: ~{minutes} minutes")
    console.print(f"  Quality: {'Professional (High)' if high_quality else 'Standard'}")
    console.print(f"  Color Grade: {color_preset}")
    if master_4k:
        console.print(f"  4K Master: {graded_4k}")
    
    console.print("\n[bold yellow]📺 Ready for YouTube upload![/]")
    console.print("Upload these files:")
    console.print(f"  1. Video: {final_mp4.name}")
    console.print(f"  2. Subtitles: {captions_file.name}")
    console.print(f"  3. Chapters: Paste {chapters_file.name} content in description")


if __name__ == "__main__":
    app()
