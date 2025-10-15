"""WAN-AI Hollywood Video Generation Pipeline - M4 Pro 48GB Optimized."""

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
from .wanai import generate_image  # WAN-AI image generation
from .animate import wanai_hollywood_video  # WAN-AI video generation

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
    workdir: str = typer.Option("runs/hollywood", "--workdir", "-w"),
    width: int = typer.Option(1920, help="Video width (1920 for HD, 3840 for 4K)"),
    height: int = typer.Option(1080, help="Video height (1080 for HD, 2160 for 4K)"),
    fps: int = typer.Option(30, help="Frame rate (24 for film, 30 for TV, 60 for sports)"),
    music: str = typer.Option("", help="Background music file path"),
    negative: str = typer.Option(
        "low quality, amateur, poor composition, bad lighting, blurry",
        help="Negative prompt"
    ),
    steps: int = typer.Option(50, help="Diffusion steps (50+ for Hollywood quality)"),
    guidance: float = typer.Option(7.5, help="Guidance scale (7.0-8.0 optimal)"),
    lora: str = typer.Option("", help="Comma-separated LoRA weights"),
    lora_scale: float = typer.Option(0.85, help="LoRA strength"),
    lora_triggers: str = typer.Option("", help="LoRA trigger tokens"),
    master_4k: bool = typer.Option(False, "--4k", help="Export 4K master"),
    color_preset: str = typer.Option("cinematic", help="Color: cinematic/vibrant/natural/dramatic"),
    high_quality: bool = typer.Option(True, "--hq/--fast", help="Hollywood quality mode"),
    seed: int = typer.Option(42, help="Random seed"),
    motion_strength: float = typer.Option(1.5, help="Video motion strength (1.0-2.0)"),
) -> None:
    """Generate Hollywood-quality videos using WAN-AI exclusively - M4 Pro 48GB Optimized."""
    
    random.seed(seed)

    # Load config if provided
    if config:
        with open(config, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        prompt = data.get("prompt", prompt)
        minutes = int(data.get("minutes", minutes))
        workdir = data.get("workdir", workdir)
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
        motion_strength = float(data.get("motion_strength", motion_strength))

    # Validate
    if not prompt or len(prompt.strip()) < 10:
        console.print("[red]Error:[/] Provide a meaningful prompt")
        raise typer.Exit(1)

    # Display configuration
    console.rule("[bold cyan]🎬 WAN-AI Hollywood Video Studio[/]")
    console.print(f"[bold]Pipeline:[/] WAN-AI 2.2 Exclusive")
    console.print(f"[bold]Quality:[/] {'🎬 Hollywood Production' if high_quality else '⚡ Fast Preview'}")
    console.print(f"[bold]Resolution:[/] {width}x{height} @ {fps}fps")
    console.print(f"[bold]Duration:[/] {minutes} minutes")
    console.print(f"[bold]Motion:[/] WAN-AI Video 2.2 (strength: {motion_strength})")
    console.print(f"[bold]Hardware:[/] M4 Pro 48GB Optimized")
    
    if master_4k and width < 3840:
        console.print("[yellow]📺 4K upscaling enabled for final export[/]")

    # Build story plan
    plan = build_plan(prompt, minutes=minutes)
    workdir_path = Path(workdir)
    images_dir = ensure_dir(workdir_path / "images")
    clips_dir = ensure_dir(workdir_path / "clips")
    audio_dir = ensure_dir(workdir_path / "audio")
    final_dir = ensure_dir(workdir_path / "final")

    console.print(f"\n[bold]Production:[/] {plan.title}")
    console.print(f"[bold]Structure:[/] {len(plan.chapters)} chapters, ~{plan.total_seconds}s")

    lora_paths = _normalize_list(lora)
    trigger_tokens = _normalize_list(lora_triggers)

    # Check LoRAs
    if lora_paths:
        missing = [p for p in lora_paths if not Path(p).exists()]
        if missing:
            console.print("[yellow]⚠️  Missing LoRA files:[/]")
            for m in missing:
                console.print(f"  - {m}")

    narration_caps: List[dict] = []
    chapter_cards: List[tuple[float, str]] = []
    timeline = 0.0
    clip_paths: List[str] = []

    # Main production pipeline
    console.rule("[bold cyan]🎥 Stage 1: WAN-AI Image & Video Generation[/]")
    
    with Progress() as progress:
        total_scenes = sum(len(chapter.scenes) for chapter in plan.chapters)
        task = progress.add_task("[cyan]Creating Hollywood scenes...", total=total_scenes + len(plan.chapters))
        
        for chapter_index, chapter in enumerate(plan.chapters):
            console.print(f"\n[bold]Chapter {chapter_index + 1}:[/] {chapter.title}")
            
            # Generate Hollywood-quality chapter card with WAN-AI
            card_image = images_dir / f"chapter_{chapter_index:02d}.png"
            generate_image(
                prompt=(
                    f"Hollywood movie title card: {chapter.title}, "
                    "cinematic typography, dramatic composition, film poster quality, "
                    "volumetric lighting, depth of field, professional design, "
                    "blockbuster movie aesthetic, IMAX presentation"
                ),
                out_path=card_image,
                negative=negative + ", amateur, low quality",
                steps=max(40, steps - 10),
                guidance=guidance,
                lora_weights=None,  # No LoRA for title cards
                lora_scale=lora_scale,
                width=width,
                height=height,
                seed=seed + chapter_index * 1000,
                high_quality=high_quality,
                cinematic_mode=True,
            )
            
            # Animate title card with WAN-AI
            card_clip = clips_dir / f"chapter_{chapter_index:02d}.mp4"
            wanai_hollywood_video(
                card_image, 
                card_clip, 
                seconds=4,  # Short for title cards
                fps=fps,
                motion_strength=0.8,  # Subtle motion for titles
                cinematic_motion=True,
                high_quality=high_quality,
            )
            clip_paths.append(card_clip.as_posix())
            chapter_cards.append((timeline, chapter.title))
            timeline += 4
            progress.advance(task)

            # Generate Hollywood scenes
            for scene_index, scene in enumerate(chapter.scenes):
                console.print(f"  🎬 Scene {scene_index + 1}: {scene.title} ({scene.seconds}s)")
                console.print(f"     Camera: {scene.camera_angle}, Mood: {scene.mood}")
                
                # Generate narration
                lines = write_scene_narration(
                    prompt, chapter.title, scene.title, scene.seconds, scene.beats
                )

                # Build Hollywood prompt with LoRA triggers
                image_file = images_dir / f"{chapter_index:02d}_{scene_index:02d}.png"
                token_hint = ""
                if lora_paths and trigger_tokens:
                    token_hint = " featuring " + " and ".join(trigger_tokens)
                
                # Hollywood-enhanced prompt
                hollywood_prompt = (
                    f"{scene.prompt_hint}{token_hint}, "
                    f"{scene.camera_angle} shot, {scene.mood} mood, "
                    f"Hollywood cinematography, {prompt}"
                )
                
                # Generate Hollywood image with WAN-AI
                generate_image(
                    prompt=hollywood_prompt,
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
                    cinematic_mode=True,
                )

                # Generate Hollywood video with WAN-AI
                clip_file = clips_dir / f"{chapter_index:02d}_{scene_index:02d}.mp4"
                
                # Adjust motion based on scene mood
                scene_motion = motion_strength
                if scene.mood == "tense":
                    scene_motion *= 1.3  # More motion for action
                elif scene.mood == "peaceful":
                    scene_motion *= 0.7  # Less motion for calm scenes
                
                animated = wanai_hollywood_video(
                    image_file,
                    clip_file,
                    seconds=scene.seconds,
                    fps=fps,
                    motion_strength=scene_motion,
                    cinematic_motion=True,
                    high_quality=high_quality,
                )
                
                clip_paths.append(animated)

                # Caption timings
                per_line = scene.seconds / max(1, len(lines))
                for beat_index, text in enumerate(lines):
                    start = timeline + beat_index * per_line
                    end = min(timeline + (beat_index + 1) * per_line - 0.2, timeline + scene.seconds)
                    narration_caps.append({"start": start, "end": end, "text": text})
                
                timeline += scene.seconds
                progress.advance(task)

    # Video assembly
    console.rule("[bold cyan]🎞️ Stage 2: Hollywood Post-Production[/]")
    
    # Concatenate with Hollywood encoding
    console.print("[cyan]Assembling Hollywood sequences...[/]")
    silent_video = final_dir / "video_silent.mp4"
    concat_clips(
        clip_paths, 
        silent_video.as_posix(), 
        fps=fps, 
        bitrate="40M" if high_quality else "20M",  # Higher bitrate for Hollywood
        high_quality=high_quality
    )

    # Generate professional narration
    console.print("[cyan]Recording professional narration...[/]")
    narration = AudioSegment.silent(duration=0)
    
    with Progress() as progress:
        audio_task = progress.add_task("[cyan]Recording voiceover...", total=len(narration_caps))
        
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

    # Mix with Hollywood audio standards
    console.print("[cyan]Mixing Hollywood-quality audio...[/]")
    narrated_video = final_dir / "video_narr.mp4"
    
    # Professional audio normalization
    run(
        f'ffmpeg -y -i "{silent_video.as_posix()}" -i "{narration_file.as_posix()}" '
        f'-filter_complex "'
        f'[1:a]loudnorm=I=-14:TP=-1:LRA=7:measured_I=-20:measured_TP=-5:measured_LRA=15:measured_thresh=-30:offset=0,'
        f'acompressor=threshold=-12dB:ratio=3:attack=5:release=100[a]'
        f'" '
        f'-map 0:v -map "[a]" '
        f'-c:v copy -c:a aac -b:a 320k -ar 48000 '
        f'-shortest "{narrated_video.as_posix()}"'
    )

    master_video = narrated_video

    # Add cinematic music
    if music and Path(music).exists():
        console.print("[cyan]Adding cinematic soundtrack...[/]")
        with_music = final_dir / "with_music.mp4"
        add_music_with_ducking(
            master_video.as_posix(), 
            music, 
            with_music.as_posix(),
            music_vol=0.12,  # Lower for cinematic feel
            high_quality=high_quality
        )
        master_video = with_music

    # Hollywood color grading
    console.rule("[bold cyan]🎨 Stage 3: Hollywood Color Grading[/]")
    console.print(f"[cyan]Applying Hollywood '{color_preset}' grade...[/]")
    graded = final_dir / "graded.mp4"
    apply_color_grading(
        master_video.as_posix(),
        graded.as_posix(),
        preset=color_preset,
        high_quality=high_quality
    )
    master_video = graded

    # 4K mastering if requested
    if master_4k and width < 3840:
        console.print("[cyan]🎬 Creating 4K Hollywood master...[/]")
        graded_4k = final_dir / "master_4k.mp4"
        upscale_to_4k(master_video.as_posix(), graded_4k.as_posix())
        master_video = graded_4k

    # Final export
    console.rule("[bold cyan]🏆 Stage 4: Hollywood Final Export[/]")
    
    # Generate professional deliverables
    captions_file = final_dir / "captions.srt"
    write_srt(narration_caps, captions_file.as_posix())

    chapters_file = final_dir / "chapters.txt"
    with open(chapters_file, "w", encoding="utf-8") as handle:
        for timestamp, title in chapter_cards:
            handle.write(f"{seconds_to_hhmmss(timestamp)} {title}\n")

    # Final Hollywood-optimized export
    final_mp4 = final_dir / "hollywood_final.mp4"
    run(
        f'ffmpeg -y -i "{master_video.as_posix()}" '
        f'-c copy -movflags +faststart '
        f'-metadata title="{plan.title}" '
        f'-metadata comment="Created with WAN-AI Hollywood Studio" '
        f'"{final_mp4.as_posix()}"'
    )

    # Success report
    console.rule("[bold green]🎬 Hollywood Production Complete![/]")
    console.print(f"\n[bold green]🎥 Final Video:[/] {final_mp4}")
    console.print(f"[bold]📝 Captions:[/] {captions_file}")
    console.print(f"[bold]📚 Chapters:[/] {chapters_file}")
    
    console.print(f"\n[bold cyan]Production Specifications:[/]")
    console.print(f"  🎬 Pipeline: WAN-AI 2.2 Exclusive")
    console.print(f"  📺 Resolution: {width}x{height} @ {fps}fps")
    console.print(f"  ⏱️ Duration: {minutes} minutes")
    console.print(f"  🎨 Color Grade: {color_preset}")
    console.print(f"  🎵 Audio: 320kbps AAC, 48kHz")
    console.print(f"  💎 Quality: {'Hollywood Production' if high_quality else 'Preview'}")
    
    if master_4k:
        console.print(f"  📺 4K Master: Available")
    
    console.print("\n[bold yellow]🎬 Ready for Hollywood Distribution![/]")
    console.print("Upload files:")
    console.print(f"  1. 🎥 Video: {final_mp4.name}")
    console.print(f"  2. 📝 Subtitles: {captions_file.name}")
    console.print(f"  3. 📚 Chapters: Copy from {chapters_file.name}")
    console.print("\n[dim]Created with WAN-AI Hollywood Studio on M4 Pro[/]")


if __name__ == "__main__":
    app()