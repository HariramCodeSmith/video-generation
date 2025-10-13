"""Video and audio post-processing - Professional YouTube quality."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .utils import run, write_concat_list


def concat_clips(
    clips: Iterable[str], 
    out_video: str, 
    fps: int, 
    bitrate: str = "25M",  # Increased for professional quality
    high_quality: bool = True,
) -> str:
    """Concatenate clips with professional encoding settings."""
    output = Path(out_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    list_file = output.with_suffix(".txt")
    write_concat_list(clips, list_file.as_posix())
    
    if high_quality:
        # Professional YouTube encoding settings
        run(
            f'ffmpeg -y -f concat -safe 0 -i {list_file} '
            f'-r {fps} -c:v libx264 '
            f'-preset slow '  # Slower encoding for better quality
            f'-crf 18 '  # High quality (18 is visually lossless)
            f'-pix_fmt yuv420p '
            f'-profile:v high -level 4.2 '
            f'-movflags +faststart '  # Enable streaming
            f'-b:v {bitrate} -maxrate {bitrate} -bufsize {int(bitrate.replace("M", "")) * 2}M '
            f'{output.as_posix()}'
        )
    else:
        # Standard encoding
        run(
            f'ffmpeg -y -f concat -safe 0 -i {list_file} '
            f'-r {fps} -c:v libx264 -pix_fmt yuv420p -b:v {bitrate} {output.as_posix()}'
        )
    
    return output.as_posix()


def add_music_with_ducking(
    video_in: str, 
    music_file: str, 
    out_video: str, 
    music_vol: float = 0.15,
    high_quality: bool = True,
) -> str:
    """Add background music with professional audio ducking."""
    output = Path(out_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    
    if high_quality:
        # Professional audio mixing with ducking
        run(
            f'ffmpeg -y -i "{video_in}" -stream_loop -1 -i "{music_file}" '
            f'-filter_complex "'
            f'[1:a]volume={music_vol},aloop=loop=-1:size=2e+09[bg];'  # Loop music
            f'[0:a]acompressor=threshold=-18dB:ratio=3:attack=200:release=1000[narr];'  # Compress narration
            f'[bg]sidechaincompress=threshold=-30dB:ratio=4:attack=100:release=400[ducked];'  # Duck music
            f'[narr][ducked]amix=inputs=2:duration=first:weights=1.0 0.6[a]'  # Mix with weights
            f'" '
            f'-map 0:v -map "[a]" '
            f'-c:v copy '  # Don't re-encode video
            f'-c:a aac -b:a 320k -ar 48000 '  # High quality audio (320kbps)
            f'-shortest "{output.as_posix()}"'
        )
    else:
        # Simple mixing
        run(
            f'ffmpeg -y -i "{video_in}" -stream_loop -1 -i "{music_file}" '
            f'-filter_complex "[1:a]volume={music_vol}[bg];[0:a][bg]amix=inputs=2:duration=shortest[a]" '
            f'-map 0:v -map "[a]" -c:v copy -shortest "{output.as_posix()}"'
        )
    
    return output.as_posix()


def apply_color_grading(
    video_in: str,
    out_video: str,
    preset: str = "cinematic",  # cinematic, vibrant, natural, dramatic
    high_quality: bool = True,
) -> str:
    """Apply professional color grading presets."""
    output = Path(out_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    
    # Color grading presets
    presets = {
        "cinematic": "eq=contrast=1.06:saturation=1.08:gamma=0.98,curves=all='0/0 0.5/0.48 1/1'",
        "vibrant": "eq=contrast=1.08:saturation=1.15:gamma=1.02,colorlevels=rimax=0.95:gimax=0.95:bimax=0.95",
        "natural": "eq=contrast=1.02:saturation=1.03:gamma=1.0",
        "dramatic": "eq=contrast=1.12:saturation=1.05:gamma=0.95,curves=all='0/0.05 1/0.95'",
    }
    
    color_filter = presets.get(preset, presets["cinematic"])
    
    if high_quality:
        run(
            f'ffmpeg -y -i "{video_in}" '
            f'-vf "{color_filter},unsharp=5:5:0.3:5:5:0.0" '  # Add subtle sharpening
            f'-c:v libx264 -preset slow -crf 18 '
            f'-profile:v high -level 4.2 '
            f'-pix_fmt yuv420p '
            f'-c:a copy '
            f'"{output.as_posix()}"'
        )
    else:
        run(
            f'ffmpeg -y -i "{video_in}" '
            f'-vf "{color_filter}" '
            f'-c:v libx264 -preset medium -crf 20 '
            f'-c:a copy '
            f'"{output.as_posix()}"'
        )
    
    return output.as_posix()


def upscale_to_4k(
    video_in: str,
    out_video: str,
    algorithm: str = "lanczos",  # lanczos, spline, bicubic
) -> str:
    """Upscale video to 4K resolution with high-quality algorithm."""
    output = Path(out_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    
    # Use lanczos for best quality upscaling
    run(
        f'ffmpeg -y -i "{video_in}" '
        f'-vf "scale=3840:2160:flags={algorithm},unsharp=5:5:0.5:5:5:0.0" '
        f'-c:v libx264 -preset veryslow '  # Slowest but best quality
        f'-crf 16 '  # Very high quality for 4K
        f'-pix_fmt yuv420p '
        f'-profile:v high -level 5.1 '  # 4K profile
        f'-movflags +faststart '
        f'-maxrate 80M -bufsize 160M '
        f'-c:a copy '
        f'"{output.as_posix()}"'
    )
    
    return output.as_posix()