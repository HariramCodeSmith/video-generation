"""Generate narration beats for each scene."""

from __future__ import annotations

from typing import List
import random

_STOCK_LINES = [
    "Curiosity is our compass; courage keeps us moving.",
    "We read the land, listen, and adapt together.",
    "See how small choices turn into big memories.",
    "Nature guides us if we slow down and notice.",
    "In every step, we discover each other.",
]


def write_scene_narration(
    global_prompt: str,
    chapter_title: str,
    scene_title: str,
    seconds: int,
    beats: int,
) -> List[str]:
    """Return narration snippets that roughly match the scene duration."""
    target_words = max(12, int(seconds * 2.2))
    snippets = random.sample(_STOCK_LINES, k=min(3, len(_STOCK_LINES)))
    base = f"{scene_title}. {global_prompt}. {' '.join(snippets)}"
    words = base.split()
    chunk = max(10, target_words // max(1, beats))

    lines: List[str] = []
    for index in range(beats):
        start = index * chunk
        end = min(len(words), (index + 1) * chunk)
        if start >= end:
            break
        lines.append(" ".join(words[start:end]))
    return lines
