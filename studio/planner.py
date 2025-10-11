"""High-level narrative planning for multi-chapter videos."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import random


@dataclass
class Scene:
    """Individual visual moment within a chapter."""
    title: str
    beats: int
    seconds: int
    prompt_hint: str


@dataclass
class Chapter:
    """Collection of scenes that share a narrative focus."""
    title: str
    scenes: List[Scene] = field(default_factory=list)


@dataclass
class Plan:
    """Full story plan containing chapters and timing."""
    title: str
    chapters: List[Chapter]
    total_seconds: int


def _build_scenes(budget: int, name: str) -> List[Scene]:
    scenes: List[Scene] = []
    remaining = budget
    while remaining > 0:
        duration = min(random.randint(40, 75), remaining)
        beats = max(2, duration // 12)
        scenes.append(
            Scene(
                title=f"{name} – beat {len(scenes) + 1}",
                beats=beats,
                seconds=duration,
                prompt_hint=(
                    f"{name.lower()} cinematic moment, father-son bonding, natural light, film grain, "
                    "dramatic island, dinosaurs"
                ),
            )
        )
        remaining -= duration
    return scenes


def build_plan(prompt: str, minutes: int = 20) -> Plan:
    """Split the requested runtime into chapters and scenes."""
    total_seconds = minutes * 60
    intro = 75
    outro = 55
    middle = max(total_seconds - intro - outro, 60)
    chapter_count = 5
    per_chapter = middle // chapter_count

    chapters: List[Chapter] = [
        Chapter("Intro & Hook", _build_scenes(intro, "Arrival at Dinosaur Island")),
        Chapter("Chapter 1", _build_scenes(per_chapter, "Jungle Explorers")),
        Chapter("Chapter 2", _build_scenes(per_chapter, "Gentle Giants")),
        Chapter("Chapter 3", _build_scenes(per_chapter, "The T-Rex Chase")),
        Chapter("Chapter 4", _build_scenes(per_chapter, "Crystal Cave Shelter")),
        Chapter("Chapter 5", _build_scenes(per_chapter, "Lessons Learned")),
        Chapter("Outro & CTA", _build_scenes(outro, "Sunset Farewell")),
    ]

    return Plan(title=prompt.strip(), chapters=chapters, total_seconds=total_seconds)
