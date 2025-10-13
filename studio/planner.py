"""High-level narrative planning with Hollywood story structure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import random


@dataclass
class Scene:
    """Individual visual moment with cinematic detail."""
    title: str
    beats: int
    seconds: int
    prompt_hint: str
    camera_angle: str = "wide"  # wide, medium, close-up, aerial, low-angle
    mood: str = "dramatic"  # dramatic, peaceful, tense, joyful, mysterious


@dataclass
class Chapter:
    """Collection of scenes with narrative arc."""
    title: str
    scenes: List[Scene] = field(default_factory=list)
    act: str = "setup"  # setup, confrontation, resolution


@dataclass
class Plan:
    """Full story following Hollywood three-act structure."""
    title: str
    chapters: List[Chapter]
    total_seconds: int


# Cinematic scene templates with professional shot descriptions
_CINEMATIC_SCENES = {
    "arrival": [
        ("Aerial helicopter approach", "aerial sweeping shot, helicopter approaching misty island through dramatic clouds, golden hour lighting, establishing shot, IMAX cinematography"),
        ("Island reveal", "wide shot revealing massive prehistoric island, lush jungle canopy, volumetric fog, dramatic composition, epic scale"),
        ("Landing sequence", "medium shot of helicopter landing on ancient helipad, dust and leaves swirling, dynamic movement, professional cinematography"),
        ("First steps", "close-up of boots touching prehistoric ground, shallow depth of field, dramatic lighting, professional framing"),
    ],
    "exploration": [
        ("Jungle entrance", "wide shot father and son entering dense jungle, shafts of golden sunlight through canopy, volumetric lighting, cinematic composition"),
        ("Ancient flora", "medium tracking shot moving through giant prehistoric ferns and ancient trees, film grain, natural lighting"),
        ("Discovery moment", "close-up faces filled with wonder and excitement, shallow focus, emotional depth, professional photography"),
        ("Path forward", "aerial shot showing their journey path through jungle, sweeping camera movement, epic scale"),
    ],
    "encounter": [
        ("Something approaches", "low angle wide shot, ground-level perspective as something massive approaches through trees, dramatic tension"),
        ("Gentle giants revealed", "epic wide shot revealing peaceful Brachiosaurus herd in clearing, golden hour lighting, breathtaking scale, photorealistic"),
        ("Awe and wonder", "medium shot father and son watching in amazement, emotional expressions, shallow depth of field, professional portraiture"),
        ("Peaceful coexistence", "wide cinematic shot humans and dinosaurs sharing moment, serene atmosphere, natural lighting, award-winning composition"),
    ],
    "danger": [
        ("Ominous signs", "close-up details: birds fleeing, ground trembling, leaves shaking, dramatic tension building, film noir lighting"),
        ("T-Rex arrival", "low angle dramatic shot massive T-Rex emerging from jungle, intimidating presence, professional creature effects"),
        ("The chase begins", "dynamic tracking shot running through jungle, handheld camera feel, intense energy, action cinematography"),
        ("Narrow escape", "aerial chase sequence through canyon, sweeping camera movements, dramatic composition, blockbuster action"),
    ],
    "shelter": [
        ("Cave discovery", "wide shot discovering hidden cave entrance behind waterfall, mysterious atmosphere, volumetric lighting"),
        ("Crystal chamber", "tracking shot moving through glowing crystal formations, bioluminescent beauty, fantasy cinematography"),
        ("Safe haven", "medium shot resting in crystal cave, peaceful moment, warm lighting, emotional depth"),
        ("Bonding moment", "close-up intimate father-son conversation, shallow focus, emotional storytelling, professional portraiture"),
    ],
    "resolution": [
        ("Morning light", "wide shot sunrise breaking through cave opening, golden hour cinematography, hopeful atmosphere"),
        ("Journey back", "aerial tracking shot retracing steps through jungle, peaceful morning light, reflective mood"),
        ("Departure", "wide cinematic shot helicopter lifting off at sunset, dramatic sky, emotional farewell"),
        ("Reflection", "close-up faces looking back at island, bittersweet emotions, shallow focus, professional photography"),
    ],
}


def _build_cinematic_scenes(budget: int, scene_type: str, chapter_name: str) -> List[Scene]:
    """Build scenes with professional cinematography."""
    scenes: List[Scene] = []
    remaining = budget
    
    # Get appropriate scene templates
    templates = _CINEMATIC_SCENES.get(scene_type, _CINEMATIC_SCENES["exploration"])
    template_cycle = 0
    
    while remaining > 0:
        duration = min(random.randint(45, 90), remaining)  # Longer scenes for cinematic pacing
        beats = max(3, duration // 15)  # More beats for detailed narration
        
        # Select template
        template = templates[template_cycle % len(templates)]
        scene_title, prompt_detail = template
        
        # Determine camera angle and mood based on scene type
        if scene_type == "arrival":
            camera = random.choice(["aerial", "wide", "medium"])
            mood = "dramatic"
        elif scene_type == "exploration":
            camera = random.choice(["wide", "medium", "tracking"])
            mood = random.choice(["mysterious", "peaceful"])
        elif scene_type == "encounter":
            camera = random.choice(["wide", "medium", "low-angle"])
            mood = "joyful"
        elif scene_type == "danger":
            camera = random.choice(["low-angle", "tracking", "handheld"])
            mood = "tense"
        elif scene_type == "shelter":
            camera = random.choice(["medium", "close-up", "tracking"])
            mood = random.choice(["peaceful", "mysterious"])
        else:
            camera = "wide"
            mood = "dramatic"
        
        scenes.append(
            Scene(
                title=f"{chapter_name} — {scene_title}",
                beats=beats,
                seconds=duration,
                prompt_hint=prompt_detail,
                camera_angle=camera,
                mood=mood,
            )
        )
        remaining -= duration
        template_cycle += 1
    
    return scenes


def build_plan(prompt: str, minutes: int = 20) -> Plan:
    """Create Hollywood-structured story plan with three-act structure."""
    total_seconds = minutes * 60
    
    # Three-act structure timing (Hollywood standard)
    act1_duration = int(total_seconds * 0.25)  # Setup (25%)
    act2_duration = int(total_seconds * 0.50)  # Confrontation (50%)
    act3_duration = int(total_seconds * 0.25)  # Resolution (25%)
    
    # Distribute Act 2 across multiple chapters
    chapters_in_act2 = 4
    per_chapter_act2 = act2_duration // chapters_in_act2
    
    chapters: List[Chapter] = [
        # ACT 1: Setup
        Chapter(
            "Act I: The Journey Begins",
            _build_cinematic_scenes(act1_duration, "arrival", "Arrival at Dinosaur Island"),
            act="setup"
        ),
        
        # ACT 2: Confrontation (multiple chapters for complexity)
        Chapter(
            "Act II Part 1: Into the Unknown",
            _build_cinematic_scenes(per_chapter_act2, "exploration", "Jungle Exploration"),
            act="confrontation"
        ),
        Chapter(
            "Act II Part 2: Meeting the Giants",
            _build_cinematic_scenes(per_chapter_act2, "encounter", "Gentle Giants"),
            act="confrontation"
        ),
        Chapter(
            "Act II Part 3: Chaos Unleashed",
            _build_cinematic_scenes(per_chapter_act2, "danger", "T-Rex Encounter"),
            act="confrontation"
        ),
        Chapter(
            "Act II Part 4: Finding Sanctuary",
            _build_cinematic_scenes(per_chapter_act2, "shelter", "Crystal Cave"),
            act="confrontation"
        ),
        
        # ACT 3: Resolution
        Chapter(
            "Act III: The Journey Home",
            _build_cinematic_scenes(act3_duration, "resolution", "Departure and Reflection"),
            act="resolution"
        ),
    ]

    return Plan(
        title=prompt.strip(),
        chapters=chapters,
        total_seconds=total_seconds
    )
