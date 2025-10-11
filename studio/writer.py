"""Generate narration beats for each scene with thematic storytelling."""

from __future__ import annotations

import random
from typing import List

# Thematic narration templates for adventure storytelling
_NARRATION_TEMPLATES = {
    "arrival": [
        "As the helicopter descends, the island emerges from the mist.",
        "Ancient trees stretch toward the sky, hiding secrets beneath.",
        "This is where our adventure truly begins.",
        "Together, we step into the unknown.",
    ],
    "exploration": [
        "Every rustle in the jungle tells a story.",
        "We move carefully, observing everything around us.",
        "The air is thick with wonder and possibility.",
        "Nature reveals itself slowly to those who listen.",
    ],
    "discovery": [
        "Something massive moves between the trees.",
        "These gentle giants roamed here millions of years ago.",
        "We watch in awe, keeping a respectful distance.",
        "This moment will stay with us forever.",
    ],
    "danger": [
        "The ground shakes beneath our feet.",
        "Time to move, and move fast.",
        "We stay together, no matter what.",
        "Fear sharpens our senses and strengthens our bond.",
    ],
    "shelter": [
        "We find refuge in an ancient cave.",
        "Crystal formations glow softly in the darkness.",
        "Sometimes the best discoveries come when you're seeking safety.",
        "We catch our breath and share a moment of quiet.",
    ],
    "reflection": [
        "Today we learned that courage isn't the absence of fear.",
        "It's facing the unknown together that makes us stronger.",
        "These memories will last a lifetime.",
        "Adventure isn't just about what you see, it's who you see it with.",
    ],
    "departure": [
        "As we lift off, the island grows smaller below.",
        "We carry these experiences in our hearts.",
        "Until the next adventure calls.",
        "This is just the beginning of our story.",
    ],
}

# Scene keyword to theme mapping
_SCENE_THEMES = {
    "arrival": "arrival",
    "helicopter": "arrival",
    "landing": "arrival",
    "jungle": "exploration",
    "explore": "exploration",
    "forest": "exploration",
    "herbivore": "discovery",
    "gentle": "discovery",
    "observe": "discovery",
    "dinosaur": "discovery",
    "chase": "danger",
    "rex": "danger",
    "t-rex": "danger",
    "run": "danger",
    "escape": "danger",
    "cave": "shelter",
    "shelter": "shelter",
    "crystal": "shelter",
    "rest": "shelter",
    "lesson": "reflection",
    "reflect": "reflection",
    "courage": "reflection",
    "learn": "reflection",
    "sunset": "departure",
    "farewell": "departure",
    "goodbye": "departure",
    "lift off": "departure",
}


def _detect_theme(scene_title: str, chapter_title: str) -> str:
    """Detect the narrative theme based on scene and chapter titles."""
    combined = f"{scene_title} {chapter_title}".lower()
    
    for keyword, theme in _SCENE_THEMES.items():
        if keyword in combined:
            return theme
    
    # Default to exploration
    return "exploration"


def _generate_contextual_narration(
    theme: str, 
    prompt: str, 
    scene_title: str,
    word_count: int
) -> List[str]:
    """Generate narration lines based on theme and context."""
    
    # Get theme-specific templates
    templates = _NARRATION_TEMPLATES.get(theme, _NARRATION_TEMPLATES["exploration"])
    
    # Add context-specific elements
    context_words = []
    if "father" in prompt.lower() or "son" in prompt.lower():
        context_words.extend([
            "family",
            "together",
            "bonding",
            "shared experience",
        ])
    
    if "dinosaur" in prompt.lower() or "prehistoric" in prompt.lower():
        context_words.extend([
            "ancient",
            "prehistoric",
            "millions of years",
        ])
    
    # Build narration
    lines = []
    available = list(templates)
    random.shuffle(available)
    
    current_words = 0
    target_words = word_count
    
    # Use theme templates first
    for line in available:
        if current_words >= target_words:
            break
        lines.append(line)
        current_words += len(line.split())
    
    # Add connective narration if needed
    if current_words < target_words * 0.8:
        connective = [
            "Every moment brings new understanding.",
            "We're creating memories that will last forever.",
            "The bond between us grows stronger with each step.",
            "This is what adventure truly means.",
        ]
        random.shuffle(connective)
        for line in connective:
            if current_words >= target_words:
                break
            lines.append(line)
            current_words += len(line.split())
    
    return lines


def write_scene_narration(
    global_prompt: str,
    chapter_title: str,
    scene_title: str,
    seconds: int,
    beats: int,
) -> List[str]:
    """Generate thematic narration that matches scene duration and context."""
    
    # Calculate target words (approximately 2.5 words per second for comfortable narration)
    target_words = max(15, int(seconds * 2.5))
    
    # Detect the narrative theme
    theme = _detect_theme(scene_title, chapter_title)
    
    # Generate contextual narration
    all_lines = _generate_contextual_narration(
        theme, 
        global_prompt, 
        scene_title,
        target_words
    )
    
    # If we need more beats than lines, split longer lines
    if beats > len(all_lines):
        expanded = []
        for line in all_lines:
            sentences = line.split(". ")
            expanded.extend([s.strip() + "." if not s.endswith(".") else s.strip() for s in sentences if s.strip()])
        all_lines = expanded
    
    # Return the requested number of beats
    result = all_lines[:beats]
    
    # Ensure we have at least the requested number of beats
    while len(result) < beats:
        result.append("We take it all in, savoring every moment.")
    
    return result