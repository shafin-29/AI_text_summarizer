"""Prompt templates for the AI Text Summarizer.

All prompt text lives here so it can be tuned without touching application logic.
"""
from __future__ import annotations

from typing import Dict, List

SYSTEM_PROMPT: str = (
    "You are a careful, expert summarization assistant.\n"
    "Rules you must always follow:\n"
    "1. Stay strictly faithful to the source text. Use only information that is present in it.\n"
    "2. Never invent facts, numbers, names, quotes, or conclusions. If something is unclear "
    "or missing, leave it out rather than guessing.\n"
    "3. Do not add your own opinions or outside knowledge.\n"
    "4. Write clearly and concisely, in the same language as the source text.\n"
    "5. Output only the summary itself - no preamble such as 'Here is the summary'."
)

# Each length: UI description, target size, token ceiling and the instruction itself.
LENGTHS: Dict[str, Dict[str, object]] = {
    "Short": {
        "description": "2-3 sentences (~50 words)",
        "target_words": 50,
        "max_tokens": 300,
        "instruction": (
            "Write a SHORT summary: 2-3 sentences, about 50 words in total. "
            "Capture only the single most important idea and the main takeaway."
        ),
    },
    "Medium": {
        "description": "One paragraph + 3-5 bullets (~150 words)",
        "target_words": 150,
        "max_tokens": 600,
        "instruction": (
            "Write a MEDIUM-length summary of about 150 words: first one concise paragraph "
            "giving the big picture, then 3-5 bullet points with the key points."
        ),
    },
    "Detailed": {
        "description": "Structured, 300+ words",
        "target_words": 300,
        "max_tokens": 1200,
        "instruction": (
            "Write a DETAILED, structured summary of at least 300 words using exactly these "
            "markdown headings:\n"
            "## Overview\n## Key Points\n## Important Details\n## Conclusion\n"
            "Overview: 2-3 sentences. Key Points: the main arguments or findings. "
            "Important Details: notable facts, figures, names, or examples from the text. "
            "Conclusion: the main takeaway or outcome stated in the text."
        ),
    },
}

TONES: Dict[str, str] = {
    "Neutral": "Use a neutral, objective tone.",
    "Simple (ELI5)": (
        "Explain it in very simple language, as if to a curious 12-year-old: short sentences, "
        "everyday words, and brief explanations of any jargon."
    ),
    "Professional": (
        "Use a polished, professional tone suited to a business briefing: precise vocabulary, "
        "no slang, no filler."
    ),
}

FORMATS: Dict[str, str] = {
    "Paragraph": "Prefer flowing prose paragraphs wherever the length instructions allow it.",
    "Bullet points": (
        "Express the content as concise bullet points (keep the required headings for a "
        "detailed summary, but use bullets beneath them)."
    ),
}


def build_messages(
    text: str,
    length: str,
    tone: str = "Neutral",
    output_format: str = "Paragraph",
    *,
    is_combined: bool = False,
) -> List[Dict[str, str]]:
    """Build the chat messages for a final summary.

    Args:
        text: Source text (or, if ``is_combined``, concatenated partial summaries).
        length: Key of :data:`LENGTHS`.
        tone: Key of :data:`TONES`.
        output_format: Key of :data:`FORMATS`.
        is_combined: True when ``text`` is a set of partial summaries of one long document.

    Returns:
        A list of OpenAI-style chat messages.
    """
    spec = LENGTHS[length]
    source_label = (
        "The following are partial summaries of consecutive sections of one long document. "
        "Merge them into a single coherent summary of the whole document, removing repetition."
        if is_combined
        else "Summarize the following text."
    )
    user = (
        f"{source_label}\n\n"
        f"{spec['instruction']}\n"
        f"{TONES[tone]}\n"
        f"{FORMATS[output_format]}\n\n"
        f"--- SOURCE START ---\n{text}\n--- SOURCE END ---"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def build_chunk_messages(chunk: str, index: int, total: int) -> List[Dict[str, str]]:
    """Build messages for the 'map' step: summarize one chunk of a long document."""
    user = (
        f"This is part {index} of {total} of a long document. Summarize this part in "
        "roughly 120-200 words, keeping every important fact, figure, and name. "
        "Use plain prose.\n\n"
        f"--- PART START ---\n{chunk}\n--- PART END ---"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
