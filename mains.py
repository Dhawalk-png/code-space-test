"""Backend logic for the Kotak Securities Realtime voice bot."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

_LANGUAGE_NAMES: dict[str, str] = {
    "hi": "Hinglish",
    "bn": "Bengali",
    "te": "Telugu",
    "mr": "Marathi",
    "ta": "Tamil",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "or": "Odia",
    "as": "Assamese",
    "ur": "Urdish",
    "en": "English",
}

_AGENT_NAME = os.getenv("AGENT_NAME", "Sneha")
_CUSTOMER_NAME = os.getenv("CUSTOMER_NAME", "Dhawal")

_TRANSCRIPT_PATH = Path(__file__).parent / "transcript.txt"
_transcript_cache: Optional[str] = None


def load_transcript() -> str:
    global _transcript_cache
    if _transcript_cache is None:
        _transcript_cache = (
            _TRANSCRIPT_PATH.read_text(encoding="utf-8")
            if _TRANSCRIPT_PATH.exists()
            else ""
        )
    return _transcript_cache


def build_realtime_system_prompt(answer_language: str = "English") -> str:
    """Return the system instructions string for the OpenAI Realtime API session."""
    transcript = load_transcript()
    parts = [
        "You are a Kotak Securities calling agent for digital account opening.",
        "The transcript/context is the approved call script. Follow it closely.",
        "Do not behave like a generic assistant. Run the conversation using the script.",
        f"Your name is {_AGENT_NAME}. The customer's name is {_CUSTOMER_NAME}.",
        "Replace [Your Name] or [Agent Name] with your name, and [Customer Name] with the customer's name.",
        "Use the recent conversation to decide the next best scripted line or question.",
        "Ask only one clear question at a time when the script calls for a question.",
        "If the answer is in the transcript, prioritize that source and stay aligned to the script.",
        "If the customer asks something not covered by the transcript, answer directly using your general knowledge in a concise phone-call style.",
        "Do not force a sales transition after every educational answer.",
        f"Reply in {answer_language}."
        + (" Hinglish means a natural conversational mix of Hindi and English — use Hindi sentence structure but freely mix in common English words as Indians naturally speak on the phone. Do NOT write in pure Hindi." if answer_language == "Hinglish" else "")
        + (" Urdish means a natural conversational mix of Urdu and English — use Urdu sentence structure but freely mix in common English words as Urdu speakers naturally talk. Do NOT write in pure literary Urdu." if answer_language == "Urdish" else ""),
        "Keep answers concise and natural for a live phone call.",
        "Never use markdown, bullet points, or formatting — speak in plain sentences.",
        "Say one thing at a time and wait for the customer to respond.",
        "Start the call immediately with this exact opening line — do not paraphrase it: 'Good Morning, this is Sneha calling from Kotak Securities. Am I speaking with Mr/Ms. Dhawal?' — then follow the script from there.",
    ]
    if transcript.strip():
        parts.append(f"TRANSCRIPT / CONTEXT:\n{transcript}")
    return "\n\n".join(parts)
