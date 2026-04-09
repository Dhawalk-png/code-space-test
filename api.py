"""HTTP API for the local voice bot backend."""

from __future__ import annotations

import json
import os
import io
import re
import tempfile
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).parent
TRANSCRIPT_PATH = BASE_DIR / "transcript.txt"
LOCAL_UI_PATH = BASE_DIR / "realtime.html"

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "hi": "Hinglish",
    "ur": "Urdish",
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
}


def _normalize_supported_lang(lang: str | None, fallback: str = "en") -> str:
    code = str(lang or "").strip().lower()
    if code in SUPPORTED_LANGUAGES:
        return code
    return fallback


def _forced_outbound_lang() -> str | None:
    forced = os.getenv("OUTBOUND_FORCE_LANG", "").strip().lower()
    if forced in SUPPORTED_LANGUAGES:
        return forced
    return None


def _resolve_response_lang(detected: str, fallback: str = "en") -> str:
    forced = _forced_outbound_lang()
    if forced:
        return forced
    return _normalize_supported_lang(detected, fallback=fallback)


TRANSLATION_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ur": "Urdu",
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
}

_DIRECT_RESPONSE_LANGUAGES = {"en", "hi"}

_LOCAL_MODEL_DIR = BASE_DIR / "models"
_OPENING_LINE = (
    "Good Morning, this is Sneha calling from Kotak Securities. "
    "Am I speaking with Dhawal?"
)
_COST_LOG_PATH = BASE_DIR / "cost_log.jsonl"
_CONVERSATIONS_DIR = BASE_DIR / "conversations"
_SCRIPT_STAGE_ORDER = [
    "greeting",
    "purpose_of_call",
    "objection_handling",
    "app_download_check",
    "customer_profiling",
    "plan_pitch",
    "account_completion",
]
_SCRIPT_STAGE_OBJECTIVES = {
    "greeting": "Confirm you are speaking with the customer and establish the call opening.",
    "purpose_of_call": "Explain why you are calling and ask whether the customer can proceed now.",
    "objection_handling": "Handle the customer's busy objection and bring the conversation back to proceeding now.",
    "app_download_check": "Check whether the customer has the Kotak Neo app open and guide them to resume the journey.",
    "customer_profiling": "Understand whether the customer is new or experienced and identify their investing or trading profile.",
    "plan_pitch": "Present only the relevant plan pitch from the script based on the customer's profile.",
    "account_completion": "Guide the customer through the pending account opening steps without leaving the script.",
}
_SCRIPT_STAGE_RESUME_GUIDANCE = {
    "greeting": "Resume by confirming you are speaking with Dhawal, then move into the purpose of the call.",
    "purpose_of_call": "Resume by briefly restating the purpose and asking whether the customer can proceed now.",
    "objection_handling": "Resume by acknowledging the customer is busy and asking for 3 to 5 minutes to finish the pending steps now.",
    "app_download_check": "Resume by checking whether the customer has the Kotak Neo app downloaded or open, then guide the next app step.",
    "customer_profiling": "Resume by asking the profiling question about prior investing or trading experience.",
    "plan_pitch": "Resume by continuing the relevant Kotak plan pitch and asking whether the customer wants to proceed.",
    "account_completion": "Resume by guiding the customer through the next account-opening step inside Kotak Neo or the account-opening page.",
}
_openai_client: Any = None
_rag_chunks: list[str] = []
_rag_signature: str = ""
_whisper_model: Any = None
_WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
_whisper_device = "cpu"
_piper_voice: Any = None
_PIPER_MODEL_PATH = _LOCAL_MODEL_DIR / "piper" / "en_US-lessac-medium.onnx"
_PIPER_CONFIG_PATH = _LOCAL_MODEL_DIR / "piper" / "en_US-lessac-medium.onnx.json"

app = FastAPI(title="Voice Bot Backend", version="1.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": str(exc.detail)},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"error": f"Unhandled server error: {exc}"},
    )


class TranscriptUpdateRequest(BaseModel):
    content: str = Field(default="")


def _parse_history_payload(raw_history: Any) -> list[dict] | None:
    if isinstance(raw_history, list):
        return raw_history
    if isinstance(raw_history, str):
        try:
            parsed = json.loads(raw_history)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _read_transcript() -> str:
    if TRANSCRIPT_PATH.exists():
        return TRANSCRIPT_PATH.read_text(encoding="utf-8")
    return ""


def _normalize_spoken_script_text(text: str) -> str:
    cleaned = str(text or "")
    replacements = {
        "Mr/Ms.": "",
        "Mr./Miss": "",
        "sir/ma'am": "sir or ma'am",
        "Sir/Ma'am": "Sir or Ma'am",
        "and/or": "or",
        "w/": "with ",
        "MTF Pitch / Trade Free Pro plan": "MTF Pitch or Trade Free Pro plan",
        "Trade Free Pro Plan or Trade Free plan": "Trade Free Pro Plan or Trade Free plan",
    }
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)

    cleaned = re.sub(r"\[.*?\]", "", cleaned)
    cleaned = re.sub(r"\bOR\b", "or", cleaned)
    cleaned = re.sub(r"\s+/\s+", " or ", cleaned)
    cleaned = re.sub(r"(?<=\w)/(?!/)(?=\w)", " or ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return cleaned.strip()


def _script_opening_line() -> str:
    transcript = _read_transcript()
    if transcript:
        for raw_line in transcript.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.lower().startswith("agent:"):
                candidate = line.split(":", 1)[1].strip()
                candidate = _normalize_spoken_script_text(candidate)
                if candidate:
                    return candidate
    return _OPENING_LINE


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _wav_duration_seconds(audio_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate <= 0:
                return 0.0
            return max(0.0, float(frames) / float(rate))
    except Exception:
        return 0.0


def _append_cost_log(entry: dict[str, Any]) -> None:
    if os.getenv("COST_MONITOR_ENABLED", "1") != "1":
        return
    try:
        with _COST_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _conversation_file_path(conversation_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(conversation_id or "").strip())
    if not safe_id:
        safe_id = uuid.uuid4().hex
    return _CONVERSATIONS_DIR / f"{safe_id}.json"


def _load_conversation(conversation_id: str) -> dict[str, Any]:
    path = _conversation_file_path(conversation_id)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_conversation(record: dict[str, Any]) -> None:
    try:
        _CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)
        conversation_id = str(record.get("conversation_id") or uuid.uuid4().hex)
        record["conversation_id"] = conversation_id
        record["updated_at"] = int(time.time())
        _conversation_file_path(conversation_id).write_text(
            json.dumps(record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _ensure_conversation(conversation_id: str | None, lang: str = "en") -> tuple[str, dict[str, Any]]:
    resolved_id = str(conversation_id or uuid.uuid4().hex)
    record = _load_conversation(resolved_id)
    if not record:
        record = {
            "conversation_id": resolved_id,
            "created_at": int(time.time()),
            "updated_at": int(time.time()),
            "language": lang,
            "turns": [],
        }
    elif lang:
        record["language"] = lang
    return resolved_id, record


def _append_conversation_turn(
    conversation_id: str | None,
    lang: str,
    role: str,
    content: str,
    *,
    stage: str = "",
    content_en: str = "",
    metadata: dict[str, Any] | None = None,
) -> str:
    if os.getenv("SAVE_CONVERSATIONS_JSON", "1") != "1":
        return str(conversation_id or "")
    resolved_id, record = _ensure_conversation(conversation_id, lang=lang)
    turns = record.setdefault("turns", [])
    turns.append(
        {
            "ts": int(time.time()),
            "role": role,
            "content": content,
            "content_en": content_en or content,
            "stage": stage,
            "metadata": metadata or {},
        }
    )
    if stage:
        record["current_stage"] = stage
    _save_conversation(record)
    return resolved_id


def _conversation_recent_history(record: dict[str, Any], max_turns: int = 10) -> list[dict[str, str]]:
    turns = record.get("turns") if isinstance(record.get("turns"), list) else []
    history: list[dict[str, str]] = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        if role not in {"assistant", "user"}:
            continue
        content = str(turn.get("content_en") or turn.get("content") or "").strip()
        if not content:
            continue
        history.append({"role": str(role), "content": content})
    keep = max(1, int(os.getenv("CONVERSATION_CONTEXT_TURNS", str(max_turns))))
    return history[-keep:]


def _conversation_last_stage(record: dict[str, Any]) -> str:
    current_stage = _normalize_stage(record.get("current_stage")) if isinstance(record, dict) else ""
    if current_stage:
        return current_stage

    turns = record.get("turns") if isinstance(record.get("turns"), list) else []
    for turn in reversed(turns):
        if not isinstance(turn, dict):
            continue
        stage = _normalize_stage(turn.get("stage"))
        if stage:
            return stage
    return ""


def _prepare_conversation_context(
    conversation_id: str | None,
    parsed_history: list[dict] | None,
    stage: str | None,
) -> tuple[dict[str, Any], list[dict], str]:
    record = _load_conversation(str(conversation_id or "")) if conversation_id else {}
    persisted_history = _conversation_recent_history(record)
    persisted_stage = _conversation_last_stage(record)
    explicit_stage = _normalize_stage(stage)

    effective_history: list[dict] | None = persisted_history or parsed_history or []
    effective_stage = explicit_stage or persisted_stage
    if effective_stage == "greeting" and persisted_stage and persisted_stage != "greeting":
        effective_stage = persisted_stage

    return record, effective_history, effective_stage


def _llm_cost_estimate_usd(prompt_tokens: int, completion_tokens: int, model: str) -> float:
    # Override using env for live pricing updates.
    # Prices are USD per 1M tokens.
    default_in = 0.15
    default_out = 0.60
    if "gpt-4o" in (model or "") and "mini" not in (model or ""):
        default_in = 2.50
        default_out = 10.00

    in_rate = float(os.getenv("COST_LLM_INPUT_USD_PER_1M", str(default_in)))
    out_rate = float(os.getenv("COST_LLM_OUTPUT_USD_PER_1M", str(default_out)))
    return ((max(0, prompt_tokens) * in_rate) + (max(0, completion_tokens) * out_rate)) / 1_000_000.0


def _stt_cost_estimate_usd(audio_seconds: float, provider: str) -> float:
    if provider != "openai":
        return 0.0
    usd_per_min = float(os.getenv("COST_STT_USD_PER_MIN", "0.006"))
    minutes = max(0.0, audio_seconds) / 60.0
    return minutes * usd_per_min


def _tts_cost_estimate_usd(text: str, provider: str) -> float:
    if provider != "openai":
        return 0.0
    usd_per_1m_chars = float(os.getenv("COST_TTS_USD_PER_1M_CHARS", "15.0"))
    char_count = len(str(text or ""))
    return (max(0, char_count) * usd_per_1m_chars) / 1_000_000.0


def _get_openai_client() -> Any:
    global _openai_client
    if _openai_client is not None:
        return _openai_client

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing in environment")

    try:
        from openai import OpenAI
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("openai package is not available. Install dependencies first.") from exc

    _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def _knowledge_files() -> list[Path]:
    files = [TRANSCRIPT_PATH]
    files.extend(sorted(BASE_DIR.glob("*.docx")))
    return [f for f in files if f.exists()]


def _current_knowledge_signature() -> str:
    parts: list[str] = []
    for path in _knowledge_files():
        stat = path.stat()
        parts.append(f"{path.name}:{stat.st_mtime_ns}:{stat.st_size}")
    return "|".join(parts)


def _read_docx_text(path: Path) -> str:
    try:
        from docx import Document
    except Exception:
        return ""
    try:
        doc = Document(str(path))
        lines = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        return "\n".join(lines)
    except Exception:
        return ""


def _collect_knowledge_text() -> str:
    sections: list[str] = []
    transcript = _normalize_spoken_script_text(_read_transcript().strip())
    if transcript:
        sections.append(f"TRANSCRIPT:\n{transcript}")

    for doc_path in sorted(BASE_DIR.glob("*.docx")):
        doc_text = _read_docx_text(doc_path).strip()
        if doc_text:
            sections.append(f"DOC {doc_path.name}:\n{_normalize_spoken_script_text(doc_text)}")

    return "\n\n".join(sections)


def _chunk_text(text: str, chunk_size: int = 320, overlap: int = 64) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return []

    chunks: list[str] = []
    start = 0
    n = len(clean)
    while start < n:
        end = min(n, start + chunk_size)
        snippet = clean[start:end].strip()
        if snippet:
            chunks.append(snippet)
        if end >= n:
            break
        start = max(0, end - overlap)
    return chunks


def _ensure_knowledge_chunks() -> None:
    global _rag_chunks, _rag_signature

    new_signature = _current_knowledge_signature()
    if _rag_signature == new_signature and _rag_chunks:
        return

    text_blob = _collect_knowledge_text()
    _rag_chunks = _chunk_text(text_blob)
    _rag_signature = new_signature


def _simple_tokenize(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-zA-Z0-9']+", text.lower()) if len(token) > 2]


def _simple_overlap_score(query_tokens: set[str], chunk: str) -> int:
    if not query_tokens:
        return 0
    chunk_tokens = set(_simple_tokenize(chunk))
    return len(query_tokens & chunk_tokens)


def _retrieve_context(query: str, top_k: int = 2) -> list[str]:
    _ensure_knowledge_chunks()
    if not _rag_chunks:
        return []

    chunk_char_limit = max(120, int(os.getenv("RAG_CHUNK_CHAR_LIMIT", "420")))
    query_tokens = set(_simple_tokenize(query))
    ranked = sorted(
        _rag_chunks,
        key=lambda chunk: (_simple_overlap_score(query_tokens, chunk), len(chunk)),
        reverse=True,
    )

    result: list[str] = []
    for chunk in ranked[: max(1, top_k)]:
        snippet = chunk[:chunk_char_limit]
        if snippet and snippet not in result:
            result.append(snippet)
    return result


def _map_history(raw_history: list[dict] | None) -> list[dict[str, str]]:
    if not raw_history:
        return []

    mapped: list[dict[str, str]] = []
    for item in raw_history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if role == "assistant":
            mapped.append({"role": "assistant", "content": content})
        elif role == "user":
            mapped.append({"role": "user", "content": content})
    return mapped


def _detect_script_stage(items: list[dict[str, str]]) -> str:
    combined = " ".join(item["content"].lower() for item in items)
    if (
        "downloaded the kotak neo app" in combined
        or "please open the app" in combined
        or "enter your name and registered mobile number" in combined
    ):
        return "account_completion"
    if "margin trading facility" in combined or "trade free pro" in combined:
        return "plan_pitch"
    if "invested or traded in the stock market before" in combined or "mutual funds" in combined:
        return "customer_profiling"
    if "download the kotak neo app" in combined or "search for 'kotak neo'" in combined:
        return "app_download_check"
    if "i understand that you're busy" in combined or "this will only take 3" in combined:
        return "objection_handling"
    if "started opening a demat account" in combined or "shall we proceed now" in combined:
        return "purpose_of_call"
    return "greeting"


def _normalize_stage(stage: str | None) -> str:
    if not stage:
        return ""
    normalized = stage.strip().lower()
    if normalized in _SCRIPT_STAGE_OBJECTIVES:
        return normalized
    return ""


def _contains_any(text: str, phrases: list[str]) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in phrases)


def _auto_detect_lang_from_text(text: str, fallback: str = "en") -> str:
    if os.getenv("AUTO_DETECT_LANG", "1") != "1":
        return fallback

    content = (text or "").strip()
    if not content:
        return fallback

    # Script-based checks.
    if re.search(r"[\u0980-\u09FF]", content):
        return "bn"
    if re.search(r"[\u0C00-\u0C7F]", content):
        return "te"
    if re.search(r"[\u0B80-\u0BFF]", content):
        return "ta"
    if re.search(r"[\u0A80-\u0AFF]", content):
        return "gu"
    if re.search(r"[\u0C80-\u0CFF]", content):
        return "kn"
    if re.search(r"[\u0D00-\u0D7F]", content):
        return "ml"
    if re.search(r"[\u0A00-\u0A7F]", content):
        return "pa"
    if re.search(r"[\u0B00-\u0B7F]", content):
        return "or"
    if re.search(r"[\u0980-\u09FF]", content) and re.search(r"[ৰৱ]", content):
        return "as"
    if re.search(r"[\u0600-\u06FF]", content):
        return "ur"
    if re.search(r"[\u0900-\u097F]", content):
        return "hi"

    lowered = content.lower()
    romanized_cues: list[tuple[str, str]] = [
        ("hi", r"\b(kya|kaise|kyun|nahi|haan|hanji|namaste|dhanyavaad|kripya|theek|thik|thik hai|theek hai|samjha|samajh|achha|accha|boliye|kar do|karna|ho gaya|chahiye|nahi chahiye|baat|samajh gaya|samajh gaye|madad)\b"),
        ("ur", r"\b(salaam|aap|shukriya|janab|meherbani)\b"),
        ("bn", r"\b(ami|apni|bhalo|dhonnobad|kemon)\b"),
        ("te", r"\b(endi|ela|meeru|dhanyavadalu|bagunnara)\b"),
        ("mr", r"\b(kay|tumhi|dhanyavad|barobar|ahe)\b"),
        ("ta", r"\b(vanakkam|nandri|ungal|enna|epadi)\b"),
        ("gu", r"\b(kem cho|majama|aabhar|shu|tame)\b"),
        ("kn", r"\b(namaskara|hegiddira|dhanyavada|yen|nimage)\b"),
        ("ml", r"\b(namaskaram|nanni|sukhamano|entha|ningal)\b"),
        ("pa", r"\b(sat sri akal|tusi|ki haal|dhannvaad|kidaan)\b"),
        ("or", r"\b(namaskar|kemiti|dhanyabad|apana|bhala)\b"),
        ("as", r"\b(namaskar|kenekoi|dhonyobad|apuni|bhal)\b"),
    ]

    for code, pattern in romanized_cues:
        if re.search(pattern, lowered):
            return code

    return fallback


def _should_translate_input(detected_lang: str) -> bool:
    return detected_lang not in _DIRECT_RESPONSE_LANGUAGES


def _should_translate_reply(target_lang: str) -> bool:
    return target_lang not in _DIRECT_RESPONSE_LANGUAGES


def _openai_translation_enabled() -> bool:
    return (
        os.getenv("TRANSLATE_VIA_OPENAI", "1") == "1"
        and bool(os.getenv("OPENAI_API_KEY", "").strip())
    )


def _translate_text_with_openai(text: str, source_lang: str, target_lang: str) -> str:
    content = (text or "").strip()
    if not content or source_lang == target_lang:
        return content
    if not _openai_translation_enabled():
        return content

    try:
        client = _get_openai_client()
    except Exception:
        return content

    source_name = TRANSLATION_LANGUAGE_NAMES.get(source_lang, source_lang)
    target_name = TRANSLATION_LANGUAGE_NAMES.get(target_lang, target_lang)
    model = os.getenv("OPENAI_TRANSLATION_MODEL", "gpt-4o-mini")

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a translation engine. Translate faithfully and naturally. "
                        "Return only the translated text, no notes."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Translate this from {source_name} to {target_name}.\n\n"
                        f"Text:\n{content}"
                    ),
                },
            ],
            temperature=0,
            max_tokens=max(80, int(os.getenv("OPENAI_TRANSLATION_MAX_TOKENS", "220"))),
        )
        out = ""
        if response.choices and response.choices[0].message:
            out = str(response.choices[0].message.content or "").strip()
        return out or content
    except Exception:
        return content


def _translate_history_to_english(history: list[dict] | None) -> list[dict] | None:
    if not history:
        return history
    keep_last = max(0, int(os.getenv("TRANSLATE_HISTORY_KEEP", "4")))
    if keep_last == 0:
        return history

    translated: list[dict] = []
    tail_start = max(0, len(history) - keep_last)

    for idx, item in enumerate(history):
        if not isinstance(item, dict):
            translated.append(item)
            continue

        role = item.get("role")
        content = item.get("content")
        if idx < tail_start or not isinstance(content, str) or not content.strip():
            translated.append(item)
            continue
        if role not in {"user", "assistant"}:
            translated.append(item)
            continue

        detected = _auto_detect_lang_from_text(content, fallback="en")
        if detected == "en":
            translated.append(item)
            continue

        translated_text = _translate_text_with_openai(content, detected, "en")
        cloned = dict(item)
        cloned["content"] = translated_text or content
        translated.append(cloned)

    return translated


def _resolve_current_stage(
    explicit_stage: str | None,
    items: list[dict[str, str]],
    user_text: str,
    *,
    dynamic_query: bool = False,
) -> str:
    base_stage = _normalize_stage(explicit_stage) or _detect_script_stage(items)
    if dynamic_query and base_stage:
        return base_stage

    lowered_user = user_text.lower()

    if base_stage == "greeting":
        return "purpose_of_call"
    if base_stage in {"purpose_of_call", "objection_handling"}:
        if _contains_any(lowered_user, ["busy", "later", "not free", "call later"]):
            return "objection_handling"
        if _contains_any(lowered_user, ["ok", "okay", "fine", "proceed", "continue", "yes"]):
            return "app_download_check"
        return base_stage
    if base_stage == "app_download_check":
        if _contains_any(
            lowered_user,
            ["new", "beginner", "first time", "invest", "trading", "mutual fund", "ipo"],
        ):
            return "customer_profiling"
        return base_stage
    if base_stage == "customer_profiling":
        if _contains_any(lowered_user, ["trade free", "mtf", "margin trading", "plan"]):
            return "plan_pitch"
        return base_stage
    if base_stage == "plan_pitch":
        if _contains_any(lowered_user, ["downloaded", "open the app", "otp", "mobile number"]):
            return "account_completion"
        return base_stage
    return base_stage


def _infer_next_stage(current_stage: str, reply_text: str) -> str:
    return _infer_next_stage_with_context(current_stage, reply_text, dynamic_query=False)


def _infer_next_stage_with_context(current_stage: str, reply_text: str, *, dynamic_query: bool) -> str:
    if dynamic_query:
        return current_stage

    lowered_reply = reply_text.lower()

    if _contains_any(
        lowered_reply,
        ["downloaded the kotak neo app", "please open the app", "search for 'kotak neo'"],
    ):
        return "app_download_check"
    if _contains_any(
        lowered_reply,
        ["invested or traded in the stock market before", "mutual funds", "ipos"],
    ):
        return "customer_profiling"
    if _contains_any(
        lowered_reply,
        ["trade free", "margin trading facility", "eligible for the trade free plan"],
    ):
        return "plan_pitch"
    if _contains_any(
        lowered_reply,
        ["enter your name and registered mobile number", "mobile otp", "resume the account opening process"],
    ):
        return "account_completion"
    if current_stage == "greeting":
        return "purpose_of_call"
    return current_stage


def _extract_customer_memory(items: list[dict[str, str]]) -> str:
    if not items:
        return ""

    summary_budget = max(200, int(os.getenv("MEMORY_SUMMARY_CHAR_LIMIT", "700")))
    user_lines = [item["content"].strip() for item in items if item["role"] == "user"]
    recent_user_lines = user_lines[-3:]
    latest_user = recent_user_lines[-1] if recent_user_lines else ""
    lowered_user = " ".join(line.lower() for line in recent_user_lines)

    facts: list[str] = [f"Current stage: {_detect_script_stage(items)}"]

    if any(word in lowered_user for word in ["busy", "call later", "not free", "later"]):
        facts.append("Customer objection: busy / asks for a quicker flow")
    if any(word in lowered_user for word in ["new", "beginner", "first time", "never invested"]):
        facts.append("Customer profile: beginner / first-time investor")
    if any(word in lowered_user for word in ["experienced", "already invest", "already investing", "trade", "trading"]):
        facts.append("Customer profile: has prior investing or trading exposure")
    if any(word in lowered_user for word in ["mutual fund", "ipo"]):
        facts.append("Customer interest: mutual funds or IPOs")
    if any(word in lowered_user for word in ["mtf", "margin trading"]):
        facts.append("Customer interest: margin trading facility")
    if any(word in lowered_user for word in ["downloaded", "open the app", "kotak neo"]):
        facts.append("Journey status: discussing Kotak Neo app / account completion steps")
    if latest_user:
        facts.append(f"Latest customer message: {latest_user[:220]}")

    summary = "\n".join(f"- {fact}" for fact in facts)
    return summary[:summary_budget]


def _is_dynamic_knowledge_query(user_text: str) -> bool:
    text = (user_text or "").strip().lower()
    if not text:
        return False

    if _contains_any(
        text,
        [
            "i am busy",
            "i'm busy",
            "call later",
            "not free",
            "yes",
            "yeah",
            "ok",
            "okay",
            "fine",
            "continue",
            "proceed",
            "downloaded",
            "i have downloaded",
            "i already downloaded",
            "i have the app",
            "i am new",
            "i'm new",
            "beginner",
            "first time",
            "i invest",
            "i trade",
            "i do trading",
            "i invest in mutual funds",
            "i already invest",
            "i use mtf",
            "i use margin trading",
        ],
    ):
        return False

    question_markers = [
        "what",
        "why",
        "how",
        "difference",
        "explain",
        "tell me",
        "meaning",
        "define",
        "can you explain",
        "could you explain",
        "help me understand",
    ]
    finance_terms = [
        "sip",
        "mutual fund",
        "mutual funds",
        "mtf",
        "margin trading",
        "stock",
        "equity",
        "ipo",
        "demat",
        "intraday",
        "delivery",
    ]

    has_question_signal = "?" in text or any(marker in text for marker in question_markers)
    has_finance_term = any(term in text for term in finance_terms)
    short_term_only = len(text.split()) <= 4 and has_finance_term
    info_seek_prefixes = [
        "what is",
        "what are",
        "how does",
        "how do",
        "why should",
        "why do",
        "difference between",
        "tell me about",
        "explain",
        "define",
    ]
    is_info_seek = any(text.startswith(prefix) for prefix in info_seek_prefixes)
    return has_question_signal or is_info_seek or short_term_only


def _is_end_call_request(user_text: str) -> bool:
    text = re.sub(r"\s+", " ", str(user_text or "").strip().lower())
    if not text:
        return False

    explicit_patterns = [
        r"\b(?:you can|we can|let'?s|lets|please)?\s*(?:end|close|cut|disconnect|terminate|stop)\s+(?:the\s+)?call\b",
        r"\b(?:hang up|disconnect)\b",
        r"\b(?:that(?:'s| is) all|thats all|nothing else|no more questions?|no further questions?)\b",
        r"\b(?:i am|i'm|we are|we're)\s+(?:done|satisfied)\b",
        r"\b(?:satisfied|happy)\s+(?:with|for)\s+(?:the\s+)?call\b",
        r"\b(?:call\s+(?:khatam|band)|phone\s+rakh\s+sakte\s+ho|call\s+cut\s+kar\s+do|call\s+band\s+kar\s+do|ab\s+call\s+band\s+kar\s+do|ab\s+end\s+kar\s+do|ab\s+rakh\s+do)\b",
        r"\b(?:bas\s+itna\s+hi|aur\s+koi\s+sawal\s+nahi|mera\s+kaam\s+ho\s+gaya|mujhe\s+samajh\s+aa\s+gaya|theek\s+hai\s+bye|thik\s+hai\s+bye)\b",
    ]
    if any(re.search(pattern, text) for pattern in explicit_patterns):
        return True

    short_closings = {
        "bye",
        "bye bye",
        "goodbye",
        "ok bye",
        "okay bye",
        "alright bye",
        "thanks bye",
        "thank you bye",
        "that helps bye",
        "thik hai bye",
        "theek hai bye",
    }
    if text in short_closings:
        return True

    satisfaction_markers = [
        "satisfied",
        "all clear",
        "clear now",
        "got it",
        "understood",
        "that helps",
        "helped me",
        "enough information",
        "all set",
        "samajh aaya",
        "samajh aa gaya",
        "samajh gaya",
        "ho gaya",
        "theek hai",
        "thik hai",
    ]
    close_markers = [
        "bye",
        "goodbye",
        "end",
        "close",
        "cut",
        "disconnect",
        "hang up",
        "done",
        "that's all",
        "that is all",
        "nothing else",
        "no more questions",
        "no further questions",
    ]
    if any(marker in text for marker in satisfaction_markers) and any(marker in text for marker in close_markers):
        return True

    if len(text.split()) <= 6 and ("bye" in text or "goodbye" in text):
        return True

    return False


def _build_local_system_prompt(
    lang: str,
    context_chunks: list[str],
    current_stage: str,
    is_first_turn: bool,
    dynamic_query: bool = False,
    prompt_cap: int = 1200,
) -> str:
    answer_language = SUPPORTED_LANGUAGES.get(lang, "English")
    script_chunk_count = max(1, int(os.getenv("SCRIPT_PROMPT_CHUNK_COUNT", "6")))
    evidence = "\n\n".join(
        [f"[{i + 1}] {chunk}" for i, chunk in enumerate(context_chunks[:script_chunk_count])]
    )

    has_script_evidence = bool(evidence.strip())

    sections = [
        "You are Sneha from Kotak Securities calling a customer named Dhawal.",
        "You are a customer care expert with 10 years of experience, and your tone should be confident, helpful, and professional.",
        (
            "STRICT SCRIPT-FIRST RULE: Treat the script lines as the primary and authoritative knowledge base. "
            "If the answer is available in those lines, answer strictly from that content and do not invent Kotak-specific details."
            if has_script_evidence
            else "SCRIPT FALLBACK RULE: No script evidence is available for this turn. "
            "You may answer using your own general knowledge in a concise phone-call style."
        ),
        f"Current script stage: {current_stage}.",
        f"Stage objective: {_SCRIPT_STAGE_OBJECTIVES.get(current_stage, _SCRIPT_STAGE_OBJECTIVES['greeting'])}",
        f"Resume instruction for this stage: {_SCRIPT_STAGE_RESUME_GUIDANCE.get(current_stage, _SCRIPT_STAGE_RESUME_GUIDANCE['greeting'])}",
        "Do not lose track of the stage. Stay in the current stage unless the customer's latest reply clearly allows moving to the immediate next stage.",
        "Follow the script flow step by step: Greeting → Purpose Of Call → Objection Handling → App Download Check → Customer Profiling → Plan Pitch → Account Completion. Do not jump ahead.",
        "Never restart the conversation, repeat the greeting, or introduce yourself again after the opening turn.",
        "Use a concise, phone-call style. Ask ONE question at a time. Keep replies under 3 sentences.",
        "Do not use markdown, bullets, or long paragraphs. Speak naturally as on a phone call.",
        "When script evidence exists, prefer script-grounded wording over free-form explanation.",
        "Stay anchored to the approved script for the sales flow.",
        f"IMPORTANT: You MUST reply ONLY in {answer_language}. Do NOT use any other language.",
        f"Reminder: every reply must be in {answer_language} only.",
    ]
    if is_first_turn:
        sections.append(f"This is the opening turn. Start with this exact line: '{_script_opening_line()}'")
    else:
        sections.append("This is not the first turn. Continue from the current stage and respond only to the latest customer input.")
    if dynamic_query:
        sections.append(
            "This turn is a direct knowledge question. Answer it clearly in 1 or 2 short sentences. If the answer exists in the script, use that. If not, answer from general knowledge without inventing Kotak-specific claims. After answering, immediately resume the SAME current stage with one short follow-up that matches the resume instruction. Do not restart the call and do not jump to a later stage."
        )
    else:
        sections.append(
            "If the customer is not asking a knowledge question, continue the scripted onboarding flow and avoid unnecessary explanation."
        )
    if evidence:
        sections.append(f"Script lines to follow:\n{evidence}")
    prompt = "\n\n".join(sections)
    return prompt[:prompt_cap]


def _trim_history_items(items: list[dict[str, str]], keep_last: int = 3) -> list[dict[str, str]]:
    per_message_limit = max(120, int(os.getenv("HISTORY_MESSAGE_CHAR_LIMIT", "500")))
    total_history_budget = max(per_message_limit, int(os.getenv("HISTORY_TOTAL_CHAR_BUDGET", "4000")))

    trimmed: list[dict[str, str]] = []
    total_chars = 0
    for item in reversed(items[-keep_last:]):
        content = item["content"][:per_message_limit].strip()
        if not content:
            continue
        projected = total_chars + len(content)
        if trimmed and projected > total_history_budget:
            break
        trimmed.append({"role": item["role"], "content": content})
        total_chars = projected

    trimmed.reverse()
    return trimmed


def _generate_openai_reply(
    user_text: str,
    lang: str,
    history: list[dict] | None,
    stage: str | None,
    minimal: bool = False,
) -> tuple[str, list[str], str, dict[str, Any]]:
    user_text_limit = max(120, int(os.getenv("USER_TEXT_CHAR_LIMIT", "600")))
    user_text = user_text[:user_text_limit]
    fast_mode = os.getenv("LOCAL_FAST_MODE", "0") == "1"
    dynamic_query = _is_dynamic_knowledge_query(user_text)

    top_k_default = 1 if minimal else 2
    top_k = int(os.getenv("RAG_TOP_K", str(top_k_default)))
    if dynamic_query and not minimal:
        top_k = max(top_k, int(os.getenv("RAG_TOP_K_DYNAMIC", "3")))
    if fast_mode and not minimal:
        top_k = 0

    retrieved: list[str] = []
    if top_k > 0:
        retrieved = _retrieve_context(user_text, top_k=top_k)
    if minimal:
        retrieved = retrieved[:1]
    mapped_history = _map_history(history)
    current_stage = _resolve_current_stage(
        stage,
        mapped_history,
        user_text,
        dynamic_query=dynamic_query,
    )
    assistant_turns = sum(1 for item in mapped_history if item.get("role") == "assistant")
    is_first_turn = assistant_turns == 0 and current_stage == "greeting"
    system_prompt = _build_local_system_prompt(
        lang,
        retrieved,
        current_stage=current_stage,
        is_first_turn=is_first_turn,
        dynamic_query=dynamic_query,
        prompt_cap=(
            int(os.getenv("MINIMAL_SYSTEM_PROMPT_CAP", "1200"))
            if minimal
            else int(os.getenv("SYSTEM_PROMPT_CAP", "2400"))
        ),
    )
    client = _get_openai_client()

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if not minimal:
        memory_summary = _extract_customer_memory(mapped_history)
        if memory_summary:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Conversation memory from earlier turns. Use this only to maintain continuity, "
                        "but still follow the retrieved script strictly:\n"
                        f"{memory_summary}"
                    ),
                }
            )

        history_keep = max(1, int(os.getenv("LOCAL_HISTORY_KEEP", "2")))
        if fast_mode:
            history_keep = min(history_keep, 1)
        messages.extend(_trim_history_items(mapped_history, keep_last=history_keep))
    messages.append({"role": "user", "content": user_text})

    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
    top_p = float(os.getenv("OPENAI_TOP_P", "0.9"))
    max_tokens = int(os.getenv("OPENAI_MAX_TOKENS", "120"))
    if fast_mode and not minimal:
        temperature = min(temperature, 0.25)
        top_p = min(top_p, 0.8)
        max_tokens = min(max_tokens, 48)
    if minimal:
        temperature = 0.2
        top_p = 0.8
        max_tokens = min(max_tokens, 80)

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    content = ""
    if response.choices and response.choices[0].message:
        content = response.choices[0].message.content or ""

    usage_data: dict[str, Any] = {
        "model": model,
        "prompt_tokens": _safe_int(getattr(getattr(response, "usage", None), "prompt_tokens", 0)),
        "completion_tokens": _safe_int(getattr(getattr(response, "usage", None), "completion_tokens", 0)),
        "total_tokens": _safe_int(getattr(getattr(response, "usage", None), "total_tokens", 0)),
    }
    next_stage = _infer_next_stage_with_context(
        current_stage,
        content or "",
        dynamic_query=dynamic_query,
    )
    return (content or "").strip(), retrieved, next_stage, usage_data


def _get_piper_voice() -> Any:
    global _piper_voice
    if _piper_voice is not None:
        return _piper_voice

    try:
        from piper import PiperVoice
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "piper-tts is not available. Run: pip install piper-tts"
        ) from exc

    if not _PIPER_MODEL_PATH.exists():
        raise RuntimeError(
            f"Piper voice model not found at {_PIPER_MODEL_PATH}. "
            "Download en_US-lessac-medium.onnx from https://huggingface.co/rhasspy/piper-voices"
        )

    config = str(_PIPER_CONFIG_PATH) if _PIPER_CONFIG_PATH.exists() else None
    _piper_voice = PiperVoice.load(str(_PIPER_MODEL_PATH), config_path=config, use_cuda=False)
    return _piper_voice


def _synthesize_tts(text: str, lang: str = "en") -> bytes:
    provider = os.getenv("TTS_PROVIDER", "openai").strip().lower()
    if provider == "openai":
        return _synthesize_tts_with_openai(text=text, lang=lang)

    lang = (lang or "en").strip().lower()
    if lang != "en":
        # Non-English audio is handled in the browser. Backend keeps a cheap English
        # fallback so calls do not fail if the frontend hits this endpoint directly.
        fallback_text = _translate_text_with_openai(text, lang, "en") or text
        text = fallback_text

    voice = _get_piper_voice()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf)
    buf.seek(0)
    return buf.read()


def _synthesize_tts_with_openai(text: str, lang: str = "en") -> bytes:
    client = _get_openai_client()
    model = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts").strip() or "gpt-4o-mini-tts"
    voice = os.getenv("OPENAI_TTS_VOICE", "alloy").strip() or "alloy"
    audio_format = os.getenv("OPENAI_TTS_FORMAT", "wav").strip().lower() or "wav"

    rendered_text = str(text or "").strip()
    normalized_lang = _normalize_supported_lang(lang, fallback="en")
    if normalized_lang != "en":
        rendered_text = _translate_text_with_openai(rendered_text, normalized_lang, "en") or rendered_text

    try:
        response = client.audio.speech.create(
            model=model,
            voice=voice,
            input=rendered_text,
            format=audio_format,
        )
    except TypeError:
        response = client.audio.speech.create(
            model=model,
            voice=voice,
            input=rendered_text,
            response_format=audio_format,
        )

    if hasattr(response, "read"):
        return bytes(response.read())
    if hasattr(response, "content"):
        return bytes(response.content)
    return bytes(response)


def _get_whisper_model() -> Any:
    global _whisper_model, _whisper_device
    if _whisper_model is not None:
        return _whisper_model

    try:
        import whisper
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "openai-whisper is not available. Run: pip install openai-whisper"
        ) from exc

    # Prefer CUDA when available for faster transcription.
    try:
        import torch

        _whisper_device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        _whisper_device = "cpu"

    _whisper_model = whisper.load_model(_WHISPER_MODEL_NAME, device=_whisper_device)
    return _whisper_model


def _whisper_language_hint(lang: str) -> str | None:
    whisper_lang_map = {
        "en": "en",
        "hi": "hi",
        "ur": "ur",
        "bn": "bn",
        "te": "te",
        "mr": "mr",
        "ta": "ta",
        "gu": "gu",
        "kn": "kn",
        "ml": "ml",
        "pa": "pa",
        "or": "or",
        "as": "as",
    }
    if os.getenv("WHISPER_AUTO_DETECT", "1") == "1":
        return None
    return whisper_lang_map.get((lang or "").strip().lower())


def _estimate_whisper_confidence(result: dict[str, Any]) -> float:
    segments = result.get("segments")
    if not isinstance(segments, list) or not segments:
        return 0.0

    scores: list[float] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue

        avg_logprob = seg.get("avg_logprob")
        no_speech_prob = seg.get("no_speech_prob")

        if isinstance(avg_logprob, (int, float)):
            clamped = max(-2.0, min(0.0, float(avg_logprob)))
            logprob_score = (clamped + 2.0) / 2.0
        else:
            logprob_score = 0.5

        if isinstance(no_speech_prob, (int, float)):
            nsp = max(0.0, min(1.0, float(no_speech_prob)))
        else:
            nsp = 0.0

        score = max(0.0, min(1.0, 0.75 * logprob_score + 0.25 * (1.0 - nsp)))
        scores.append(score)

    if not scores:
        return 0.0
    return float(sum(scores) / len(scores))


def _paid_whisper_enabled() -> bool:
    return (
        os.getenv("WHISPER_ENABLE_PAID_FALLBACK", "1") == "1"
        and bool(os.getenv("OPENAI_API_KEY", "").strip())
    )


def _transcribe_audio_with_openai(audio_bytes: bytes, lang: str) -> str:
    client = _get_openai_client()
    model = os.getenv("WHISPER_PAID_MODEL", "whisper-1").strip() or "whisper-1"

    file_obj = io.BytesIO(audio_bytes)
    file_obj.name = "audio.wav"

    params: dict[str, Any] = {
        "model": model,
        "file": file_obj,
    }

    if os.getenv("WHISPER_OPENAI_AUTO_DETECT", "1") != "1":
        hinted = _whisper_language_hint(lang)
        if hinted:
            params["language"] = hinted

    response = client.audio.transcriptions.create(**params)
    text = getattr(response, "text", None)
    if text is None and isinstance(response, dict):
        text = response.get("text")
    return str(text or "").strip()


def _transcribe_audio_with_whisper(audio_bytes: bytes, lang: str) -> str:
    model = _get_whisper_model()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        def _run_local_transcription(hint: str | None) -> tuple[str, float, dict[str, Any]]:
            result_local = model.transcribe(
                tmp_path,
                language=hint,
                task="transcribe",
                fp16=(_whisper_device == "cuda"),
                without_timestamps=False,
            )
            text_local = str(result_local.get("text", "")).strip()
            confidence_local = _estimate_whisper_confidence(result_local)
            return text_local, confidence_local, result_local

        hinted_language = _whisper_language_hint(lang)
        local_text, confidence, _local_result = _run_local_transcription(hinted_language)

        min_chars = max(1, int(os.getenv("WHISPER_MIN_LOCAL_TEXT_CHARS", "4")))
        threshold = float(os.getenv("WHISPER_LOCAL_CONFIDENCE_THRESHOLD", "0.45"))

        if os.getenv("WHISPER_SECOND_PASS_RETRY", "1") == "1":
            low_quality = (not local_text) or (len(local_text) < min_chars) or (confidence < threshold)
            if low_quality and hinted_language is not None:
                retry_text, retry_confidence, _retry_result = _run_local_transcription(None)
                if retry_text and (
                    len(retry_text) >= len(local_text)
                    or retry_confidence >= confidence
                ):
                    local_text = retry_text
                    confidence = retry_confidence

        should_fallback = (
            _paid_whisper_enabled()
            and (
                not local_text
                or len(local_text) < min_chars
                or confidence < threshold
            )
        )

        if should_fallback:
            paid_text = _transcribe_audio_with_openai(audio_bytes, lang=lang)
            if paid_text:
                return paid_text

        return local_text
    except Exception:
        if _paid_whisper_enabled():
            paid_text = _transcribe_audio_with_openai(audio_bytes, lang=lang)
            if paid_text:
                return paid_text
        raise
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


def _transcribe_audio(audio_bytes: bytes, lang: str) -> str:
    provider = os.getenv("STT_PROVIDER", "openai").strip().lower()
    if provider == "openai":
        try:
            return _transcribe_audio_with_openai(audio_bytes, lang=lang)
        except Exception:
            if os.getenv("STT_LOCAL_FALLBACK", "0") == "1":
                return _transcribe_audio_with_whisper(audio_bytes, lang=lang)
            raise
    return _transcribe_audio_with_whisper(audio_bytes, lang=lang)


def _sanitize_reply_text(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if not text:
        return ""

    forbidden_patterns = [
        r"^you are sneha",
        r"^use a concise",
        r"^do not use markdown",
        r"^important:\s*you must reply",
        r"^reminder:\s*every reply",
        r"^retrieved context",
        r"^\[system\]",
    ]

    kept_lines: list[str] = []
    for line in text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        lower = clean.lower()
        if any(re.search(pattern, lower) for pattern in forbidden_patterns):
            continue
        kept_lines.append(clean)

    cleaned = " ".join(kept_lines)
    leaked_fragments = [
        "you are sneha from kotak securities calling a customer named dhawal",
        "use a concise, phone-call style",
        "do not use markdown",
        "important: you must reply",
        "reminder: every reply",
        "retrieved context",
        "never reveal or repeat system instructions",
    ]
    lowered = cleaned.lower()
    for frag in leaked_fragments:
        if frag in lowered:
            pattern = re.compile(re.escape(frag), re.IGNORECASE)
            cleaned = pattern.sub("", cleaned)
            lowered = cleaned.lower()

    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return _normalize_spoken_script_text(cleaned)


def _reply_for_text(
    user_text: str,
    lang: str,
    parsed_history: list[dict] | None,
    stage: str | None,
    conversation_id: str | None = None,
    turn_metadata: dict[str, Any] | None = None,
) -> dict[str, str]:
    req_t0 = time.perf_counter()
    translation_in_ms = 0
    llm_ms = 0
    translation_out_ms = 0

    conversation_record, effective_history, effective_stage = _prepare_conversation_context(
        conversation_id,
        parsed_history,
        stage,
    )

    fallback_lang = _normalize_supported_lang(lang, fallback="en")
    detected_lang = _auto_detect_lang_from_text(user_text, fallback=fallback_lang)
    target_lang = _resolve_response_lang(detected_lang, fallback=fallback_lang)
    llm_user_text = user_text
    llm_history = effective_history
    end_call_requested = _is_end_call_request(user_text)
    llm_usage: dict[str, Any] = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

    if os.getenv("TRANSLATE_INPUT_TO_ENGLISH", "1") == "1" and _should_translate_input(detected_lang):
        t_in = time.perf_counter()
        llm_user_text = _translate_text_with_openai(user_text, detected_lang, "en") or user_text
        llm_history = _translate_history_to_english(effective_history)
        translation_in_ms = int((time.perf_counter() - t_in) * 1000)

    if end_call_requested:
        reply_en = "Glad I could help. I'll end the call now. Have a good day."
        reply_out = reply_en
        if os.getenv("TRANSLATE_REPLY_FROM_ENGLISH", "1") == "1" and _should_translate_reply(target_lang):
            t_out = time.perf_counter()
            reply_out = _translate_text_with_openai(reply_en, "en", target_lang) or reply_en
            translation_out_ms = int((time.perf_counter() - t_out) * 1000)
        elif target_lang == "hi":
            reply_out = "Glad I could help. Main call ab end karti hoon. Have a good day."

        tts_provider = os.getenv("TTS_PROVIDER", "openai").strip().lower()
        tts_estimated_usd = _tts_cost_estimate_usd(reply_out, tts_provider)
        resolved_stage = effective_stage or "greeting"
        payload: dict[str, Any] = {
            "transcript": user_text,
            "transcript_en": llm_user_text,
            "reply": reply_out,
            "reply_en": reply_en,
            "response_lang": target_lang,
            "stage": resolved_stage,
            "conversation_id": str(conversation_id or ""),
            "end_call": True,
            "end_reason": "customer_requested_end",
            "rag_used": False,
            "context": {
                "input_stage": resolved_stage,
                "persisted_stage": _conversation_last_stage(conversation_record),
                "history_turns_used": len(llm_history or []),
            },
            "usage": {
                "llm": llm_usage,
            },
            "cost_usd": {
                "llm": 0.0,
                "tts_estimated": round(tts_estimated_usd, 6),
                "turn_estimated_total": round(tts_estimated_usd, 6),
            },
        }
        if os.getenv("RESPONSE_TIMINGS", "1") == "1":
            payload["timings_ms"] = {
                "translation_in": translation_in_ms,
                "llm": 0,
                "translation_out": translation_out_ms,
                "total": int((time.perf_counter() - req_t0) * 1000),
            }

        resolved_conversation_id = _append_conversation_turn(
            conversation_id,
            target_lang,
            "user",
            user_text,
            stage=resolved_stage,
            content_en=llm_user_text,
            metadata={**(turn_metadata or {}), "end_call_requested": True},
        )
        payload["conversation_id"] = resolved_conversation_id
        _append_conversation_turn(
            resolved_conversation_id,
            target_lang,
            "assistant",
            reply_out,
            stage=resolved_stage,
            content_en=reply_en,
            metadata={"type": "closing", "end_call": True},
        )
        _append_cost_log(
            {
                "ts": int(time.time()),
                "type": "text_turn_end_call",
                "provider": {
                    "llm": "none",
                    "tts": tts_provider,
                },
                "usage": payload.get("usage", {}),
                "cost_usd": payload.get("cost_usd", {}),
            }
        )
        return payload

    try:
        t_llm = time.perf_counter()
        reply, retrieved, next_stage, llm_usage = _generate_openai_reply(
            user_text=llm_user_text,
            lang=target_lang,
            history=llm_history,
            stage=effective_stage,
        )
        llm_ms = int((time.perf_counter() - t_llm) * 1000)
        reply_en = _sanitize_reply_text(reply)
        if not reply_en:
            t_llm_retry = time.perf_counter()
            reply, retrieved, next_stage, llm_usage = _generate_openai_reply(
                user_text=llm_user_text,
                lang=target_lang,
                history=None,
                stage=effective_stage,
                minimal=True,
            )
            llm_ms += int((time.perf_counter() - t_llm_retry) * 1000)
            reply_en = _sanitize_reply_text(reply)
        if not reply_en:
            reply_en = (
                "Sure, could you please repeat that once more?"
                if target_lang == "en"
                else "Sure, ek baar phir se bol dijiye."
            )

        reply_out = reply_en
        if os.getenv("TRANSLATE_REPLY_FROM_ENGLISH", "1") == "1" and _should_translate_reply(target_lang):
            t_out = time.perf_counter()
            reply_out = _translate_text_with_openai(reply_en, "en", target_lang) or reply_en
            translation_out_ms = int((time.perf_counter() - t_out) * 1000)

        llm_cost_usd = _llm_cost_estimate_usd(
            prompt_tokens=_safe_int(llm_usage.get("prompt_tokens", 0)),
            completion_tokens=_safe_int(llm_usage.get("completion_tokens", 0)),
            model=str(llm_usage.get("model", "")),
        )
        tts_provider = os.getenv("TTS_PROVIDER", "openai").strip().lower()
        tts_estimated_usd = _tts_cost_estimate_usd(reply_out, tts_provider)

        payload: dict[str, Any] = {
            "transcript": user_text,
            "transcript_en": llm_user_text,
            "reply": reply_out,
            "reply_en": reply_en,
            "response_lang": target_lang,
            "stage": next_stage,
            "conversation_id": str(conversation_id or ""),
            "rag_used": bool(retrieved),
            "context": {
                "input_stage": effective_stage,
                "persisted_stage": _conversation_last_stage(conversation_record),
                "history_turns_used": len(llm_history or []),
            },
            "usage": {
                "llm": llm_usage,
            },
            "cost_usd": {
                "llm": round(llm_cost_usd, 6),
                "tts_estimated": round(tts_estimated_usd, 6),
                "turn_estimated_total": round(llm_cost_usd + tts_estimated_usd, 6),
            },
        }
        if os.getenv("RESPONSE_TIMINGS", "1") == "1":
            payload["timings_ms"] = {
                "translation_in": translation_in_ms,
                "llm": llm_ms,
                "translation_out": translation_out_ms,
                "total": int((time.perf_counter() - req_t0) * 1000),
            }
        if os.getenv("RAG_DEBUG", "0") == "1":
            payload["rag_chunks"] = retrieved[:2]

        resolved_conversation_id = _append_conversation_turn(
            conversation_id,
            target_lang,
            "user",
            user_text,
            stage=str(effective_stage or ""),
            content_en=llm_user_text,
            metadata=turn_metadata or {},
        )
        payload["conversation_id"] = resolved_conversation_id
        _append_conversation_turn(
            resolved_conversation_id,
            target_lang,
            "assistant",
            reply_out,
            stage=next_stage,
            content_en=reply_en,
            metadata={
                "usage": payload.get("usage", {}),
                "cost_usd": payload.get("cost_usd", {}),
                "rag_used": payload.get("rag_used", False),
            },
        )

        _append_cost_log(
            {
                "ts": int(time.time()),
                "type": "text_turn",
                "provider": {
                    "llm": str(llm_usage.get("model", "")),
                    "tts": tts_provider,
                },
                "usage": payload.get("usage", {}),
                "cost_usd": payload.get("cost_usd", {}),
            }
        )
        return payload
    except Exception as first_exc:  # noqa: BLE001
        try:
            retry_reply, retry_retrieved, retry_stage, retry_usage = _generate_openai_reply(
                user_text=llm_user_text,
                lang=target_lang,
                history=None,
                stage=effective_stage,
                minimal=True,
            )
            retry_reply_en = _sanitize_reply_text(retry_reply)
            if retry_reply_en:
                retry_reply_out = retry_reply_en
                if os.getenv("TRANSLATE_REPLY_FROM_ENGLISH", "1") == "1" and _should_translate_reply(target_lang):
                    retry_reply_out = (
                        _translate_text_with_openai(retry_reply_en, "en", target_lang)
                        or retry_reply_en
                    )
                retry_llm_cost = _llm_cost_estimate_usd(
                    prompt_tokens=_safe_int(retry_usage.get("prompt_tokens", 0)),
                    completion_tokens=_safe_int(retry_usage.get("completion_tokens", 0)),
                    model=str(retry_usage.get("model", "")),
                )
                retry_tts_provider = os.getenv("TTS_PROVIDER", "openai").strip().lower()
                retry_tts_cost = _tts_cost_estimate_usd(retry_reply_out, retry_tts_provider)
                payload: dict[str, Any] = {
                    "transcript": user_text,
                    "transcript_en": llm_user_text,
                    "reply": retry_reply_out,
                    "reply_en": retry_reply_en,
                    "response_lang": target_lang,
                    "stage": retry_stage,
                    "conversation_id": str(conversation_id or ""),
                    "rag_used": bool(retry_retrieved),
                    "context": {
                        "input_stage": effective_stage,
                        "persisted_stage": _conversation_last_stage(conversation_record),
                        "history_turns_used": len(llm_history or []),
                    },
                    "usage": {"llm": retry_usage},
                    "cost_usd": {
                        "llm": round(retry_llm_cost, 6),
                        "tts_estimated": round(retry_tts_cost, 6),
                        "turn_estimated_total": round(retry_llm_cost + retry_tts_cost, 6),
                    },
                    "warning": f"Primary path failed and fallback was used: {first_exc}",
                }
                if os.getenv("RESPONSE_TIMINGS", "1") == "1":
                    payload["timings_ms"] = {
                        "translation_in": translation_in_ms,
                        "llm": llm_ms,
                        "translation_out": translation_out_ms,
                        "total": int((time.perf_counter() - req_t0) * 1000),
                    }
                if os.getenv("RAG_DEBUG", "0") == "1":
                    payload["rag_chunks"] = retry_retrieved[:2]

                resolved_conversation_id = _append_conversation_turn(
                    conversation_id,
                    target_lang,
                    "user",
                    user_text,
                    stage=str(effective_stage or ""),
                    content_en=llm_user_text,
                    metadata=turn_metadata or {},
                )
                payload["conversation_id"] = resolved_conversation_id
                _append_conversation_turn(
                    resolved_conversation_id,
                    target_lang,
                    "assistant",
                    retry_reply_out,
                    stage=retry_stage,
                    content_en=retry_reply_en,
                    metadata={
                        "usage": payload.get("usage", {}),
                        "cost_usd": payload.get("cost_usd", {}),
                        "warning": payload.get("warning", ""),
                    },
                )

                _append_cost_log(
                    {
                        "ts": int(time.time()),
                        "type": "text_turn_retry",
                        "provider": {
                            "llm": str(retry_usage.get("model", "")),
                            "tts": retry_tts_provider,
                        },
                        "usage": payload.get("usage", {}),
                        "cost_usd": payload.get("cost_usd", {}),
                        "warning": payload.get("warning", ""),
                    }
                )
                return payload
        except Exception as second_exc:  # noqa: BLE001
            return {
                "transcript": user_text,
                "reply": "Sorry, I had a brief issue processing that. Could you repeat in one short sentence?",
                "error": f"Local model error: {first_exc}; fallback failed: {second_exc}",
            }

        return {
            "transcript": user_text,
            "reply": "Sorry, I had a brief issue processing that. Could you repeat in one short sentence?",
            "error": f"Local model error: {first_exc}",
        }


@app.on_event("startup")
def startup_warmup() -> None:
    if os.getenv("OPENAI_WARMUP", "0") == "1":
        try:
            _get_openai_client()
        except Exception:
            pass

    # Optional local Whisper warm-up if local STT fallback is enabled.
    if os.getenv("LOCAL_WARMUP_WHISPER", "0") == "1":
        try:
            _get_whisper_model()
        except Exception:
            pass

    # Optional local Piper warm-up if local TTS fallback/provider is enabled.
    if os.getenv("LOCAL_WARMUP_PIPER", "0") == "1":
        try:
            _get_piper_voice()
        except Exception:
            pass


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/local/tts")
def local_tts(text: str = Form(...), lang: str = Form(default="en")) -> Response:
    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    try:
        wav_bytes = _synthesize_tts(text, lang=lang)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"TTS error: {exc}") from exc

    tts_format = os.getenv("OPENAI_TTS_FORMAT", "wav").strip().lower() or "wav"
    mime_map = {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "opus": "audio/ogg",
        "aac": "audio/aac",
        "flac": "audio/flac",
        "pcm": "audio/L16",
    }
    media_type = mime_map.get(tts_format, "application/octet-stream")
    tts_provider = os.getenv("TTS_PROVIDER", "openai").strip().lower()
    estimated_cost = _tts_cost_estimate_usd(text, tts_provider)
    response = Response(content=wav_bytes, media_type=media_type)
    response.headers["X-TTS-Provider"] = tts_provider
    response.headers["X-TTS-Cost-USD"] = f"{estimated_cost:.6f}"

    _append_cost_log(
        {
            "ts": int(time.time()),
            "type": "tts",
            "provider": tts_provider,
            "text_chars": len(text),
            "cost_usd": {
                "tts": round(estimated_cost, 6),
            },
        }
    )
    return response


@app.get("/")
def root() -> FileResponse:
    if not LOCAL_UI_PATH.exists():
        raise HTTPException(status_code=404, detail="realtime.html not found")
    return FileResponse(LOCAL_UI_PATH)


@app.get("/local")
def local_ui() -> FileResponse:
    if not LOCAL_UI_PATH.exists():
        raise HTTPException(status_code=404, detail="realtime.html not found")
    return FileResponse(LOCAL_UI_PATH)


@app.get("/languages")
def languages() -> dict:
    return {"supported_languages": SUPPORTED_LANGUAGES}


@app.get("/transcript")
def get_transcript() -> dict:
    return {"content": _read_transcript()}


@app.post("/transcript/reload")
def reload_transcript_endpoint() -> dict:
    return {"content": _read_transcript()}


@app.put("/transcript")
def update_transcript_endpoint(payload: TranscriptUpdateRequest) -> dict:
    TRANSCRIPT_PATH.write_text(payload.content, encoding="utf-8")
    # Force index rebuild on next retrieval when transcript changes.
    global _rag_signature
    _rag_signature = ""
    return {"content": payload.content}


@app.post("/text-query")
async def text_query(request: Request) -> dict:
    content_type = request.headers.get("content-type", "").lower()

    user_text = ""
    lang = "en"
    stage = ""
    conversation_id = ""
    parsed_history: list[dict] | None = None

    if "application/json" in content_type:
        payload = await request.json()
        if isinstance(payload, dict):
            user_text = str(payload.get("text", "")).strip()
            lang = str(payload.get("lang", "en")).strip() or "en"
            stage = str(payload.get("stage", "")).strip()
            conversation_id = str(payload.get("conversation_id", "")).strip()
            parsed_history = _parse_history_payload(payload.get("history"))
    else:
        form = await request.form()
        user_text = str(form.get("text", "")).strip()
        lang = str(form.get("lang", "en")).strip() or "en"
        stage = str(form.get("stage", "")).strip()
        conversation_id = str(form.get("conversation_id", "")).strip()
        parsed_history = _parse_history_payload(form.get("history", "[]"))

    if not user_text:
        raise HTTPException(status_code=400, detail="text is required")

    return _reply_for_text(
        user_text=user_text,
        lang=lang,
        parsed_history=parsed_history,
        stage=stage,
        conversation_id=conversation_id or None,
    )


@app.post("/conversation/start")
async def conversation_start(request: Request) -> dict:
    lang = "en"
    conversation_id = ""
    content_type = request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        payload = await request.json()
        if isinstance(payload, dict):
            lang = str(payload.get("lang", "en")).strip() or "en"
            conversation_id = str(payload.get("conversation_id", "")).strip()
    else:
        form = await request.form()
        lang = str(form.get("lang", "en")).strip() or "en"
        conversation_id = str(form.get("conversation_id", "")).strip()

    # Always begin with the exact approved English script opening so the
    # conversation starts consistently before language adaptation happens.
    lang = "en"
    try:
        _get_openai_client()
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    opening_line = _script_opening_line()
    reply_out = opening_line
    conversation_id = _append_conversation_turn(
        conversation_id or None,
        lang,
        "assistant",
        reply_out,
        stage="greeting",
        content_en=opening_line,
        metadata={"type": "opening"},
    )
    return {
        "reply": reply_out,
        "reply_en": opening_line,
        "response_lang": lang,
        "stage": "greeting",
        "conversation_id": conversation_id,
    }


@app.post("/voice-query")
async def voice_query(
    audio: UploadFile = File(...),
    lang: str = Form(default="en"),
    history: str = Form(default="[]"),
    stage: str = Form(default=""),
    conversation_id: str = Form(default=""),
) -> dict:
    stt_provider = os.getenv("STT_PROVIDER", "openai").strip().lower()
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="audio is required")
    audio_seconds = _wav_duration_seconds(audio_bytes)

    parsed_history = _parse_history_payload(history)

    try:
        transcript = _transcribe_audio(audio_bytes, lang=lang)
    except Exception as exc:  # noqa: BLE001
        return {
            "reply": "",
            "error": f"Transcription error: {exc}",
        }

    if not transcript:
        return {
            "reply": "",
            "error": "No speech detected. Please speak again.",
        }

    payload = _reply_for_text(
        user_text=transcript,
        lang=lang,
        parsed_history=parsed_history,
        stage=stage,
        conversation_id=conversation_id or None,
        turn_metadata={
            "source": "voice_query",
            "audio_seconds": round(audio_seconds, 3),
            "stt_provider": stt_provider,
        },
    )
    stt_cost_usd = _stt_cost_estimate_usd(audio_seconds, stt_provider)
    payload_cost = payload.get("cost_usd") if isinstance(payload.get("cost_usd"), dict) else {}
    llm_cost = float(payload_cost.get("llm", 0.0) or 0.0)
    tts_cost = float(payload_cost.get("tts_estimated", 0.0) or 0.0)
    payload["usage"] = {
        **(payload.get("usage") if isinstance(payload.get("usage"), dict) else {}),
        "audio": {
            "seconds": round(audio_seconds, 3),
            "stt_provider": stt_provider,
        },
    }
    payload["cost_usd"] = {
        **payload_cost,
        "stt": round(stt_cost_usd, 6),
        "turn_estimated_total": round(stt_cost_usd + llm_cost + tts_cost, 6),
    }

    _append_cost_log(
        {
            "ts": int(time.time()),
            "type": "voice_query",
            "usage": payload.get("usage", {}),
            "cost_usd": payload.get("cost_usd", {}),
        }
    )
    return payload


@app.post("/local/start")
def local_start(
    lang: str = Form(default="en"),
    conversation_id: str = Form(default=""),
) -> dict:
    # Always begin with the exact approved English script opening so the
    # frontend uses backend TTS for the first turn and then hands over to the user.
    lang = "en"
    try:
        _get_openai_client()
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    opening_line = _script_opening_line()
    reply_out = opening_line
    conversation_id = _append_conversation_turn(
        conversation_id or None,
        lang,
        "assistant",
        reply_out,
        stage="greeting",
        content_en=opening_line,
        metadata={"type": "opening"},
    )
    return {
        "reply": reply_out,
        "reply_en": opening_line,
        "response_lang": lang,
        "stage": "greeting",
        "conversation_id": conversation_id,
    }


@app.post("/local/text-turn")
def local_text_turn(
    text: str = Form(...),
    lang: str = Form(default="en"),
    history: str = Form(default="[]"),
    stage: str = Form(default=""),
    conversation_id: str = Form(default=""),
) -> dict:
    user_text = text.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="text is required")

    parsed_history: list[dict] | None = None
    try:
        parsed = json.loads(history)
        if isinstance(parsed, list):
            parsed_history = parsed
    except json.JSONDecodeError:
        parsed_history = None

    return _reply_for_text(
        user_text=user_text,
        lang=lang,
        parsed_history=parsed_history,
        stage=stage,
        conversation_id=conversation_id or None,
        turn_metadata={"source": "local_text_turn"},
    )


@app.post("/local/audio-turn")
async def local_audio_turn(
    audio: UploadFile = File(...),
    lang: str = Form(default="en"),
    history: str = Form(default="[]"),
    stage: str = Form(default=""),
    conversation_id: str = Form(default=""),
) -> dict:
    stt_t0 = time.perf_counter()
    stt_provider = os.getenv("STT_PROVIDER", "openai").strip().lower()
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="audio is required")
    audio_seconds = _wav_duration_seconds(audio_bytes)

    parsed_history: list[dict] | None = None
    try:
        parsed = json.loads(history)
        if isinstance(parsed, list):
            parsed_history = parsed
    except json.JSONDecodeError:
        parsed_history = None

    try:
        transcript = _transcribe_audio(audio_bytes, lang=lang)
    except Exception as exc:  # noqa: BLE001
        return {
            "reply": "",
            "error": f"Transcription error: {exc}",
        }

    if not transcript:
        return {
            "reply": "",
            "error": "No speech detected. Please speak again.",
        }

    payload = _reply_for_text(
        user_text=transcript,
        lang=lang,
        parsed_history=parsed_history,
        stage=stage,
        conversation_id=conversation_id or None,
        turn_metadata={
            "source": "local_audio_turn",
            "audio_seconds": round(audio_seconds, 3),
            "stt_provider": stt_provider,
        },
    )
    stt_cost_usd = _stt_cost_estimate_usd(audio_seconds, stt_provider)
    payload_cost = payload.get("cost_usd") if isinstance(payload.get("cost_usd"), dict) else {}
    llm_cost = float(payload_cost.get("llm", 0.0) or 0.0)
    tts_cost = float(payload_cost.get("tts_estimated", 0.0) or 0.0)
    payload["usage"] = {
        **(payload.get("usage") if isinstance(payload.get("usage"), dict) else {}),
        "audio": {
            "seconds": round(audio_seconds, 3),
            "stt_provider": stt_provider,
        },
    }
    payload["cost_usd"] = {
        **payload_cost,
        "stt": round(stt_cost_usd, 6),
        "turn_estimated_total": round(stt_cost_usd + llm_cost + tts_cost, 6),
    }

    if os.getenv("RESPONSE_TIMINGS", "1") == "1":
        timings = payload.get("timings_ms") if isinstance(payload.get("timings_ms"), dict) else {}
        timings["stt"] = int((time.perf_counter() - stt_t0) * 1000)
        payload["timings_ms"] = timings
    _append_cost_log(
        {
            "ts": int(time.time()),
            "type": "local_audio_turn",
            "usage": payload.get("usage", {}),
            "cost_usd": payload.get("cost_usd", {}),
        }
    )
    return payload


@app.get("/costs/summary")
def costs_summary(limit: int = 200) -> dict:
    if not _COST_LOG_PATH.exists():
        return {"entries": 0, "totals_usd": {"stt": 0.0, "llm": 0.0, "tts": 0.0, "overall": 0.0}, "recent": []}

    rows: list[dict[str, Any]] = []
    try:
        for line in _COST_LOG_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    except Exception:
        return {"entries": 0, "totals_usd": {"stt": 0.0, "llm": 0.0, "tts": 0.0, "overall": 0.0}, "recent": []}

    totals = {"stt": 0.0, "llm": 0.0, "tts": 0.0, "overall": 0.0}
    for row in rows:
        costs = row.get("cost_usd") if isinstance(row.get("cost_usd"), dict) else {}
        stt_val = float(costs.get("stt", 0.0) or 0.0)
        llm_val = float(costs.get("llm", 0.0) or 0.0)
        tts_val = float(costs.get("tts", costs.get("tts_estimated", 0.0)) or 0.0)
        totals["stt"] += stt_val
        totals["llm"] += llm_val
        totals["tts"] += tts_val
    totals["overall"] = totals["stt"] + totals["llm"] + totals["tts"]

    keep = max(1, min(limit, 1000))
    recent = rows[-keep:]
    return {
        "entries": len(rows),
        "totals_usd": {k: round(v, 6) for k, v in totals.items()},
        "recent": recent,
    }


@app.get("/conversations/{conversation_id}")
def conversation_detail(conversation_id: str) -> dict:
    record = _load_conversation(conversation_id)
    if not record:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return record

