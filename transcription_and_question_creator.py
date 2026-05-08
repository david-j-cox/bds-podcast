#!/usr/bin/env python3
"""
batch_transcribe_and_generate_ceu.py

Drop this file into the ROOT of your synced Google Drive folder and run it.

What it does:
1. Recursively finds .wav files
2. Transcribes each one locally with faster-whisper
3. Saves transcript beside the .wav file
4. Uses OpenAI to generate 3 BACB-style CEU multiple choice questions
5. Saves questions beside the .wav file as JSON and Markdown

Install:
    pip install faster-whisper openai python-dotenv

Environment:
    OPENAI_API_KEY=your_api_key

Run:
    python batch_transcribe_and_generate_ceu.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

try:
    from faster_whisper import WhisperModel
except ImportError:
    print("Missing dependency: faster-whisper")
    print("Install with: pip install faster-whisper")
    sys.exit(1)

try:
    from openai import OpenAI
except ImportError:
    print("Missing dependency: openai")
    print("Install with: pip install openai")
    sys.exit(1)


# ============================================================
# CONFIG
# ============================================================

ROOT_DIR = Path.home() / "Library/CloudStorage/GoogleDrive-cox.david.j@gmail.com/My Drive/Podcast"

# Local transcription settings
WHISPER_MODEL_SIZE = "small"   # tiny, base, small, medium, large-v3, etc.
WHISPER_DEVICE = "cpu"         # "cpu" or "cuda"
WHISPER_COMPUTE_TYPE = "int8"  # CPU-friendly default
WHISPER_LANGUAGE = "en"        # set None for auto-detect if preferred

# OpenAI question-generation settings
OPENAI_MODEL = "gpt-4o-mini"

# Processing behavior
SKIP_EXISTING_TRANSCRIPTS = True
SKIP_EXISTING_QUESTIONS = True
OVERWRITE_EMPTY_OUTPUTS = True

# File naming
TRANSCRIPT_SUFFIX = ".transcript.txt"
SEGMENTS_SUFFIX = ".segments.json"
QUESTIONS_JSON_SUFFIX = ".ceu_questions.json"
QUESTIONS_MD_SUFFIX = ".ceu_questions.md"

# Chunking / API safeguards
MAX_CHARS_PER_CHUNK = 12000
SUMMARY_MODEL_MAX_CHUNKS = 24
API_RETRIES = 3
API_RETRY_SLEEP_SECONDS = 5

# If True, only process .wav files that do NOT already have question files.
ONLY_FILES_NEEDING_WORK = True

# Optional: ignore hidden/system folders
IGNORED_DIR_NAMES = {
    ".git",
    ".DS_Store",
    "__pycache__",
}

# ============================================================
# DATA MODELS
# ============================================================

@dataclass
class SegmentRecord:
    start: float
    end: float
    text: str

@dataclass
class QuestionRecord:
    question_number: int
    question_stem: str
    options: Dict[str, str]
    correct_answer: str
    rationale: str
    source_basis: str


# ============================================================
# UTILS
# ============================================================

def log(msg: str) -> None:
    print(msg, flush=True)


def safe_read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def safe_write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def is_effectively_empty(path: Path) -> bool:
    if not path.exists():
        return True
    try:
        return len(path.read_text(encoding="utf-8").strip()) == 0
    except Exception:
        return path.stat().st_size == 0


def sanitize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> List[str]:
    """
    Chunk by paragraphs first, then by sentence-ish boundaries if needed.
    """
    text = sanitize_text(text)
    if len(text) <= max_chars:
        return [text]

    paragraphs = text.split("\n\n")
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(para) > max_chars:
            sentence_parts = re.split(r"(?<=[.!?])\s+", para)
            for part in sentence_parts:
                if not part.strip():
                    continue
                if len(current) + len(part) + 1 <= max_chars:
                    current = f"{current} {part}".strip()
                else:
                    if current:
                        chunks.append(current.strip())
                    current = part.strip()
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            current = para

    if current:
        chunks.append(current.strip())

    return chunks[:SUMMARY_MODEL_MAX_CHUNKS]


def strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def find_wav_files(root_dir: Path) -> List[Path]:
    wavs: List[Path] = []
    for path in root_dir.rglob("*.wav"):
        if any(part in IGNORED_DIR_NAMES for part in path.parts):
            continue
        wavs.append(path)
    return sorted(wavs)


def transcript_path_for(audio_path: Path) -> Path:
    return audio_path.with_name(audio_path.stem + TRANSCRIPT_SUFFIX)


def segments_path_for(audio_path: Path) -> Path:
    return audio_path.with_name(audio_path.stem + SEGMENTS_SUFFIX)


def questions_json_path_for(audio_path: Path) -> Path:
    return audio_path.with_name(audio_path.stem + QUESTIONS_JSON_SUFFIX)


def questions_md_path_for(audio_path: Path) -> Path:
    return audio_path.with_name(audio_path.stem + QUESTIONS_MD_SUFFIX)


def should_process_file(audio_path: Path) -> bool:
    transcript_path = transcript_path_for(audio_path)
    questions_json_path = questions_json_path_for(audio_path)

    transcript_missing = (
        not transcript_path.exists()
        or (OVERWRITE_EMPTY_OUTPUTS and is_effectively_empty(transcript_path))
    )
    questions_missing = (
        not questions_json_path.exists()
        or (OVERWRITE_EMPTY_OUTPUTS and is_effectively_empty(questions_json_path))
    )

    if ONLY_FILES_NEEDING_WORK:
        return transcript_missing or questions_missing
    return True


# ============================================================
# TRANSCRIPTION
# ============================================================

def load_whisper_model() -> WhisperModel:
    log(f"Loading faster-whisper model: {WHISPER_MODEL_SIZE}")
    return WhisperModel(
        WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
        cpu_threads=4,
    )


def transcribe_audio(model: WhisperModel, audio_path: Path) -> Tuple[str, List[SegmentRecord]]:
    """
    Returns:
        transcript_text, segments
    """
    segments_generator, info = model.transcribe(
        str(audio_path),
        language=WHISPER_LANGUAGE,
        vad_filter=True,
        beam_size=5,
    )

    segments: List[SegmentRecord] = []
    text_parts: List[str] = []

    for seg in segments_generator:
        seg_text = sanitize_text(seg.text)
        if not seg_text:
            continue
        segments.append(
            SegmentRecord(
                start=float(seg.start),
                end=float(seg.end),
                text=seg_text,
            )
        )
        text_parts.append(seg_text)

    transcript = "\n\n".join(text_parts).strip()
    return transcript, segments


def save_transcript_outputs(audio_path: Path, transcript: str, segments: List[SegmentRecord]) -> None:
    transcript_path = transcript_path_for(audio_path)
    segments_path = segments_path_for(audio_path)

    safe_write_text(transcript_path, transcript)

    segments_payload = [
        {"start": s.start, "end": s.end, "text": s.text}
        for s in segments
    ]
    safe_write_text(segments_path, json.dumps(segments_payload, indent=2, ensure_ascii=False))


# ============================================================
# OPENAI QUESTION GENERATION
# ============================================================

def get_openai_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY not found. Set it in your shell or in a .env file."
        )
    return OpenAI(api_key=api_key)


def call_openai_with_retries(client: OpenAI, prompt: str) -> str:
    last_err: Optional[Exception] = None

    for attempt in range(1, API_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.choices[0].message.content
            if text and text.strip():
                return text.strip()

            raise RuntimeError("OpenAI response returned no text.")
        except Exception as exc:
            last_err = exc
            log(f"OpenAI call failed (attempt {attempt}/{API_RETRIES}): {exc}")
            if attempt < API_RETRIES:
                time.sleep(API_RETRY_SLEEP_SECONDS)

    raise RuntimeError(f"OpenAI call failed after {API_RETRIES} attempts: {last_err}")


def summarize_chunk(client: OpenAI, chunk: str, chunk_index: int, total_chunks: int) -> str:
    prompt = f"""
You are helping create BACB continuing education materials from a podcast transcript.

Below is transcript chunk {chunk_index} of {total_chunks}.

Your task:
1. Extract the most important behavior-analytic concepts, definitions, distinctions, claims, procedural details, and applied implications.
2. Preserve nuance.
3. Ignore filler, jokes, greetings, sponsor reads, and repeated banter.
4. Output a concise but information-dense summary in bullet-like prose without markdown bullets.
5. Focus on content that could support high-quality CEU multiple choice questions.

Transcript chunk:
\"\"\"
{chunk}
\"\"\"
""".strip()

    return call_openai_with_retries(client, prompt)


def build_question_prompt(source_name: str, distilled_content: str) -> str:
    return f"""
You are generating BACB continuing education unit multiple choice questions from a podcast transcript.

SOURCE TITLE:
{source_name}

CONTENT BASIS:
\"\"\"
{distilled_content}
\"\"\"

Generate EXACTLY 3 multiple choice questions for behavior analysts.

Requirements:
- Questions must be grounded in the supplied content only.
- Questions should test meaningful conceptual understanding, not trivia.
- Questions should be suitable for professionals in behavior analysis.
- Use 4 answer options per question: A, B, C, D.
- Exactly one option must be correct.
- Include a brief rationale explaining why the answer is correct.
- Include a short "source_basis" field quoting or paraphrasing the key idea from the content basis that supports the item.
- Avoid invented facts.
- Avoid asking about names or casual remarks unless they are conceptually important.
- Prefer concepts, distinctions, methodology, interpretation, ethics, measurement, design, implementation, or implications.
- Make the distractors plausible.
- Do not mention BACB policy claims unless they are clearly in the source.
- Return valid JSON only.
- Do not wrap the JSON in markdown fences.

Use this exact JSON schema:
{{
  "questions": [
    {{
      "question_number": 1,
      "question_stem": "string",
      "options": {{
        "A": "string",
        "B": "string",
        "C": "string",
        "D": "string"
      }},
      "correct_answer": "A",
      "rationale": "string",
      "source_basis": "string"
    }},
    {{
      "question_number": 2,
      "question_stem": "string",
      "options": {{
        "A": "string",
        "B": "string",
        "C": "string",
        "D": "string"
      }},
      "correct_answer": "A",
      "rationale": "string",
      "source_basis": "string"
    }},
    {{
      "question_number": 3,
      "question_stem": "string",
      "options": {{
        "A": "string",
        "B": "string",
        "C": "string",
        "D": "string"
      }},
      "correct_answer": "A",
      "rationale": "string",
      "source_basis": "string"
    }}
  ]
}}
""".strip()


def parse_questions_json(raw_text: str) -> Dict[str, Any]:
    cleaned = strip_code_fences(raw_text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        # Attempt to extract outermost JSON object if model added extra text
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise
        payload = json.loads(match.group(0))

    if "questions" not in payload or not isinstance(payload["questions"], list):
        raise ValueError("JSON output missing 'questions' list.")

    if len(payload["questions"]) != 3:
        raise ValueError("Expected exactly 3 questions.")

    for i, q in enumerate(payload["questions"], start=1):
        required = ["question_number", "question_stem", "options", "correct_answer", "rationale", "source_basis"]
        for key in required:
            if key not in q:
                raise ValueError(f"Question {i} missing required key: {key}")
        if q["correct_answer"] not in {"A", "B", "C", "D"}:
            raise ValueError(f"Question {i} has invalid correct_answer.")
        if not isinstance(q["options"], dict):
            raise ValueError(f"Question {i} options must be an object.")
        for letter in ["A", "B", "C", "D"]:
            if letter not in q["options"]:
                raise ValueError(f"Question {i} missing option {letter}.")

    return payload


def transcript_to_distilled_content(client: OpenAI, transcript: str) -> str:
    chunks = chunk_text(transcript)
    if len(chunks) == 1:
        return chunks[0]

    log(f"Transcript is long; summarizing {len(chunks)} chunks before question generation.")
    chunk_summaries: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        log(f"  Summarizing chunk {idx}/{len(chunks)}")
        chunk_summaries.append(summarize_chunk(client, chunk, idx, len(chunks)))

    combined_summary = "\n\n".join(
        f"Chunk {i} summary:\n{summary}"
        for i, summary in enumerate(chunk_summaries, start=1)
    )

    final_prompt = f"""
You are consolidating chunk summaries from a podcast transcript for CEU item writing.

Your task:
1. Merge overlapping ideas.
2. Remove repetition.
3. Preserve conceptually important distinctions.
4. Produce a compact, information-dense synthesis that captures the key teachable points.
5. Keep the output grounded only in the supplied summaries.

Chunk summaries:
\"\"\"
{combined_summary}
\"\"\"
""".strip()

    return call_openai_with_retries(client, final_prompt)


def generate_questions_from_transcript(client: OpenAI, source_name: str, transcript: str) -> Dict[str, Any]:
    distilled_content = transcript_to_distilled_content(client, transcript)
    prompt = build_question_prompt(source_name, distilled_content)
    raw = call_openai_with_retries(client, prompt)
    return parse_questions_json(raw)


def render_questions_markdown(audio_path: Path, payload: Dict[str, Any]) -> str:
    title = audio_path.stem
    lines: List[str] = [f"# CEU Questions for {title}", ""]
    for q in payload["questions"]:
        lines.append(f"## Question {q['question_number']}")
        lines.append(q["question_stem"])
        lines.append("")
        for letter in ["A", "B", "C", "D"]:
            lines.append(f"{letter}. {q['options'][letter]}")
        lines.append("")
        lines.append(f"**Correct Answer:** {q['correct_answer']}")
        lines.append("")
        lines.append(f"**Rationale:** {q['rationale']}")
        lines.append("")
        lines.append(f"**Source Basis:** {q['source_basis']}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def save_question_outputs(audio_path: Path, payload: Dict[str, Any]) -> None:
    json_path = questions_json_path_for(audio_path)
    md_path = questions_md_path_for(audio_path)

    safe_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False))
    safe_write_text(md_path, render_questions_markdown(audio_path, payload))


# ============================================================
# PIPELINE
# ============================================================

def process_single_file(
    model: WhisperModel,
    client: OpenAI,
    audio_path: Path,
) -> Tuple[bool, str]:
    transcript_path = transcript_path_for(audio_path)
    questions_json_path = questions_json_path_for(audio_path)

    log("")
    log("=" * 80)
    log(f"Processing: {audio_path}")
    log("=" * 80)

    transcript_text: Optional[str] = None

    # ---- Transcript stage ----
    need_transcript = True
    if transcript_path.exists() and SKIP_EXISTING_TRANSCRIPTS and not (
        OVERWRITE_EMPTY_OUTPUTS and is_effectively_empty(transcript_path)
    ):
        log(f"Transcript exists; reusing: {transcript_path.name}")
        transcript_text = safe_read_text(transcript_path)
        # Re-transcribe if segments file is missing
        if not segments_path_for(audio_path).exists():
            log("Segments file missing; re-transcribing to regenerate...")
            need_transcript = True
        else:
            need_transcript = False

    if need_transcript:
        log("Transcribing audio...")
        transcript_text, segments = transcribe_audio(model, audio_path)
        transcript_text = sanitize_text(transcript_text)

        if not transcript_text:
            return False, "Transcript was empty."

        save_transcript_outputs(audio_path, transcript_text, segments)
        log(f"Saved transcript: {transcript_path.name}")
        log(f"Saved segments:   {segments_path_for(audio_path).name}")

    # ---- Question stage ----
    if transcript_text is None:
        transcript_text = safe_read_text(transcript_path)

    need_questions = True
    if questions_json_path.exists() and SKIP_EXISTING_QUESTIONS and not (
        OVERWRITE_EMPTY_OUTPUTS and is_effectively_empty(questions_json_path)
    ):
        log(f"Question file exists; skipping: {questions_json_path.name}")
        need_questions = False

    if need_questions:
        if not transcript_text.strip():
            return False, "Transcript file exists but is empty."

        log("Generating CEU questions via OpenAI...")
        question_payload = generate_questions_from_transcript(
            client=client,
            source_name=audio_path.stem,
            transcript=transcript_text,
        )
        save_question_outputs(audio_path, question_payload)
        log(f"Saved questions:  {questions_json_path.name}")
        log(f"Saved markdown:   {questions_md_path_for(audio_path).name}")

    return True, "OK"


def main() -> None:
    load_dotenv()

    log(f"Root directory: {ROOT_DIR}")
    wav_files = find_wav_files(ROOT_DIR)
    wav_files = [p for p in wav_files if should_process_file(p)]

    if not wav_files:
        log("No .wav files found that need processing.")
        return

    log(f"Found {len(wav_files)} .wav files needing work.")

    whisper_model = load_whisper_model()
    client = get_openai_client()

    success_count = 0
    failure_count = 0
    failures: List[Tuple[Path, str]] = []

    for idx, audio_path in enumerate(wav_files, start=1):
        log(f"\n[{idx}/{len(wav_files)}]")
        try:
            ok, msg = process_single_file(
                model=whisper_model,
                client=client,
                audio_path=audio_path,
            )
            if ok:
                success_count += 1
            else:
                failure_count += 1
                failures.append((audio_path, msg))
                log(f"FAILED: {msg}")
        except Exception as exc:
            failure_count += 1
            failures.append((audio_path, str(exc)))
            log(f"ERROR processing {audio_path}: {exc}")
            traceback.print_exc()

    log("\n" + "=" * 80)
    log("RUN COMPLETE")
    log("=" * 80)
    log(f"Successful: {success_count}")
    log(f"Failed:     {failure_count}")

    if failures:
        log("\nFailures:")
        for path, reason in failures:
            log(f"- {path}: {reason}")


if __name__ == "__main__":
    main()