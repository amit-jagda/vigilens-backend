import os
import json
import time
import base64
import logging
import tempfile
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx
from configs.base import settings

logger = logging.getLogger(__name__)

INLINE_AUDIO_LIMIT_BYTES = 15 * 1024 * 1024  # 15 MB threshold for Gemini inline_data vs Files API
GEMINI_API_BASE = "https://generativelanguage.googleapis.com"


def _parse_iso_datetime(raw: str) -> Optional[datetime]:
    """Parses ffprobe creation_time strings into timezone-aware UTC datetimes."""
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def probe_video_audio_metadata(video_path: str) -> Dict[str, Any]:
    """
    Uses ffprobe to check whether the video has an audio stream, its duration,
    and any embedded container creation_time tag.
    """
    result: Dict[str, Any] = {
        "has_audio": False,
        "duration_seconds": None,
        "creation_time": None,
    }
    if not video_path or not os.path.exists(video_path):
        return result

    try:
        audio_cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            video_path,
        ]
        audio_proc = subprocess.run(audio_cmd, capture_output=True, text=True, timeout=20)
        result["has_audio"] = "audio" in (audio_proc.stdout or "").lower()
    except Exception as exc:
        logger.warning(f"ffprobe audio stream check failed for {video_path}: {exc}")

    try:
        meta_cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration:format_tags=creation_time",
            "-of", "json",
            video_path,
        ]
        meta_proc = subprocess.run(meta_cmd, capture_output=True, text=True, timeout=20)
        if meta_proc.returncode == 0 and meta_proc.stdout:
            parsed = json.loads(meta_proc.stdout)
            fmt = parsed.get("format") or {}
            if fmt.get("duration") is not None:
                try:
                    result["duration_seconds"] = round(float(fmt["duration"]), 2)
                except (TypeError, ValueError):
                    pass
            tags = fmt.get("tags") or {}
            ct = tags.get("creation_time") or tags.get("CREATION_TIME")
            if ct:
                result["creation_time"] = _parse_iso_datetime(ct)
    except Exception as exc:
        logger.warning(f"ffprobe metadata check failed for {video_path}: {exc}")

    return result


def extract_lightweight_audio(video_path: str, output_mp3_path: str) -> bool:
    """
    Extracts a lightweight 16 kHz mono 32 kbps MP3 track using ffmpeg so CPU and
    upload bandwidth stay minimal.
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-b:a", "32k",
        "-f", "mp3",
        output_mp3_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {proc.stderr[-500:] if proc.stderr else 'unknown error'}")
    return os.path.exists(output_mp3_path) and os.path.getsize(output_mp3_path) > 0


def _candidate_gemini_models(preferred: Optional[str]) -> List[str]:
    models: List[str] = []
    for candidate in [
        preferred,
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-flash-latest",
        "gemini-3-flash-preview",
    ]:
        if candidate and candidate not in models:
            models.append(candidate)
    return models


def _upload_audio_to_gemini_files(audio_path: str, api_key: str) -> str:
    """Uploads an MP3 file to Gemini Files API and waits until it becomes ACTIVE."""
    file_size = os.path.getsize(audio_path)
    start_url = f"{GEMINI_API_BASE}/upload/v1beta/files?key={api_key}"
    headers = {
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(file_size),
        "X-Goog-Upload-Header-Content-Type": "audio/mp3",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        init_resp = client.post(
            start_url,
            headers=headers,
            json={"file": {"display_name": os.path.basename(audio_path)}},
        )
        init_resp.raise_for_status()
        upload_url = init_resp.headers.get("x-goog-upload-url") or init_resp.headers.get("X-Goog-Upload-URL")
        if not upload_url:
            raise RuntimeError("Gemini Files API did not return an upload URL")

        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        up_resp = client.post(
            upload_url,
            headers={
                "Content-Length": str(file_size),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            content=audio_bytes,
        )
        up_resp.raise_for_status()
        file_info = up_resp.json().get("file", {})
        file_uri = file_info.get("uri")
        file_name = file_info.get("name")
        state = file_info.get("state", "ACTIVE")

        # Poll briefly if file is still processing
        attempts = 0
        while state == "PROCESSING" and attempts < 20 and file_name:
            time.sleep(2)
            status_resp = client.get(f"{GEMINI_API_BASE}/v1beta/{file_name}?key={api_key}")
            status_resp.raise_for_status()
            info = status_resp.json()
            state = info.get("state", "ACTIVE")
            file_uri = info.get("uri", file_uri)
            attempts += 1

        if state == "FAILED":
            raise RuntimeError("Gemini Files API failed to process uploaded audio file")
        if not file_uri:
            raise RuntimeError("Gemini Files API did not return a file URI")
        return file_uri


def _delete_gemini_file(file_uri: str, api_key: str) -> None:
    """Best-effort cleanup of uploaded Gemini Files API object."""
    try:
        # file_uri ends with /files/<id>
        if "/files/" not in file_uri:
            return
        file_id = file_uri.split("/files/")[-1]
        with httpx.Client(timeout=15.0) as client:
            client.delete(f"{GEMINI_API_BASE}/v1beta/files/{file_id}?key={api_key}")
    except Exception:
        pass


def _extract_json_from_gemini_response(data: Dict[str, Any]) -> Dict[str, Any]:
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {json.dumps(data)[:400]}")
    parts = candidates[0].get("content", {}).get("parts") or []
    raw_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not raw_text:
        raise RuntimeError("Gemini returned empty text payload")

    # Strip markdown code fences if present
    if raw_text.startswith("```"):
        raw_text = raw_text.split("\n", 1)[-1]
        if raw_text.endswith("```"):
            raw_text = raw_text.rsplit("```", 1)[0].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end > start:
            return json.loads(raw_text[start:end + 1])
        raise


def _format_sec_label(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _speaker_overlaps_segment(
    sp: Dict[str, Any], start_sec: float, end_sec: float, margin: float = 1.5
) -> bool:
    intervals = sp.get("intervals") or []
    if not intervals and sp.get("first_seen") is not None and sp.get("last_seen") is not None:
        intervals = [(sp["first_seen"], sp["last_seen"])]
    if not intervals:
        return True
    return any(iv[0] - margin <= end_sec and iv[1] + margin >= start_sec for iv in intervals)


def _attribute_speakers_to_segments(
    raw_segments: List[Dict[str, Any]],
    detected_speakers: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """
    Separates distinct voices first and applies tiered attribution:
    - Confirmed name only when a single detected person uniquely matches the voice (never merging 2 voices into 1 person).
    - 'Speaker N (Possibly A / B)' when multiple detected people overlap a voice's segments.
    - 'Unidentified Speaker N' when a voice has no unambiguous visual match (e.g. off-camera speaker).
    """
    parsed_segs: List[Dict[str, Any]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            continue
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start_sec = float(seg.get("start_sec") or 0.0)
        end_sec = float(seg.get("end_sec") or start_sec)
        voice_key = (seg.get("speaker") or "Speaker 1").strip() or "Speaker 1"
        parsed_segs.append({
            "start_sec": round(start_sec, 2),
            "end_sec": round(end_sec, 2),
            "timestamp_label": _format_sec_label(start_sec),
            "voice_key": voice_key,
            "text": text,
        })

    if not parsed_segs:
        return []

    unique_voices: List[str] = []
    for s in parsed_segs:
        if s["voice_key"] not in unique_voices:
            unique_voices.append(s["voice_key"])

    # Normalize voice display names to Speaker 1, Speaker 2, ...
    voice_label_map: Dict[str, str] = {
        vk: f"Speaker {idx}" for idx, vk in enumerate(unique_voices, start=1)
    }

    speakers_list = detected_speakers or []
    final_label_by_voice: Dict[str, str] = {}

    if not speakers_list:
        for vk in unique_voices:
            final_label_by_voice[vk] = (
                "Unidentified Speaker" if len(unique_voices) == 1 else f"Unidentified {voice_label_map[vk]}"
            )
    elif len(unique_voices) == 1:
        vk = unique_voices[0]
        if len(speakers_list) == 1:
            sp = speakers_list[0]
            final_label_by_voice[vk] = f"{sp['name']} ({sp.get('role', 'Person')})"
        else:
            names = " / ".join(sp["name"] for sp in speakers_list)
            final_label_by_voice[vk] = f"{voice_label_map[vk]} (Possibly {names})"
    else:
        # Multi-voice clip: check which detected people overlap each voice's segments
        voice_candidates: Dict[str, List[Dict[str, Any]]] = {}
        for vk in unique_voices:
            v_segs = [s for s in parsed_segs if s["voice_key"] == vk]
            matching = [
                sp for sp in speakers_list
                if any(_speaker_overlaps_segment(sp, s["start_sec"], s["end_sec"]) for s in v_segs)
            ]
            voice_candidates[vk] = matching

        # Count how many distinct voices each detected person is a candidate for
        person_claim_count: Dict[str, int] = {}
        for matching in voice_candidates.values():
            for sp in matching:
                person_claim_count[sp["name"]] = person_claim_count.get(sp["name"], 0) + 1

        for vk in unique_voices:
            matching = voice_candidates[vk]
            base = voice_label_map[vk]
            if len(matching) == 1 and person_claim_count.get(matching[0]["name"], 0) == 1:
                sp = matching[0]
                final_label_by_voice[vk] = f"{sp['name']} ({sp.get('role', 'Person')})"
            elif len(matching) >= 2:
                names = " / ".join(sp["name"] for sp in matching)
                final_label_by_voice[vk] = f"{base} (Possibly {names})"
            else:
                final_label_by_voice[vk] = f"Unidentified {base}"

    return [
        {
            "start_sec": s["start_sec"],
            "end_sec": s["end_sec"],
            "timestamp_label": s["timestamp_label"],
            "speaker": final_label_by_voice[s["voice_key"]],
            "text": s["text"],
        }
        for s in parsed_segs
    ]


def transcribe_video_audio_with_gemini(
    video_path: str,
    video_name: str,
    camera_name: Optional[str] = None,
    detected_speakers: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Extracts lightweight audio from a video file and transcribes only coherent,
    meaningful spoken conversations using Gemini (same GEMINI_API_KEY).
    Filters out background noise, silence, and isolated 1-2 broken dialogue fragments.
    """
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in backend environment.")

    meta = probe_video_audio_metadata(video_path)
    if not meta["has_audio"]:
        return {
            "has_audio": False,
            "has_meaningful_speech": False,
            "duration_seconds": meta["duration_seconds"],
            "creation_time": meta["creation_time"],
            "language": None,
            "segments": [],
            "clean_transcript": "",
            "model_used": None,
        }

    with tempfile.TemporaryDirectory(prefix="vigilens_audio_") as tmp_dir:
        mp3_path = os.path.join(tmp_dir, "extracted_audio.mp3")
        has_bytes = extract_lightweight_audio(video_path, mp3_path)
        if not has_bytes:
            return {
                "has_audio": False,
                "has_meaningful_speech": False,
                "duration_seconds": meta["duration_seconds"],
                "creation_time": meta["creation_time"],
                "language": None,
                "segments": [],
                "clean_transcript": "",
                "model_used": None,
            }

        file_size = os.path.getsize(mp3_path)
        uploaded_uri: Optional[str] = None
        if file_size > INLINE_AUDIO_LIMIT_BYTES:
            uploaded_uri = _upload_audio_to_gemini_files(mp3_path, api_key)
            audio_part: Dict[str, Any] = {
                "file_data": {"mime_type": "audio/mp3", "file_uri": uploaded_uri}
            }
        else:
            with open(mp3_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            audio_part = {
                "inline_data": {"mime_type": "audio/mp3", "data": b64}
            }

        prompt = (
            "You are an audio transcription, voice-diarization, and conversation-filtering engine for workplace/CCTV video recordings.\n"
            f"Video: {video_name}" + (f" (Camera: {camera_name})" if camera_name else "") + "\n\n"
            "Instructions:\n"
            "1. VOICE DIARIZATION FIRST: Listen carefully to voice pitch, timbre, cadence, and conversational turn-taking. "
            "Always separate distinct voices into consistent labels: 'Speaker 1', 'Speaker 2', 'Speaker 3', etc. "
            "NEVER merge two different voices into the same speaker label, even in a short clip or interview/Q&A.\n"
            "2. STRICT NOISE & FRAGMENT FILTERING: Do NOT transcribe background hum, wind, footsteps, static, TV/radio bleed, "
            "unintelligible murmurs, or isolated 1-2 broken/nonsensical words or disconnected half-phrases that carry no coherent meaning.\n"
            "3. Only include coherent, meaningful speech or conversations. Preserve timestamps accurately.\n"
            "4. If the audio is silent or contains only noise / incoherent 1-2 word fragments, set has_meaningful_speech=false, "
            "segments=[], and clean_transcript=\"\".\n"
            "5. Return ONLY valid JSON with this exact schema:\n"
            "{\n"
            '  "has_meaningful_speech": boolean,\n'
            '  "language": string or null,\n'
            '  "segments": [\n'
            "    {\n"
            '      "start_sec": number,\n'
            '      "end_sec": number,\n'
            '      "speaker": string or null,\n'
            '      "text": string\n'
            "    }\n"
            "  ],\n"
            '  "clean_transcript": string\n'
            "}"
        )

        payload = {
            "contents": [{"role": "user", "parts": [audio_part, {"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }

        last_err: Optional[Exception] = None
        try:
            for model_name in _candidate_gemini_models(settings.AUDIO_TRANSCRIPTION_MODEL):
                endpoint = f"{GEMINI_API_BASE}/v1beta/models/{model_name}:generateContent?key={api_key}"
                try:
                    with httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
                        resp = client.post(endpoint, json=payload)
                        resp.raise_for_status()
                        parsed = _extract_json_from_gemini_response(resp.json())

                    raw_segments = parsed.get("segments") or []
                    clean_segments = _attribute_speakers_to_segments(raw_segments, detected_speakers)

                    clean_transcript = (parsed.get("clean_transcript") or "").strip()
                    if clean_segments:
                        clean_transcript = "\n".join(
                            f"[{s['timestamp_label']}] " + (f"{s['speaker']}: " if s.get("speaker") else "") + s["text"]
                            for s in clean_segments
                        )

                    has_speech = bool(parsed.get("has_meaningful_speech")) and bool(clean_transcript)
                    return {
                        "has_audio": True,
                        "has_meaningful_speech": has_speech,
                        "duration_seconds": meta["duration_seconds"],
                        "creation_time": meta["creation_time"],
                        "language": parsed.get("language"),
                        "segments": clean_segments if has_speech else [],
                        "clean_transcript": clean_transcript if has_speech else "",
                        "model_used": model_name,
                    }
                except Exception as exc:
                    last_err = exc
                    logger.warning(f"Gemini audio transcription attempt failed with {model_name}: {exc}")
                    continue
        finally:
            if uploaded_uri:
                _delete_gemini_file(uploaded_uri, api_key)

        raise RuntimeError(f"All Gemini transcription attempts failed: {last_err}")


async def summarize_day_transcripts_with_gemini(
    summary_date_str: str,
    chronological_entries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Synthesizes a whole-day audio-only conversation summary from chronologically ordered
    clean transcripts (Morning -> Noon -> Evening -> Night), performing a Level-2 filter
    to discard any remaining isolated 1-2 line broken dialogue fragments.
    """
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in backend environment.")

    if not chronological_entries:
        return {
            "has_meaningful_conversations": False,
            "summary_markdown": "No meaningful spoken conversations were recorded on this day.",
            "key_topics": [],
            "highlights": [],
            "model_used": None,
        }

    formatted_blocks = []
    for idx, item in enumerate(chronological_entries, start=1):
        speakers = item.get("detected_speakers") or []
        speaker_str = (
            ", ".join(f"{s['name']} ({s.get('role', 'Person')})" for s in speakers)
            if speakers
            else "Unknown"
        )
        header = (
            f"### Clip {idx} | {item['day_phase']} | {item['local_time_label']} | "
            f"Camera: {item.get('camera_name') or 'Unassigned'} | Video: {item['video_name']} | "
            f"Detected People: {speaker_str}"
        )
        formatted_blocks.append(f"{header}\n{item['clean_transcript']}")

    transcript_corpus = "\n\n".join(formatted_blocks)

    prompt = (
        f"You are summarizing the spoken conversations and talks from all video recordings on {summary_date_str}.\n"
        "The transcripts below are ordered chronologically from Morning -> Noon -> Evening -> Night.\n\n"
        "STRICT RULES:\n"
        "1. AUDIO-ONLY SUMMARY: Summarize ONLY the spoken conversations, meetings, discussions, and verbal talks. "
        "Do NOT include or invent visual CCTV analytics, people counts, or camera dwell metrics.\n"
        "2. SPEAKER ATTRIBUTION: Each clip lists `Detected People` (identified via face/body recognition) and speaker labels in the transcript. "
        "When a speaker is confirmed by name (e.g., `Raj s (Employee 1066)`), attribute their statements to them. "
        "When a transcript uses `Unidentified Speaker` or `Speaker N (Possibly A / B)`, do NOT falsely attribute all lines to one person—clearly describe the multi-speaker exchange (e.g., 'In a conversation involving A and B...' or 'An unidentified speaker asked..., and...').\n"
        "3. LEVEL-2 NOISE & FRAGMENT FILTERING: If any clip still contains only 1-2 disconnected/broken gibberish words "
        "or non-meaningful chatter, ignore those fragments; however, do NOT discard coherent full sentences.\n"
        "4. SCANNABLE BULLET-POINT FORMAT (NO DENSE PARAGRAPHS): Format `summary_markdown` so a busy reader can scan the whole day in seconds without reading transcripts:\n"
        "   - Start with `### Day Overview` followed by 2-4 short bullet points (`- ...`) covering the main speakers, themes, and overall outcome.\n"
        "   - Then group chronologically by time-of-day (`### Morning`, `### Noon / Afternoon`, `### Evening`, `### Night` — include ONLY phases that have conversations).\n"
        "   - Under each phase, write concise bullet points in the format:\n"
        "     `- **[Time — Camera | Speaker]**: Crisp takeaway, statement, or topic discussed.`\n"
        "   - End with `### Key Decisions & Action Items` as bullet points if any decisions, follow-ups, or open questions were raised.\n"
        "   - Never write multi-sentence prose paragraphs; every section must use clean Markdown bullet points.\n"
        "5. Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "has_meaningful_conversations": boolean,\n'
        '  "summary_markdown": string,\n'
        '  "key_topics": [string],\n'
        '  "highlights": [\n'
        '    {"time_label": string, "camera_name": string or null, "topic": string, "summary": string}\n'
        "  ]\n"
        "}\n\n"
        f"TRANSCRIPTS FOR {summary_date_str}:\n\n{transcript_corpus}"
    )

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }

    last_err: Optional[Exception] = None
    for model_name in _candidate_gemini_models(settings.AUDIO_SUMMARY_MODEL):
        endpoint = f"{GEMINI_API_BASE}/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
                resp = await client.post(endpoint, json=payload)
                resp.raise_for_status()
                parsed = _extract_json_from_gemini_response(resp.json())

            return {
                "has_meaningful_conversations": bool(parsed.get("has_meaningful_conversations")),
                "summary_markdown": (parsed.get("summary_markdown") or "").strip(),
                "key_topics": [str(t).strip() for t in (parsed.get("key_topics") or []) if str(t).strip()],
                "highlights": [
                    {
                        "time_label": str(h.get("time_label") or ""),
                        "camera_name": h.get("camera_name"),
                        "topic": str(h.get("topic") or ""),
                        "summary": str(h.get("summary") or ""),
                    }
                    for h in (parsed.get("highlights") or [])
                    if isinstance(h, dict) and (h.get("topic") or h.get("summary"))
                ],
                "model_used": model_name,
            }
        except Exception as exc:
            last_err = exc
            logger.warning(f"Gemini daily summary attempt failed with {model_name}: {exc}")
            continue

    raise RuntimeError(f"All Gemini daily summary attempts failed: {last_err}")
