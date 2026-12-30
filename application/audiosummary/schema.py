import uuid
import datetime
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_hhmm(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    parts = cleaned.split(":")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise ValueError("Time must be in HH:MM 24-hour format (e.g. 22:00)")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError("Time must be between 00:00 and 23:59")
    return f"{hour:02d}:{minute:02d}"


class TranscriptSegment(BaseModel):
    start_sec: float = 0.0
    end_sec: float = 0.0
    timestamp_label: str = "00:00"
    speaker: Optional[str] = None
    text: str


class VideoTranscriptResponse(BaseModel):
    id: uuid.UUID
    tenant_id: uuid.UUID
    gallery_media_id: Optional[uuid.UUID] = None
    session_id: Optional[uuid.UUID] = None
    camera_node_id: Optional[uuid.UUID] = None
    video_name: str
    camera_name: Optional[str] = None
    recorded_at: datetime.datetime
    recording_date: datetime.date
    duration_seconds: Optional[float] = None
    has_audio: bool
    status: str
    clean_transcript: Optional[str] = None
    segments: Optional[List[TranscriptSegment]] = None
    language: Optional[str] = None
    model_used: Optional[str] = None
    error_message: Optional[str] = None
    transcribed_at: Optional[datetime.datetime] = None
    created_at: datetime.datetime

    model_config = ConfigDict(from_attributes=True)


class PendingVideoInfo(BaseModel):
    source_type: str  # "gallery_media" | "session"
    gallery_media_id: Optional[uuid.UUID] = None
    session_id: Optional[uuid.UUID] = None
    camera_node_id: Optional[uuid.UUID] = None
    camera_name: Optional[str] = None
    video_name: str
    recorded_at: datetime.datetime
    status: str = "unprocessed"  # "unprocessed" | "pending" | "processing" | "failed"


class DailyHighlightItem(BaseModel):
    time_label: str
    camera_name: Optional[str] = None
    topic: str
    summary: str


class DailyAudioSummaryResponse(BaseModel):
    id: uuid.UUID
    tenant_id: uuid.UUID
    summary_date: datetime.date
    status: str
    summary_markdown: Optional[str] = None
    key_topics: Optional[List[str]] = None
    highlights: Optional[List[DailyHighlightItem]] = None
    video_count: int
    transcribed_video_count: int
    model_used: Optional[str] = None
    generation_mode: str
    error_message: Optional[str] = None
    generated_at: Optional[datetime.datetime] = None

    model_config = ConfigDict(from_attributes=True)


class AudioSummarySettingsResponse(BaseModel):
    auto_transcribe_enabled: bool
    auto_summary_enabled: bool
    transcribe_time: str = "22:00"
    summary_time: str = "23:00"
    timezone: str

    model_config = ConfigDict(from_attributes=True)


class AudioSummarySettingsUpdate(BaseModel):
    auto_transcribe_enabled: Optional[bool] = None
    auto_summary_enabled: Optional[bool] = None
    transcribe_time: Optional[str] = Field(None, min_length=4, max_length=5)
    summary_time: Optional[str] = Field(None, min_length=4, max_length=5)
    timezone: Optional[str] = Field(None, min_length=1, max_length=64)

    @field_validator("transcribe_time", "summary_time")
    @classmethod
    def check_hhmm(cls, v: Optional[str]) -> Optional[str]:
        return _validate_hhmm(v)


class DayListItem(BaseModel):
    date: datetime.date
    total_videos: int
    transcribed_count: int
    meaningful_count: int
    pending_count: int
    no_audio_count: int
    failed_count: int
    summary_status: Optional[str] = None
    summary_generated_at: Optional[datetime.datetime] = None


class DayDetailResponse(BaseModel):
    date: datetime.date
    summary: Optional[DailyAudioSummaryResponse] = None
    transcripts: List[VideoTranscriptResponse] = Field(default_factory=list)
    pending_videos: List[PendingVideoInfo] = Field(default_factory=list)
    settings: AudioSummarySettingsResponse


class ForceTranscribeRequest(BaseModel):
    force_retranscribe: bool = False


class ForceTranscribeResponse(BaseModel):
    date: datetime.date
    queued_count: int
    task_id: Optional[str] = None
    message: str


class GenerateSummaryRequest(BaseModel):
    force_regenerate: bool = True
