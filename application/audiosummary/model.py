import uuid
from datetime import datetime, date
from sqlalchemy import String, Integer, Float, ForeignKey, Boolean, DateTime, Date, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.dialects.postgresql import JSONB

from database.base import BaseModel


class VideoTranscript(BaseModel):
    """
    Stores clean, noise-filtered audio transcripts per uploaded video,
    ordered chronologically for day-by-day summarization.
    """
    __tablename__ = "video_transcripts"

    tenant_id: Mapped[uuid.UUID] = mapped_column(nullable=False, index=True)
    gallery_media_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("gallery_media.id", ondelete="SET NULL"), nullable=True, index=True
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("advanced_people_analytics_sessions.id", ondelete="SET NULL"), nullable=True, index=True
    )
    camera_node_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("camera_nodes.id", ondelete="SET NULL"), nullable=True
    )

    video_name: Mapped[str] = mapped_column(String(255), nullable=False)
    video_path: Mapped[str] = mapped_column(String(512), nullable=False)
    camera_name: Mapped[str | None] = mapped_column(String(255), nullable=True)

    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    recording_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)

    has_audio: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true", nullable=False)
    # pending | processing | completed | no_audio | no_meaningful_speech | failed
    status: Mapped[str] = mapped_column(String(32), default="pending", server_default="pending", nullable=False)

    clean_transcript: Mapped[str | None] = mapped_column(Text, nullable=True)
    segments: Mapped[list[dict] | None] = mapped_column(JSONB, nullable=True)
    language: Mapped[str | None] = mapped_column(String(50), nullable=True)
    model_used: Mapped[str | None] = mapped_column(String(100), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    transcribed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DailyAudioSummary(BaseModel):
    """
    Stores day-by-day audio-only conversation summaries synthesized from chronological transcripts.
    """
    __tablename__ = "daily_audio_summaries"
    __table_args__ = (
        UniqueConstraint("tenant_id", "summary_date", name="uq_daily_audio_summaries_tenant_date"),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(nullable=False, index=True)
    summary_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)

    # pending | processing | completed | no_speech | failed
    status: Mapped[str] = mapped_column(String(32), default="pending", server_default="pending", nullable=False)
    summary_markdown: Mapped[str | None] = mapped_column(Text, nullable=True)
    key_topics: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    highlights: Mapped[list[dict] | None] = mapped_column(JSONB, nullable=True)

    video_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    transcribed_video_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    model_used: Mapped[str | None] = mapped_column(String(100), nullable=True)
    generation_mode: Mapped[str] = mapped_column(String(32), default="manual", server_default="manual", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    generated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AudioSummarySettings(BaseModel):
    """
    Per-tenant automation preferences for daily audio transcription and summary schedules.
    """
    __tablename__ = "audio_summary_settings"

    tenant_id: Mapped[uuid.UUID] = mapped_column(nullable=False, unique=True, index=True)
    auto_transcribe_enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true", nullable=False)
    auto_summary_enabled: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false", nullable=False)
    transcribe_time: Mapped[str] = mapped_column(String(5), default="22:00", server_default="22:00", nullable=False)
    summary_time: Mapped[str] = mapped_column(String(5), default="23:00", server_default="23:00", nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata", server_default="Asia/Kolkata", nullable=False)
