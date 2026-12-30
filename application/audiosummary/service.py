import os
import uuid
import logging
from datetime import datetime, date, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import select, and_, desc
from sqlalchemy.ext.asyncio import AsyncSession

from configs.base import settings
from modules.gallery.model import GalleryMedia
from modules.employees.model import Employee
from application.advancedpeopleanalytics.model import (
    AdvancedEmployeeAttendanceLog,
    AdvancedPeopleAnalyticsSession,
    AdvancedPersonIdentity,
    AdvancedVisitorAttendanceLog,
    CameraNode,
)
from application.audiosummary.model import VideoTranscript, DailyAudioSummary, AudioSummarySettings
from application.audiosummary.schema import (
    AudioSummarySettingsResponse,
    AudioSummarySettingsUpdate,
    DailyAudioSummaryResponse,
    DayDetailResponse,
    DayListItem,
    PendingVideoInfo,
    VideoTranscriptResponse,
)
from application.audiosummary.gemini_audio import (
    summarize_day_transcripts_with_gemini,
    transcribe_video_audio_with_gemini,
)
from services.storage import storage_client

logger = logging.getLogger(__name__)


def resolve_timezone(tz_name: Optional[str]) -> timezone | ZoneInfo:
    name = (tz_name or settings.CRON_TIMEZONE or "Asia/Kolkata").strip()
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        if name in {"Asia/Kolkata", "Asia/Calcutta", "IST"}:
            return timezone(timedelta(hours=5, minutes=30))
        return timezone.utc


def to_local_date(dt: datetime, tz_name: Optional[str]) -> date:
    tz = resolve_timezone(tz_name)
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return aware.astimezone(tz).date()


def format_local_time_label(dt: datetime, tz_name: Optional[str]) -> str:
    tz = resolve_timezone(tz_name)
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return aware.astimezone(tz).strftime("%I:%M %p")


def get_day_phase(dt: datetime, tz_name: Optional[str]) -> str:
    tz = resolve_timezone(tz_name)
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    hour = aware.astimezone(tz).hour
    if 5 <= hour < 12:
        return "Morning"
    if 12 <= hour < 17:
        return "Noon"
    if 17 <= hour < 21:
        return "Evening"
    return "Night"


class AudioSummaryService:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_or_create_settings(self, tenant_id: uuid.UUID) -> AudioSummarySettings:
        stmt = select(AudioSummarySettings).where(
            and_(
                AudioSummarySettings.tenant_id == tenant_id,
                AudioSummarySettings.is_delete == False,
            )
        )
        res = await self.db.execute(stmt)
        obj = res.scalar_one_or_none()
        if obj is None:
            obj = AudioSummarySettings(
                tenant_id=tenant_id,
                auto_transcribe_enabled=True,
                auto_summary_enabled=False,
                transcribe_time="22:00",
                summary_time="23:00",
                timezone=settings.CRON_TIMEZONE or "Asia/Kolkata",
            )
            self.db.add(obj)
            await self.db.commit()
            await self.db.refresh(obj)
        return obj

    async def update_settings(
        self, tenant_id: uuid.UUID, payload: AudioSummarySettingsUpdate
    ) -> AudioSummarySettings:
        obj = await self.get_or_create_settings(tenant_id)
        if payload.auto_transcribe_enabled is not None:
            obj.auto_transcribe_enabled = payload.auto_transcribe_enabled
        if payload.auto_summary_enabled is not None:
            obj.auto_summary_enabled = payload.auto_summary_enabled
        if payload.transcribe_time is not None:
            obj.transcribe_time = payload.transcribe_time
        if payload.summary_time is not None:
            obj.summary_time = payload.summary_time
        if payload.timezone is not None:
            # Validate timezone name doesn't crash
            resolve_timezone(payload.timezone)
            obj.timezone = payload.timezone.strip()
        await self.db.commit()
        await self.db.refresh(obj)
        return obj

    async def _collect_video_sources(
        self, tenant_id: uuid.UUID, tz_name: str
    ) -> Tuple[List[Dict[str, Any]], List[VideoTranscript]]:
        """
        Discovers all uploaded videos for the tenant from GalleryMedia and
        AdvancedPeopleAnalyticsSession, pairing them with any existing VideoTranscript.
        """
        cam_stmt = select(CameraNode).where(
            and_(CameraNode.tenant_id == tenant_id, CameraNode.is_delete == False)
        )
        cam_res = await self.db.execute(cam_stmt)
        camera_map = {c.id: c.name for c in cam_res.scalars().all()}

        gallery_stmt = select(GalleryMedia).where(
            and_(
                GalleryMedia.tenant_id == tenant_id,
                GalleryMedia.media_type == "video",
                GalleryMedia.is_delete == False,
            )
        )
        gallery_res = await self.db.execute(gallery_stmt)
        gallery_videos = list(gallery_res.scalars().all())

        sess_stmt = (
            select(AdvancedPeopleAnalyticsSession)
            .where(
                and_(
                    AdvancedPeopleAnalyticsSession.tenant_id == tenant_id,
                    AdvancedPeopleAnalyticsSession.is_delete == False,
                )
            )
            .order_by(desc(AdvancedPeopleAnalyticsSession.created_at))
        )
        sess_res = await self.db.execute(sess_stmt)
        sessions = list(sess_res.scalars().all())

        tx_stmt = (
            select(VideoTranscript)
            .where(
                and_(
                    VideoTranscript.tenant_id == tenant_id,
                    VideoTranscript.is_delete == False,
                )
            )
            .order_by(VideoTranscript.recorded_at.asc(), VideoTranscript.created_at.asc())
        )
        tx_res = await self.db.execute(tx_stmt)
        transcripts = list(tx_res.scalars().all())

        tx_by_gallery: Dict[uuid.UUID, VideoTranscript] = {}
        tx_by_session: Dict[uuid.UUID, VideoTranscript] = {}
        tx_by_path: Dict[str, VideoTranscript] = {}
        for tx in transcripts:
            if tx.gallery_media_id:
                tx_by_gallery[tx.gallery_media_id] = tx
            if tx.session_id:
                tx_by_session[tx.session_id] = tx
            if tx.video_path:
                tx_by_path[os.path.normpath(tx.video_path)] = tx

        # Map latest session metadata per gallery_media_id
        session_by_gallery: Dict[uuid.UUID, AdvancedPeopleAnalyticsSession] = {}
        for s in sessions:
            if s.gallery_media_id and s.gallery_media_id not in session_by_gallery:
                session_by_gallery[s.gallery_media_id] = s

        sources: List[Dict[str, Any]] = []
        covered_paths = set()

        for g in gallery_videos:
            linked_sess = session_by_gallery.get(g.id)
            existing_tx = tx_by_gallery.get(g.id) or (
                tx_by_session.get(linked_sess.id) if linked_sess else None
            ) or tx_by_path.get(os.path.normpath(g.filepath))

            if existing_tx:
                rec_at = existing_tx.recorded_at
                rec_date = existing_tx.recording_date
            else:
                rec_at = (
                    (linked_sess.recording_started_at if linked_sess and linked_sess.recording_started_at else None)
                    or g.created_at
                )
                rec_date = to_local_date(rec_at, tz_name)

            cam_id = linked_sess.camera_node_id if linked_sess else None
            cam_name = camera_map.get(cam_id) if cam_id else None
            covered_paths.add(os.path.normpath(g.filepath))

            sources.append({
                "source_type": "gallery_media",
                "gallery_media_id": g.id,
                "session_id": linked_sess.id if linked_sess else None,
                "camera_node_id": cam_id,
                "camera_name": cam_name,
                "video_name": g.filename,
                "video_path": g.filepath,
                "recorded_at": rec_at,
                "recording_date": rec_date,
                "transcript": existing_tx,
            })

        # Also include direct-path APA sessions that don't reference GalleryMedia
        for s in sessions:
            if s.gallery_media_id:
                continue
            norm_path = os.path.normpath(s.video_path)
            if norm_path in covered_paths:
                continue
            covered_paths.add(norm_path)
            existing_tx = tx_by_session.get(s.id) or tx_by_path.get(norm_path)
            if existing_tx:
                rec_at = existing_tx.recorded_at
                rec_date = existing_tx.recording_date
            else:
                rec_at = s.recording_started_at or s.created_at
                rec_date = to_local_date(rec_at, tz_name)

            sources.append({
                "source_type": "session",
                "gallery_media_id": None,
                "session_id": s.id,
                "camera_node_id": s.camera_node_id,
                "camera_name": camera_map.get(s.camera_node_id) if s.camera_node_id else None,
                "video_name": s.video_name,
                "video_path": s.video_path,
                "recorded_at": rec_at,
                "recording_date": rec_date,
                "transcript": existing_tx,
            })

        sources.sort(key=lambda item: item["recorded_at"])
        return sources, transcripts

    async def list_days(self, tenant_id: uuid.UUID) -> List[DayListItem]:
        cfg = await self.get_or_create_settings(tenant_id)
        sources, transcripts = await self._collect_video_sources(tenant_id, cfg.timezone)

        sum_stmt = select(DailyAudioSummary).where(
            and_(
                DailyAudioSummary.tenant_id == tenant_id,
                DailyAudioSummary.is_delete == False,
            )
        )
        sum_res = await self.db.execute(sum_stmt)
        summary_by_date = {s.summary_date: s for s in sum_res.scalars().all()}

        buckets: Dict[date, Dict[str, int]] = {}
        for src in sources:
            d = src["recording_date"]
            b = buckets.setdefault(d, {
                "total_videos": 0,
                "transcribed_count": 0,
                "meaningful_count": 0,
                "pending_count": 0,
                "no_audio_count": 0,
                "failed_count": 0,
            })
            b["total_videos"] += 1
            tx: Optional[VideoTranscript] = src.get("transcript")
            if not tx or tx.status in {"pending", "processing"}:
                b["pending_count"] += 1
            elif tx.status == "completed":
                b["transcribed_count"] += 1
                b["meaningful_count"] += 1
            elif tx.status in {"no_audio", "no_meaningful_speech"}:
                b["transcribed_count"] += 1
                b["no_audio_count"] += 1
            elif tx.status == "failed":
                b["failed_count"] += 1

        # Include dates that only have summaries or orphaned transcripts
        for tx in transcripts:
            if tx.recording_date not in buckets:
                buckets[tx.recording_date] = {
                    "total_videos": 1,
                    "transcribed_count": 1 if tx.status in {"completed", "no_audio", "no_meaningful_speech"} else 0,
                    "meaningful_count": 1 if tx.status == "completed" else 0,
                    "pending_count": 1 if tx.status in {"pending", "processing"} else 0,
                    "no_audio_count": 1 if tx.status in {"no_audio", "no_meaningful_speech"} else 0,
                    "failed_count": 1 if tx.status == "failed" else 0,
                }
        for d in summary_by_date:
            buckets.setdefault(d, {
                "total_videos": 0,
                "transcribed_count": 0,
                "meaningful_count": 0,
                "pending_count": 0,
                "no_audio_count": 0,
                "failed_count": 0,
            })

        items: List[DayListItem] = []
        for d in sorted(buckets.keys(), reverse=True):
            b = buckets[d]
            summ = summary_by_date.get(d)
            items.append(DayListItem(
                date=d,
                total_videos=b["total_videos"],
                transcribed_count=b["transcribed_count"],
                meaningful_count=b["meaningful_count"],
                pending_count=b["pending_count"],
                no_audio_count=b["no_audio_count"],
                failed_count=b["failed_count"],
                summary_status=summ.status if summ else None,
                summary_generated_at=summ.generated_at if summ else None,
            ))
        return items

    async def get_day_detail(self, tenant_id: uuid.UUID, target_date: date) -> DayDetailResponse:
        cfg = await self.get_or_create_settings(tenant_id)
        sources, _ = await self._collect_video_sources(tenant_id, cfg.timezone)

        day_sources = [s for s in sources if s["recording_date"] == target_date]
        pending_videos: List[PendingVideoInfo] = []
        tx_ids_seen = set()
        day_transcripts: List[VideoTranscript] = []

        for src in day_sources:
            tx: Optional[VideoTranscript] = src.get("transcript")
            if tx is None:
                pending_videos.append(PendingVideoInfo(
                    source_type=src["source_type"],
                    gallery_media_id=src["gallery_media_id"],
                    session_id=src["session_id"],
                    camera_node_id=src["camera_node_id"],
                    camera_name=src["camera_name"],
                    video_name=src["video_name"],
                    recorded_at=src["recorded_at"],
                    status="unprocessed",
                ))
            else:
                tx_ids_seen.add(tx.id)
                day_transcripts.append(tx)
                if tx.status in {"pending", "processing", "failed"}:
                    pending_videos.append(PendingVideoInfo(
                        source_type=src["source_type"],
                        gallery_media_id=src["gallery_media_id"],
                        session_id=src["session_id"],
                        camera_node_id=src["camera_node_id"],
                        camera_name=src["camera_name"],
                        video_name=src["video_name"],
                        recorded_at=tx.recorded_at,
                        status=tx.status,
                    ))

        # Include any transcripts for target_date whose source media might have been deleted
        extra_tx_stmt = (
            select(VideoTranscript)
            .where(
                and_(
                    VideoTranscript.tenant_id == tenant_id,
                    VideoTranscript.recording_date == target_date,
                    VideoTranscript.is_delete == False,
                )
            )
            .order_by(VideoTranscript.recorded_at.asc())
        )
        extra_res = await self.db.execute(extra_tx_stmt)
        for tx in extra_res.scalars().all():
            if tx.id not in tx_ids_seen:
                day_transcripts.append(tx)

        day_transcripts.sort(key=lambda t: (t.recorded_at, t.created_at))

        sum_stmt = select(DailyAudioSummary).where(
            and_(
                DailyAudioSummary.tenant_id == tenant_id,
                DailyAudioSummary.summary_date == target_date,
                DailyAudioSummary.is_delete == False,
            )
        )
        sum_res = await self.db.execute(sum_stmt)
        summ = sum_res.scalar_one_or_none()

        return DayDetailResponse(
            date=target_date,
            summary=DailyAudioSummaryResponse.model_validate(summ) if summ else None,
            transcripts=[VideoTranscriptResponse.model_validate(t) for t in day_transcripts],
            pending_videos=pending_videos,
            settings=AudioSummarySettingsResponse.model_validate(cfg),
        )

    async def prepare_day_transcription_records(
        self,
        tenant_id: uuid.UUID,
        target_date: date,
        force_retranscribe: bool = False,
    ) -> List[uuid.UUID]:
        """
        Ensures VideoTranscript records exist in 'pending' state for all target videos
        of target_date, sorted chronologically (morning -> noon -> evening).
        Returns the ordered list of VideoTranscript IDs to process.
        """
        cfg = await self.get_or_create_settings(tenant_id)
        sources, _ = await self._collect_video_sources(tenant_id, cfg.timezone)
        day_sources = [s for s in sources if s["recording_date"] == target_date]
        day_sources.sort(key=lambda s: s["recorded_at"])

        queued_ids: List[uuid.UUID] = []
        for src in day_sources:
            existing: Optional[VideoTranscript] = src.get("transcript")
            if existing:
                if not force_retranscribe and existing.status in {
                    "completed",
                    "no_audio",
                    "no_meaningful_speech",
                    "processing",
                }:
                    continue
                existing.status = "pending"
                existing.error_message = None
                await self.db.flush()
                queued_ids.append(existing.id)
            else:
                new_tx = VideoTranscript(
                    tenant_id=tenant_id,
                    gallery_media_id=src["gallery_media_id"],
                    session_id=src["session_id"],
                    camera_node_id=src["camera_node_id"],
                    video_name=src["video_name"],
                    video_path=src["video_path"],
                    camera_name=src["camera_name"],
                    recorded_at=src["recorded_at"],
                    recording_date=src["recording_date"],
                    status="pending",
                )
                self.db.add(new_tx)
                await self.db.flush()
                queued_ids.append(new_tx.id)

        await self.db.commit()
        return queued_ids

    async def _get_session_detected_speakers(
        self,
        tenant_id: uuid.UUID,
        session_id: Optional[uuid.UUID],
        gallery_media_id: Optional[uuid.UUID] = None,
    ) -> List[Dict[str, Any]]:
        """
        Looks up visually detected employees and named visitors from the linked APA session
        so speech transcripts and daily summaries can attribute speakers accurately.
        """
        target_session_id = session_id
        if target_session_id is None and gallery_media_id is not None:
            sess_stmt = (
                select(AdvancedPeopleAnalyticsSession.id)
                .where(
                    and_(
                        AdvancedPeopleAnalyticsSession.tenant_id == tenant_id,
                        AdvancedPeopleAnalyticsSession.gallery_media_id == gallery_media_id,
                        AdvancedPeopleAnalyticsSession.is_delete == False,
                    )
                )
                .order_by(desc(AdvancedPeopleAnalyticsSession.created_at))
                .limit(1)
            )
            sess_res = await self.db.execute(sess_stmt)
            target_session_id = sess_res.scalar_one_or_none()

        if target_session_id is None:
            return []

        speakers_by_name: Dict[str, Dict[str, Any]] = {}

        def _add_speaker_interval(
            name: str,
            role: str,
            first_seen: Optional[float],
            last_seen: Optional[float],
        ) -> None:
            if not name:
                return
            entry = speakers_by_name.get(name)
            interval = (first_seen, last_seen) if (first_seen is not None and last_seen is not None) else None
            if entry is None:
                speakers_by_name[name] = {
                    "name": name,
                    "role": role,
                    "first_seen": first_seen,
                    "last_seen": last_seen,
                    "intervals": [interval] if interval else [],
                }
            else:
                if interval:
                    entry["intervals"].append(interval)
                    if entry["first_seen"] is None or first_seen < entry["first_seen"]:
                        entry["first_seen"] = first_seen
                    if entry["last_seen"] is None or last_seen > entry["last_seen"]:
                        entry["last_seen"] = last_seen

        emp_stmt = (
            select(
                Employee.first_name,
                Employee.last_name,
                Employee.employee_code,
                AdvancedEmployeeAttendanceLog.first_seen,
                AdvancedEmployeeAttendanceLog.last_seen,
            )
            .join(Employee, Employee.id == AdvancedEmployeeAttendanceLog.employee_id)
            .where(
                and_(
                    AdvancedEmployeeAttendanceLog.session_id == target_session_id,
                    Employee.is_delete == False,
                )
            )
        )
        emp_res = await self.db.execute(emp_stmt)
        for first_name, last_name, emp_code, first_seen, last_seen in emp_res.fetchall():
            full_name = f"{first_name or ''} {last_name or ''}".strip()
            role = f"Employee {emp_code}".strip() if emp_code else "Employee"
            _add_speaker_interval(full_name, role, first_seen, last_seen)

        vis_stmt = (
            select(
                AdvancedPersonIdentity.first_name,
                AdvancedPersonIdentity.last_name,
                AdvancedPersonIdentity.visitor_name,
                AdvancedPersonIdentity.is_employee,
                AdvancedVisitorAttendanceLog.first_seen,
                AdvancedVisitorAttendanceLog.last_seen,
            )
            .join(AdvancedPersonIdentity, AdvancedPersonIdentity.id == AdvancedVisitorAttendanceLog.identity_id)
            .where(
                and_(
                    AdvancedVisitorAttendanceLog.session_id == target_session_id,
                    AdvancedPersonIdentity.is_delete == False,
                )
            )
        )
        vis_res = await self.db.execute(vis_stmt)
        for first_name, last_name, visitor_name, is_emp, first_seen, last_seen in vis_res.fetchall():
            if is_emp:
                continue
            name = f"{first_name or ''} {last_name or ''}".strip() or (visitor_name or "").strip()
            _add_speaker_interval(name, "Visitor", first_seen, last_seen)

        return list(speakers_by_name.values())

    async def transcribe_single_record(self, transcript_id: uuid.UUID) -> Optional[VideoTranscript]:
        """
        Runs ffmpeg audio extraction + Gemini transcription for a single VideoTranscript row.
        Intended to be executed inside the Celery worker.
        """
        stmt = select(VideoTranscript).where(VideoTranscript.id == transcript_id)
        res = await self.db.execute(stmt)
        tx = res.scalar_one_or_none()
        if not tx or tx.is_delete:
            return None

        tx.status = "processing"
        tx.error_message = None
        await self.db.commit()

        try:
            local_video_path = storage_client.get_file_path(tx.video_path)
            if not local_video_path or not os.path.exists(local_video_path):
                raise FileNotFoundError(f"Video file not found on disk: {tx.video_path}")

            detected_speakers = await self._get_session_detected_speakers(
                tenant_id=tx.tenant_id,
                session_id=tx.session_id,
                gallery_media_id=tx.gallery_media_id,
            )

            result = transcribe_video_audio_with_gemini(
                video_path=local_video_path,
                video_name=tx.video_name,
                camera_name=tx.camera_name,
                detected_speakers=detected_speakers,
            )

            # Refine recorded_at from embedded creation_time only if not explicitly set by an APA session
            if result.get("creation_time") and tx.session_id is None:
                cfg = await self.get_or_create_settings(tx.tenant_id)
                tx.recorded_at = result["creation_time"]
                tx.recording_date = to_local_date(result["creation_time"], cfg.timezone)

            tx.duration_seconds = result.get("duration_seconds")
            tx.has_audio = bool(result.get("has_audio"))
            tx.language = result.get("language")
            tx.model_used = result.get("model_used")
            tx.transcribed_at = datetime.now(timezone.utc)

            if not tx.has_audio:
                tx.status = "no_audio"
                tx.clean_transcript = None
                tx.segments = []
            elif not result.get("has_meaningful_speech"):
                tx.status = "no_meaningful_speech"
                tx.clean_transcript = None
                tx.segments = []
            else:
                tx.status = "completed"
                tx.clean_transcript = result.get("clean_transcript")
                tx.segments = result.get("segments") or []

            await self.db.commit()
            await self.db.refresh(tx)
            return tx
        except Exception as exc:
            logger.exception(f"Audio transcription failed for transcript {transcript_id}: {exc}")
            tx.status = "failed"
            tx.error_message = str(exc)
            await self.db.commit()
            await self.db.refresh(tx)
            return tx

    async def generate_daily_summary(
        self,
        tenant_id: uuid.UUID,
        target_date: date,
        generation_mode: str = "manual",
    ) -> DailyAudioSummary:
        """
        Generates (or regenerates) the whole-day audio-only summary from chronologically
        ordered clean transcripts for target_date.
        """
        cfg = await self.get_or_create_settings(tenant_id)

        tx_stmt = (
            select(VideoTranscript)
            .where(
                and_(
                    VideoTranscript.tenant_id == tenant_id,
                    VideoTranscript.recording_date == target_date,
                    VideoTranscript.is_delete == False,
                )
            )
            .order_by(VideoTranscript.recorded_at.asc(), VideoTranscript.created_at.asc())
        )
        tx_res = await self.db.execute(tx_stmt)
        all_day_tx = list(tx_res.scalars().all())
        completed_speech_tx = [
            t for t in all_day_tx
            if t.status == "completed" and (t.clean_transcript or "").strip()
        ]

        sum_stmt = select(DailyAudioSummary).where(
            and_(
                DailyAudioSummary.tenant_id == tenant_id,
                DailyAudioSummary.summary_date == target_date,
            )
        )
        sum_res = await self.db.execute(sum_stmt)
        summary = sum_res.scalar_one_or_none()
        if summary is None:
            summary = DailyAudioSummary(
                tenant_id=tenant_id,
                summary_date=target_date,
                status="processing",
                generation_mode=generation_mode,
            )
            self.db.add(summary)
        else:
            summary.is_delete = False
            summary.status = "processing"
            summary.error_message = None
            summary.generation_mode = generation_mode

        summary.video_count = len(all_day_tx)
        summary.transcribed_video_count = len(completed_speech_tx)
        await self.db.commit()
        await self.db.refresh(summary)

        if not completed_speech_tx:
            summary.status = "no_speech"
            summary.summary_markdown = (
                "No meaningful spoken conversations were detected across the transcribed videos for this day."
            )
            summary.key_topics = []
            summary.highlights = []
            summary.generated_at = datetime.now(timezone.utc)
            await self.db.commit()
            await self.db.refresh(summary)
            return summary

        entries = []
        for t in completed_speech_tx:
            detected_speakers = await self._get_session_detected_speakers(
                tenant_id=tenant_id,
                session_id=t.session_id,
                gallery_media_id=t.gallery_media_id,
            )
            entries.append({
                "day_phase": get_day_phase(t.recorded_at, cfg.timezone),
                "local_time_label": format_local_time_label(t.recorded_at, cfg.timezone),
                "camera_name": t.camera_name,
                "video_name": t.video_name,
                "clean_transcript": t.clean_transcript,
                "detected_speakers": detected_speakers,
            })

        try:
            result = await summarize_day_transcripts_with_gemini(
                summary_date_str=target_date.isoformat(),
                chronological_entries=entries,
            )
            if not result.get("has_meaningful_conversations"):
                summary.status = "no_speech"
                summary.summary_markdown = (
                    result.get("summary_markdown")
                    or "No meaningful spoken conversations remained after filtering broken fragments."
                )
                summary.key_topics = []
                summary.highlights = []
            else:
                summary.status = "completed"
                summary.summary_markdown = result.get("summary_markdown")
                summary.key_topics = result.get("key_topics") or []
                summary.highlights = result.get("highlights") or []

            summary.model_used = result.get("model_used")
            summary.generated_at = datetime.now(timezone.utc)
            await self.db.commit()
            await self.db.refresh(summary)
            return summary
        except Exception as exc:
            logger.exception(f"Daily audio summary generation failed for {tenant_id} on {target_date}: {exc}")
            summary.status = "failed"
            summary.error_message = str(exc)
            await self.db.commit()
            await self.db.refresh(summary)
            return summary
