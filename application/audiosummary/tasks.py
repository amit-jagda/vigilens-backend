import uuid
import logging
from datetime import datetime, timezone
from typing import List

from sqlalchemy import select, and_

from workers.celery import celery_app
from workers.utils import run_async
from database.session import SessionLocal
from modules.organizations.model import Organization
from modules.users.model import User
from application.audiosummary.model import AudioSummarySettings
from application.audiosummary.service import AudioSummaryService, resolve_timezone

logger = logging.getLogger(__name__)


async def _run_transcribe_day_videos(
    tenant_id_str: str,
    target_date_str: str,
    transcript_ids: List[str],
) -> dict:
    processed = 0
    failed = 0
    async with SessionLocal() as db:
        service = AudioSummaryService(db)
        for tid_str in transcript_ids:
            try:
                tid = uuid.UUID(tid_str)
            except ValueError:
                continue
            tx = await service.transcribe_single_record(tid)
            if tx and tx.status == "failed":
                failed += 1
            elif tx:
                processed += 1

    return {
        "tenant_id": tenant_id_str,
        "date": target_date_str,
        "processed": processed,
        "failed": failed,
    }


@celery_app.task(name="application.audiosummary.tasks.transcribe_day_videos_task")
def transcribe_day_videos_task(
    tenant_id_str: str,
    target_date_str: str,
    transcript_ids: List[str],
) -> dict:
    """
    Chronologically processes pending VideoTranscript rows for a single day.
    """
    return run_async(_run_transcribe_day_videos(tenant_id_str, target_date_str, transcript_ids))


async def _run_nightly_transcribe_all_tenants() -> dict:
    total_queued = 0
    tenants_processed = 0

    async with SessionLocal() as db:
        tenant_ids = set()

        org_res = await db.execute(select(Organization.id).where(Organization.is_delete == False))
        tenant_ids.update(row[0] for row in org_res.fetchall() if row[0])

        user_res = await db.execute(
            select(User.tenant_id).where(User.tenant_id.isnot(None), User.is_delete == False).distinct()
        )
        tenant_ids.update(row[0] for row in user_res.fetchall() if row[0])

        cfg_res = await db.execute(
            select(AudioSummarySettings.tenant_id).where(AudioSummarySettings.is_delete == False).distinct()
        )
        tenant_ids.update(row[0] for row in cfg_res.fetchall() if row[0])

        service = AudioSummaryService(db)

        for tenant_id in sorted(tenant_ids, key=str):
            cfg = await service.get_or_create_settings(tenant_id)
            if not cfg.auto_transcribe_enabled:
                continue

            tz = resolve_timezone(cfg.timezone)
            now_local = datetime.now(timezone.utc).astimezone(tz)
            if now_local.strftime("%H:%M") != (cfg.transcribe_time or "22:00"):
                continue

            today_local = now_local.date()
            queued_ids = await service.prepare_day_transcription_records(
                tenant_id=tenant_id,
                target_date=today_local,
                force_retranscribe=False,
            )
            if queued_ids:
                tenants_processed += 1
                total_queued += len(queued_ids)
                for tid in queued_ids:
                    await service.transcribe_single_record(tid)

    return {"tenants_processed": tenants_processed, "videos_transcribed": total_queued}


@celery_app.task(name="application.audiosummary.tasks.nightly_transcribe_all_tenants")
def nightly_transcribe_all_tenants() -> dict:
    """
    10:00 PM cron job: transcribes all untranscribed videos uploaded today for each tenant
    in chronological timestamp order.
    """
    logger.info("Running 10:00 PM nightly audio transcription job...")
    return run_async(_run_nightly_transcribe_all_tenants())


async def _run_nightly_summarize_enabled_tenants() -> dict:
    summarized = 0
    async with SessionLocal() as db:
        stmt = select(AudioSummarySettings).where(
            and_(
                AudioSummarySettings.auto_summary_enabled == True,
                AudioSummarySettings.is_delete == False,
            )
        )
        res = await db.execute(stmt)
        enabled_settings = list(res.scalars().all())
        service = AudioSummaryService(db)

        for cfg in enabled_settings:
            tz = resolve_timezone(cfg.timezone)
            now_local = datetime.now(timezone.utc).astimezone(tz)
            if now_local.strftime("%H:%M") != (cfg.summary_time or "23:00"):
                continue

            today_local = now_local.date()
            await service.generate_daily_summary(
                tenant_id=cfg.tenant_id,
                target_date=today_local,
                generation_mode="cron",
            )
            summarized += 1

    return {"tenants_summarized": summarized}


@celery_app.task(name="application.audiosummary.tasks.nightly_summarize_enabled_tenants")
def nightly_summarize_enabled_tenants() -> dict:
    """
    11:00 PM cron job: generates daily audio-only summaries for tenants that enabled auto-summary.
    """
    logger.info("Running 11:00 PM nightly daily audio summary job...")
    return run_async(_run_nightly_summarize_enabled_tenants())
