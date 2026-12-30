import uuid
import datetime
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from database.session import get_db
from shared.schemas.response import StandardResponse
from shared.dependencies.auth import require_admin, require_viewer
from modules.users.model import User
from application.audiosummary.service import AudioSummaryService
from application.audiosummary.schema import (
    AudioSummarySettingsResponse,
    AudioSummarySettingsUpdate,
    DailyAudioSummaryResponse,
    DayDetailResponse,
    DayListItem,
    ForceTranscribeRequest,
    ForceTranscribeResponse,
    GenerateSummaryRequest,
)
from application.audiosummary.tasks import transcribe_day_videos_task

router = APIRouter(prefix="/audio-summaries", tags=["Daily Audio Transcripts & Summaries"])


def verify_tenant(user: User) -> uuid.UUID:
    if not user.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The active user account is not associated with any tenant namespace.",
        )
    return user.tenant_id


@router.get(
    "/days",
    response_model=StandardResponse[List[DayListItem]],
    status_code=status.HTTP_200_OK,
)
async def list_audio_days(
    current_user: User = Depends(require_viewer),
    db: AsyncSession = Depends(get_db),
):
    tenant_id = verify_tenant(current_user)
    service = AudioSummaryService(db)
    days = await service.list_days(tenant_id)
    return StandardResponse(
        message=f"Found {len(days)} day(s) with uploaded video footage or audio summaries.",
        status=status.HTTP_200_OK,
        data=days,
    )


@router.get(
    "/days/{target_date}",
    response_model=StandardResponse[DayDetailResponse],
    status_code=status.HTTP_200_OK,
)
async def get_day_audio_detail(
    target_date: datetime.date,
    current_user: User = Depends(require_viewer),
    db: AsyncSession = Depends(get_db),
):
    tenant_id = verify_tenant(current_user)
    service = AudioSummaryService(db)
    detail = await service.get_day_detail(tenant_id, target_date)
    return StandardResponse(
        message=f"Loaded audio transcripts and summary for {target_date.isoformat()}.",
        status=status.HTTP_200_OK,
        data=detail,
    )


@router.post(
    "/days/{target_date}/transcribe",
    response_model=StandardResponse[ForceTranscribeResponse],
    status_code=status.HTTP_202_ACCEPTED,
)
async def force_transcribe_day(
    target_date: datetime.date,
    payload: ForceTranscribeRequest = ForceTranscribeRequest(),
    current_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    tenant_id = verify_tenant(current_user)
    service = AudioSummaryService(db)
    queued_ids = await service.prepare_day_transcription_records(
        tenant_id=tenant_id,
        target_date=target_date,
        force_retranscribe=payload.force_retranscribe,
    )

    if not queued_ids:
        return StandardResponse(
            message=f"No pending videos found to transcribe for {target_date.isoformat()}.",
            status=status.HTTP_202_ACCEPTED,
            data=ForceTranscribeResponse(
                date=target_date,
                queued_count=0,
                task_id=None,
                message="All uploaded videos for this date are already transcribed.",
            ),
        )

    async_result = transcribe_day_videos_task.delay(
        str(tenant_id),
        target_date.isoformat(),
        [str(tid) for tid in queued_ids],
    )

    return StandardResponse(
        message=f"Queued {len(queued_ids)} video(s) for chronological audio transcription on {target_date.isoformat()}.",
        status=status.HTTP_202_ACCEPTED,
        data=ForceTranscribeResponse(
            date=target_date,
            queued_count=len(queued_ids),
            task_id=async_result.id,
            message=f"Queued {len(queued_ids)} video(s) for audio transcription.",
        ),
    )


@router.post(
    "/days/{target_date}/summarize",
    response_model=StandardResponse[DailyAudioSummaryResponse],
    status_code=status.HTTP_200_OK,
)
async def generate_day_audio_summary(
    target_date: datetime.date,
    payload: GenerateSummaryRequest = GenerateSummaryRequest(),
    current_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    tenant_id = verify_tenant(current_user)
    service = AudioSummaryService(db)
    summary = await service.generate_daily_summary(
        tenant_id=tenant_id,
        target_date=target_date,
        generation_mode="manual",
    )
    return StandardResponse(
        message=f"Daily audio summary generated for {target_date.isoformat()}.",
        status=status.HTTP_200_OK,
        data=DailyAudioSummaryResponse.model_validate(summary),
    )


@router.get(
    "/settings",
    response_model=StandardResponse[AudioSummarySettingsResponse],
    status_code=status.HTTP_200_OK,
)
async def get_audio_summary_settings(
    current_user: User = Depends(require_viewer),
    db: AsyncSession = Depends(get_db),
):
    tenant_id = verify_tenant(current_user)
    service = AudioSummaryService(db)
    cfg = await service.get_or_create_settings(tenant_id)
    return StandardResponse(
        message="Loaded daily audio summary schedule settings.",
        status=status.HTTP_200_OK,
        data=AudioSummarySettingsResponse.model_validate(cfg),
    )


@router.put(
    "/settings",
    response_model=StandardResponse[AudioSummarySettingsResponse],
    status_code=status.HTTP_200_OK,
)
async def update_audio_summary_settings(
    payload: AudioSummarySettingsUpdate,
    current_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    tenant_id = verify_tenant(current_user)
    service = AudioSummaryService(db)
    cfg = await service.update_settings(tenant_id, payload)
    return StandardResponse(
        message="Updated daily audio summary schedule settings.",
        status=status.HTTP_200_OK,
        data=AudioSummarySettingsResponse.model_validate(cfg),
    )
