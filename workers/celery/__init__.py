import os
import sys
import logging

# Ensure project root is on sys.path so 'shared', 'modules', 'configs', 'services' are importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _apply_worker_resource_limits() -> None:
    """Optionally cap CPU threads and scheduling priority from env vars to keep the host responsive."""
    enabled = os.getenv("WORKER_LIMIT_RESOURCES", "false").strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return

    try:
        power_pct = float(os.getenv("WORKER_POWER_PERCENT", "60"))
    except ValueError:
        power_pct = 60.0
    power_pct = max(10.0, min(100.0, power_pct))

    total_cores = os.cpu_count() or 4
    allowed_threads = max(1, int(total_cores * (power_pct / 100.0)))
    thread_str = str(allowed_threads)

    for env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[env_key] = thread_str

    try:
        os.nice(10)
    except Exception:
        pass

    try:
        import torch
        if not torch.cuda.is_available():
            torch.set_num_threads(allowed_threads)
            try:
                torch.set_num_interop_threads(max(1, allowed_threads // 2))
            except Exception:
                pass
    except Exception:
        pass

    logging.getLogger(__name__).info(
        f"⚙️ [Worker Resource Limiter] ACTIVE: capped at {power_pct:.0f}% power ({allowed_threads}/{total_cores} CPU threads, nice=+10)"
    )


_apply_worker_resource_limits()

from celery import Celery
from celery.schedules import crontab
from configs.base import settings

celery_app = Celery(
    "cv_backend_workers",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone=settings.CRON_TIMEZONE or "Asia/Kolkata",
    enable_utc=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    imports=[
        "modules.peoplefind.tasks",
        "workers.tasks",
        "modules.activity.tasks",
        "modules.peopleanalytics.tasks",
        "modules.employees.tasks",
        "modules.faceanalytics.tasks",
        "modules.smokingdetect.tasks",
        "modules.objectcount.tasks",
        "application.advancedpeopleanalytics.tasks",
        "application.audiosummary.tasks",
    ],
    beat_schedule={
        "nightly-audio-transcription-10pm": {
            "task": "application.audiosummary.tasks.nightly_transcribe_all_tenants",
            "schedule": crontab(minute="*"),
        },
        "nightly-audio-summary-11pm": {
            "task": "application.audiosummary.tasks.nightly_summarize_enabled_tenants",
            "schedule": crontab(minute="*"),
        },
    },
)
