from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
import uvicorn

from configs.base import settings
from modules.auth.routes import router as auth_router
from modules.peoplefind.routes import router as peoplefind_router
from modules.peopleanalytics.routes import router as peopleanalytics_router
from modules.employees.routes import router as employees_router
from modules.faceanalytics.routes import router as faceanalytics_router
from modules.peoplecount.routes import router as peoplecount_router
from modules.objectcount.routes import router as objectcount_router
from modules.activity.routes import router as activity_router
from modules.smokingdetect.routes import router as smokingdetect_router
from modules.gallery.routes import router as gallery_router
from application.advancedpeopleanalytics.routes import router as advancedpeopleanalytics_router
from application.audiosummary.routes import router as audiosummary_router
from application.sql_agent.routes import router as assistant_router
from modules.settings.routes import router as settings_router


from fastapi.staticfiles import StaticFiles
import os

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

from fastapi.openapi.utils import get_openapi

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        openapi_version=app.openapi_version,
        description=app.description,
        routes=app.routes,
    )
    # Patch Swagger UI file upload widget for UploadFile / List[UploadFile]
    for component in openapi_schema.get("components", {}).get("schemas", {}).values():
        for prop in component.get("properties", {}).values():
            if prop.get("type") == "array" and "items" in prop:
                items = prop["items"]
                if items.get("contentMediaType") == "application/octet-stream":
                    del items["contentMediaType"]
                    items["format"] = "binary"
            elif prop.get("contentMediaType") == "application/octet-stream":
                del prop["contentMediaType"]
                prop["format"] = "binary"
                
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

# Ensure the storage directory exists
os.makedirs("storage", exist_ok=True)

if settings.STORAGE_PROVIDER.lower() == "s3":
    from fastapi.responses import RedirectResponse
    @app.get("/storage/{path:path}")
    async def get_storage_file(path: str):
        from services.storage import storage_client
        full_path = f"storage/{path}"
        try:
            url = storage_client.get_url(full_path)
            return RedirectResponse(url=url, status_code=307)
        except Exception:
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={"message": "File not found", "status": 404, "data": None}
            )
else:
    app.mount("/storage", StaticFiles(directory="storage"), name="storage")

# Add GZip compression middleware
app.add_middleware(GZipMiddleware, minimum_size=1000)

# Add CORS middleware to support cookie exchange
if settings.BACKEND_CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[str(origin).strip("/") for origin in settings.BACKEND_CORS_ORIGINS],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# Exception Handlers to match the error response envelope in auth.md
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "message": exc.detail,
            "status": exc.status_code,
            "data": None
        }
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    error_messages = []
    for err in errors:
        loc = " -> ".join(str(l) for l in err.get("loc", []))
        msg = err.get("msg", "Validation error")
        error_messages.append(f"{loc}: {msg}")
    
    message = "; ".join(error_messages) if error_messages else "Validation Error"
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,  # Map validation issues to 400 Bad Request
        content={
            "message": message,
            "status": status.HTTP_400_BAD_REQUEST,
            "data": None
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    import traceback
    traceback.print_exc()
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "message": "Internal server error",
            "status": status.HTTP_500_INTERNAL_SERVER_ERROR,
            "data": None
        }
    )

app.include_router(auth_router, prefix=settings.API_V1_STR)
app.include_router(peoplefind_router, prefix=settings.API_V1_STR)
app.include_router(peopleanalytics_router, prefix=settings.API_V1_STR)
app.include_router(employees_router, prefix=settings.API_V1_STR)
app.include_router(faceanalytics_router, prefix=settings.API_V1_STR)
app.include_router(peoplecount_router, prefix=settings.API_V1_STR)
app.include_router(objectcount_router, prefix=settings.API_V1_STR)
app.include_router(activity_router, prefix=settings.API_V1_STR)
app.include_router(smokingdetect_router, prefix=settings.API_V1_STR)
app.include_router(gallery_router, prefix=settings.API_V1_STR)
app.include_router(advancedpeopleanalytics_router, prefix=settings.API_V1_STR)
app.include_router(audiosummary_router, prefix=settings.API_V1_STR)
app.include_router(assistant_router, prefix=settings.API_V1_STR)
app.include_router(settings_router, prefix=settings.API_V1_STR)


@app.on_event("startup")
async def startup_event():
    from database.redis import init_redis
    await init_redis()

    # Ensure database columns are up-to-date
    from database.session import engine
    from sqlalchemy import text
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text("ALTER TABLE advanced_people_analytics_sessions ADD COLUMN IF NOT EXISTS generate_video BOOLEAN DEFAULT FALSE;")
            )
            await conn.execute(
                text("ALTER TABLE advanced_people_analytics_sessions ADD COLUMN IF NOT EXISTS track_objects BOOLEAN DEFAULT TRUE;")
            )
            await conn.execute(
                text("ALTER TABLE advanced_people_analytics_sessions ADD COLUMN IF NOT EXISTS classes_to_track JSONB;")
            )
            await conn.execute(
                text("ALTER TABLE advanced_people_analytics_sessions ADD COLUMN IF NOT EXISTS detected_objects_summary JSONB;")
            )
            await conn.execute(
                text("ALTER TABLE person_timeline_events ADD COLUMN IF NOT EXISTS associated_objects JSONB;")
            )
            await conn.execute(
                text("ALTER TABLE advanced_person_occurrences ADD COLUMN IF NOT EXISTS associated_objects JSONB;")
            )
            await conn.execute(
                text("""
                    CREATE TABLE IF NOT EXISTS advanced_employee_daily_checkins (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        tenant_id UUID NOT NULL,
                        employee_id UUID NOT NULL REFERENCES employees(id) ON DELETE CASCADE,
                        checkin_date DATE NOT NULL,
                        face_photo_path VARCHAR(512) NOT NULL,
                        appearance_photo_path VARCHAR(512),
                        face_anchored BOOLEAN DEFAULT TRUE,
                        appearance_anchored BOOLEAN DEFAULT FALSE,
                        notes VARCHAR(512),
                        is_active BOOLEAN DEFAULT TRUE,
                        is_delete BOOLEAN DEFAULT FALSE,
                        created_at TIMESTAMPTZ DEFAULT NOW(),
                        update_at TIMESTAMPTZ DEFAULT NOW()
                    );
                """)
            )
            await conn.execute(
                text("""
                    CREATE TABLE IF NOT EXISTS video_transcripts (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        tenant_id UUID NOT NULL,
                        gallery_media_id UUID REFERENCES gallery_media(id) ON DELETE SET NULL,
                        session_id UUID REFERENCES advanced_people_analytics_sessions(id) ON DELETE SET NULL,
                        camera_node_id UUID REFERENCES camera_nodes(id) ON DELETE SET NULL,
                        video_name VARCHAR(255) NOT NULL,
                        video_path VARCHAR(512) NOT NULL,
                        camera_name VARCHAR(255),
                        recorded_at TIMESTAMPTZ NOT NULL,
                        recording_date DATE NOT NULL,
                        duration_seconds DOUBLE PRECISION,
                        has_audio BOOLEAN NOT NULL DEFAULT TRUE,
                        status VARCHAR(32) NOT NULL DEFAULT 'pending',
                        clean_transcript TEXT,
                        segments JSONB,
                        language VARCHAR(50),
                        model_used VARCHAR(100),
                        error_message TEXT,
                        transcribed_at TIMESTAMPTZ,
                        is_active BOOLEAN NOT NULL DEFAULT TRUE,
                        is_delete BOOLEAN NOT NULL DEFAULT FALSE,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        update_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                """)
            )
            await conn.execute(
                text("""
                    CREATE TABLE IF NOT EXISTS daily_audio_summaries (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        tenant_id UUID NOT NULL,
                        summary_date DATE NOT NULL,
                        status VARCHAR(32) NOT NULL DEFAULT 'pending',
                        summary_markdown TEXT,
                        key_topics JSONB,
                        highlights JSONB,
                        video_count INTEGER NOT NULL DEFAULT 0,
                        transcribed_video_count INTEGER NOT NULL DEFAULT 0,
                        model_used VARCHAR(100),
                        generation_mode VARCHAR(32) NOT NULL DEFAULT 'manual',
                        error_message TEXT,
                        generated_at TIMESTAMPTZ,
                        is_active BOOLEAN NOT NULL DEFAULT TRUE,
                        is_delete BOOLEAN NOT NULL DEFAULT FALSE,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        update_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        CONSTRAINT uq_daily_audio_summaries_tenant_date UNIQUE (tenant_id, summary_date)
                    );
                """)
            )
            await conn.execute(
                text("""
                    CREATE TABLE IF NOT EXISTS audio_summary_settings (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        tenant_id UUID NOT NULL UNIQUE,
                        auto_transcribe_enabled BOOLEAN NOT NULL DEFAULT TRUE,
                        auto_summary_enabled BOOLEAN NOT NULL DEFAULT FALSE,
                        timezone VARCHAR(64) NOT NULL DEFAULT 'Asia/Kolkata',
                        is_active BOOLEAN NOT NULL DEFAULT TRUE,
                        is_delete BOOLEAN NOT NULL DEFAULT FALSE,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        update_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                """)
            )
        os.makedirs(os.path.join("storage", "checkin_photos"), exist_ok=True)
    except Exception as e:

        print(f"Startup DB column sync warning: {e}")

    import asyncio
    from modules.peoplefind.service import PeopleFindService
    asyncio.create_task(PeopleFindService.migrate_existing_heic())

    from modules.gallery.service import GalleryService
    asyncio.create_task(GalleryService.migrate_existing_heic())



@app.on_event("shutdown")
async def shutdown_event():
    from database.redis import close_redis
    await close_redis()



@app.get("/")
def read_root():
    return {"message": "Welcome to Computer Vision API"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


