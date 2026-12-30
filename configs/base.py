from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator
import json

class Settings(BaseSettings):
    PROJECT_NAME: str = "Computer Vision API"
    API_V1_STR: str = "/api/v1"
    
    # Database Configuration
    POSTGRES_DB: str = "cv_db"
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/cv_db"
    
    # Security Configuration
    SECRET_KEY: str = "super-secret-key-for-development-only-change-in-production"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60  # 1 hour
    COOKIE_SECURE: bool = False
    COOKIE_SAMESITE: str = "lax"
    
    # CORS Configuration
    BACKEND_CORS_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "http://localhost:5173",
        "http://localhost:8000",
    ]
    
    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: str | list[str]) -> list[str]:
        if isinstance(v, str) and not v.startswith("["):
            return [i.strip() for i in v.split(",")]
        elif isinstance(v, (list, str)):
            if isinstance(v, str):
                try:
                    return json.loads(v)
                except Exception:
                    return [v]
            return v
        return v
    
    # Storage Configuration
    STORAGE_PROVIDER: str = "local"
    LOCAL_STORAGE_PATH: str = "storage"
    LOCAL_FOOTAGE_DIR: str = "storage/local_footage"
    
    # AWS S3 Settings
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    AWS_S3_BUCKET_NAME: str = ""
    AWS_S3_REGION: str = "us-east-1"
    AWS_S3_KEY_PREFIX: str = ""

    # Celery Configuration
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"

    # Redis Cache Configuration
    REDIS_URL: str = "redis://localhost:6379/1"


    # RTSP Configuration
    RTSP_RETRY_INTERVAL: int = 5  # seconds

    # YOLO Configuration
    YOLO_MODEL: str = "models/yolo26n.pt"
    YOLO_SEG_MODEL: str = "yolov8l-seg.pt"
    YOLO_IMGSZ: int = 384

    # Advanced People Analytics Configuration
    PROCESS_EVERY_FRAME: bool = False  # Set to True to analyze 100% of video frames (native FPS) without skipping
    PROCESSING_FPS: float = 7.5  # Analyzed frames per second when PROCESS_EVERY_FRAME is False (7.5 FPS optimal for 15 FPS native CCTV)
    ADVANCED_FACE_SIMILARITY_THRESHOLD: float = 0.32
    ADVANCED_REID_SIMILARITY_THRESHOLD: float = 0.72
    ADVANCED_FACE_MIN_SIZE: int = 14
    ADVANCED_FACE_MIN_DET_SCORE: float = 0.35
    ADVANCED_CROSS_CAMERA_MIN_SCORE: float = 0.65
    FEATURE_LOCK_SHOTS: int = 6  # Allow up to 6 face sampling attempts per person
    REID_MEMORY_BANK_TTL_SEC: float = 45.0  # Time window to stitch lost tracks on occlusions
    REID_MEMORY_BANK_SIMILARITY_THRESHOLD: float = 0.75
    REID_MIN_BBOX_HEIGHT: int = 100
    REID_MID_SIMILARITY_THRESHOLD: float = 0.72
    REID_MARGIN: float = 0.05
    # SQL Agent & LLM Configuration (Cloud / Local)
    LLM_PROVIDER: str = "gemini"  # options: gemini, groq, openai, ollama, openrouter
    LLM_MODEL: str = "gemini-flash-latest"  # gemini-flash-latest, gemini-2.5-flash-lite, llama-3.3-70b-versatile, gpt-4o-mini
    GEMINI_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"

    # Audio Transcription & Daily Summary Configuration (uses GEMINI_API_KEY)
    AUDIO_TRANSCRIPTION_MODEL: str = "gemini-2.5-flash"
    AUDIO_SUMMARY_MODEL: str = "gemini-2.5-flash"
    CRON_TIMEZONE: str = "Asia/Kolkata"
    
    # Ollama Local Settings (for seamless local swap)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5-coder:latest"
    
    # SQL Agent Execution Constraints
    SQL_AGENT_TIMEOUT_SECONDS: float = 10.0
    SQL_AGENT_MAX_ROWS: int = 100
    SQL_AGENT_MAX_RETRIES: int = 3
    
    # COCO Multi-Class Detection & Object Tracking Configuration
    APA_TRACKED_CLASSES: list[str] = [
        "person",
        "backpack",
        "handbag",
        "umbrella",
        "suitcase",
        "laptop",
        "mouse",
        "keyboard",
        "cell phone",
        "remote",
        "bottle",
        "cup",
        "book",
    ]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

settings = Settings()
