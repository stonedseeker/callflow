from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Optional

class Settings(BaseSettings):
    # Paths
    MODEL_DIR: Path = Path("./models")
    WHISPER_MODEL: str = "base.en"
    LLAMA_MODEL_PATH: Path = MODEL_DIR / "llama" / "llama-2-7b-chat.Q4_K_M.gguf"
    PIPER_VOICE: str = "en_US-lessac-medium"

    # Device
    DEVICE: str = "cuda"

    # LLM Configuration
    LLM_TYPE: str = "api"  # "local" or "api"

    # API LLM settings (Groq, OpenAI, Together, etc.)
    LLM_API_KEY: Optional[str] = None
    LLM_API_BASE_URL: Optional[str] = None  # e.g., "https://api.groq.com/openai/v1"
    LLM_API_MODEL: str = "llama-3.3-70b-versatile"  # Groq's fastest model

    # Local LLM settings
    LLM_N_GPU_LAYERS: int = 0

    # Audio settings
    SAMPLE_RATE: int = 16000
    CHUNK_DURATION_MS: int = 500  # VAD chunk size

    # Latency targets
    MAX_STT_LATENCY_MS: int = 400
    MAX_LLM_LATENCY_MS: int = 300
    MAX_TTS_LATENCY_MS: int = 200

    # Logging
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"

settings = Settings()