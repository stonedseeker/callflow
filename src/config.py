from pydantic_settings import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    # Paths
    MODEL_DIR: Path = Path("./models")
    WHISPER_MODEL: str = "base.en"
    LLAMA_MODEL_PATH: Path = MODEL_DIR / "llama" / "llama-2-7b-chat.Q4_K_M.gguf"
    PIPER_VOICE: str = "en_US-lessac-medium"
    
    # Device
    DEVICE: str = "cuda"
    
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