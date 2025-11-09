import numpy as np
from loguru import logger
import time
from pathlib import Path

try:
    from piper.voice import PiperVoice
except ImportError:
    logger.error("piper-tts library not found. Run: pip install piper-tts")
    raise RuntimeError("piper-tts library not found. Run: pip install piper-tts")

class PiperTTS:
    def __init__(self, voice: str = "en_US-lessac-medium"):
        self.voice = voice
        logger.info(f"Initializing Piper TTS with voice: {voice}")
        
        self.voice_dir = Path.home() / ".local" / "share" / "piper" / "voices"
        self.voice_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_path = self.voice_dir / f"{self.voice}.onnx"
        self.config_path = self.voice_dir / f"{self.voice}.onnx.json"
        
        if not self.model_path.exists() or not self.config_path.exists():
            logger.error(f"Voice files not found in {self.voice_dir}")
            logger.error(f"Missing: {self.model_path.name} or {self.config_path.name}")
            raise FileNotFoundError(
                f"Could not find model at {self.model_path}. "
                "Please download the .onnx and .onnx.json files for your voice."
            )
        
        logger.info(f"Loading voice from: {self.model_path}")
        self.model = PiperVoice.load(str(self.model_path), str(self.config_path))
        self.sample_rate = self.model.config.sample_rate
        
        logger.success("✓ Piper TTS ready")
    
    def synthesize(self, text: str) -> np.ndarray:
        if not text.strip():
            return np.array([], dtype=np.int16)
        
        start = time.time()
        
        audio_chunks = []
        
        for audio_chunk in self.model.synthesize(text):
            audio_chunks.append(audio_chunk.audio_int16_array)
        
        if not audio_chunks:
            return np.array([], dtype=np.int16)
        
        audio = np.concatenate(audio_chunks)
        
        latency = (time.time() - start) * 1000
        logger.info(f"TTS latency: {latency:.0f}ms | Length: {len(audio)/self.sample_rate:.2f}s")
        
        return audio
    
    def synthesize_streaming(self, text: str):
        sentences = text.split('.')
        
        for sentence in sentences:
            if sentence.strip():
                yield self.synthesize(sentence.strip() + '.')