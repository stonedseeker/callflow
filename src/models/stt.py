from faster_whisper import WhisperModel
from loguru import logger
import time
from typing import Generator
import numpy as np

class FasterWhisperSTT:
    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8"
    ):
        self.model_size = model_size
        self.device = device
        
        logger.info(f"Loading Whisper model: {model_size} on {device}")
        start = time.time()
        
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type
        )
        
        load_time = (time.time() - start) * 1000
        logger.success(f"✓ Whisper loaded in {load_time:.0f}ms")
    
    def transcribe(self, audio: np.ndarray) -> str:
        start = time.time()
        
        segments, info = self.model.transcribe(
            audio,
            beam_size=1,
            language="en",
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500)
        )
        
        text = " ".join([segment.text for segment in segments])
        
        latency = (time.time() - start) * 1000
        logger.info(f"STT latency: {latency:.0f}ms | Text: {text}")
        
        return text.strip()
    
    def transcribe_streaming(self, audio: np.ndarray) -> Generator[str, None, None]:
        segments, _ = self.model.transcribe(
            audio,
            beam_size=1,
            language="en",
            word_timestamps=True
        )
        
        for segment in segments:
            for word in segment.words:
                yield word.word