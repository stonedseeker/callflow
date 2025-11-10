import numpy as np
from loguru import logger
import time
from typing import Optional, Union

from src.audio.vad import SileroVAD
from src.models.stt import FasterWhisperSTT
from src.models.llm import LlamaCppLLM
from src.models.llm_api import OpenAICompatibleLLM
from src.models.tts import PiperTTS
from src.config import settings

class VoiceAgent:
    def __init__(
        self,
        vad: Optional[SileroVAD] = None,
        stt: Optional[FasterWhisperSTT] = None,
        llm: Optional[Union[LlamaCppLLM, OpenAICompatibleLLM]] = None,
        tts: Optional[PiperTTS] = None
    ):
        logger.info("Initializing Voice Agent...")

        self.vad = vad or SileroVAD()
        self.stt = stt or FasterWhisperSTT(
            model_size=settings.WHISPER_MODEL,
            device="cuda",
            compute_type="float16"
        )

        # Choose LLM based on configuration
        if llm is None:
            if settings.LLM_TYPE == "api":
                if not settings.LLM_API_KEY:
                    raise ValueError("LLM_API_KEY must be set when LLM_TYPE='api'")
                self.llm = OpenAICompatibleLLM(
                    api_key=settings.LLM_API_KEY,
                    model=settings.LLM_API_MODEL,
                    base_url=settings.LLM_API_BASE_URL
                )
            else:  # local
                self.llm = LlamaCppLLM(
                    model_path=str(settings.LLAMA_MODEL_PATH),
                    n_gpu_layers=settings.LLM_N_GPU_LAYERS
                )
        else:
            self.llm = llm

        self.tts = tts or PiperTTS(voice=settings.PIPER_VOICE)

        self.audio_buffer = []
        self.is_speaking = False
        self.conversation_history = []

        logger.success("✓ Voice Agent ready")
    
    def process_audio_chunk(self, audio_chunk: np.ndarray) -> Optional[np.ndarray]:
        if self.is_speaking:
            return None
        
        has_speech = self.vad.is_speech(audio_chunk)
        
        if has_speech:
            self.audio_buffer.append(audio_chunk)
        elif len(self.audio_buffer) > 0:
            full_audio = np.concatenate(self.audio_buffer)
            self.audio_buffer = []
            
            return self._process_speech(full_audio)
        
        return None
    
    def _process_speech(self, audio: np.ndarray) -> np.ndarray:
        pipeline_start = time.time()
        
        start = time.time()
        text = self.stt.transcribe(audio)
        stt_latency = (time.time() - start) * 1000
        
        if not text.strip():
            return np.array([], dtype=np.int16)
        
        logger.info(f"User: {text}")
        
        start = time.time()
        system_prompt = "You are a helpful AI assistant. Keep responses under 2 sentences and very concise."
        prompt = self.llm.format_prompt(text, system_prompt)
        response = self.llm.generate(prompt, max_tokens=40, temperature=0.7, stop=[])
        llm_latency = (time.time() - start) * 1000
        
        logger.info(f"Assistant: {response}")
        
        start = time.time()
        audio_response = self.tts.synthesize(response)
        tts_latency = (time.time() - start) * 1000
        
        total_latency = (time.time() - pipeline_start) * 1000
        
        logger.info(f"Pipeline latency: STT={stt_latency:.0f}ms | LLM={llm_latency:.0f}ms | TTS={tts_latency:.0f}ms | Total={total_latency:.0f}ms")
        
        self.conversation_history.append({
            "user": text,
            "assistant": response,
            "latency": {
                "stt": stt_latency,
                "llm": llm_latency,
                "tts": tts_latency,
                "total": total_latency
            }
        })
        
        return audio_response
    
    def handle_barge_in(self):
        self.is_speaking = False
        self.audio_buffer = []
        logger.info("Barge-in detected - stopping playback")
    
    def process_text(self, text: str) -> np.ndarray:
        logger.info(f"Processing text: {text}")
        
        system_prompt = "You are a helpful AI assistant. Keep responses under 2 sentences and very concise."
        prompt = self.llm.format_prompt(text, system_prompt)
        response = self.llm.generate(prompt, max_tokens=40, temperature=0.7, stop=[])
        
        logger.info(f"Response: {response}")
        
        audio_response = self.tts.synthesize(response)
        
        return audio_response