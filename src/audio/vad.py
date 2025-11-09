import torch
import numpy as np
from loguru import logger

class SileroVAD:
    def __init__(self, sample_rate=16000, threshold=0.5):
        self.sample_rate = sample_rate
        self.threshold = threshold
        
        logger.info("Loading Silero VAD...")
        self.model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        self.model.eval()
        
        (self.get_speech_timestamps,
         self.save_audio,
         self.read_audio,
         self.VADIterator,
         self.collect_chunks) = utils
        
        logger.success("✓ Silero VAD loaded")
    
    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        if audio_chunk.dtype == np.int16:
            audio_chunk = audio_chunk.astype(np.float32) / 32768.0
        
        audio_tensor = torch.from_numpy(audio_chunk)
        
        if audio_tensor.dim() > 1:
            audio_tensor = audio_tensor.mean(dim=1)
        
        chunk_size = 512
        
        for i in range(0, len(audio_tensor), chunk_size):
            chunk = audio_tensor[i:i+chunk_size]
            
            if len(chunk) < chunk_size:
                chunk = torch.nn.functional.pad(chunk, (0, chunk_size - len(chunk)))
            
            with torch.no_grad():
                speech_prob = self.model(chunk, self.sample_rate).item()
            
            if speech_prob > self.threshold:
                return True
        
        return False
    
    def get_speech_probability(self, audio_chunk: np.ndarray) -> float:
        if audio_chunk.dtype == np.int16:
            audio_chunk = audio_chunk.astype(np.float32) / 32768.0
        
        audio_tensor = torch.from_numpy(audio_chunk)
        
        if audio_tensor.dim() > 1:
            audio_tensor = audio_tensor.mean(dim=1)
        
        chunk_size = 512
        
        if len(audio_tensor) < chunk_size:
            audio_tensor = torch.nn.functional.pad(audio_tensor, (0, chunk_size - len(audio_tensor)))
        else:
            audio_tensor = audio_tensor[:chunk_size]
        
        with torch.no_grad():
            speech_prob = self.model(audio_tensor, self.sample_rate).item()
        
        return speech_prob