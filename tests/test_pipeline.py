from src.pipeline.voice_agent import VoiceAgent
from loguru import logger
import numpy as np
import sounddevice as sd
import time
import scipy.signal as signal

logger.info("Initializing shared VoiceAgent for all tests...")
shared_agent = VoiceAgent()
logger.info("✓ Shared agent ready")

def get_valid_sample_rate():
    try:
        default_input = sd.query_devices(kind='input')
        return int(default_input['default_samplerate'])
    except:
        return 48000

def get_valid_output_sample_rate():
    try:
        default_output = sd.query_devices(kind='output')
        return int(default_output['default_samplerate'])
    except:
        return 48000

def test_full_pipeline_text():
    agent = shared_agent
    
    text = "Hello, how are you?"
    
    logger.info(f"Testing with text: {text}")
    
    audio_response = agent.process_text(text)
    
    if len(audio_response) > 0:
        logger.success("Got audio response")
        
        output_sr = get_valid_output_sample_rate()
        
        if agent.tts.sample_rate != output_sr:
            audio_response = signal.resample(
                audio_response,
                int(len(audio_response) * output_sr / agent.tts.sample_rate)
            ).astype(np.int16)
        
        audio_float = audio_response.astype(np.float32) / 32768.0
        sd.play(audio_float, output_sr)
        sd.wait()

def test_full_pipeline_voice():
    agent = shared_agent
    
    logger.info("Recording 5 seconds... Say something!")
    
    duration = 5
    device_sr = get_valid_sample_rate()
    
    audio = sd.rec(
        int(duration * device_sr),
        samplerate=device_sr,
        channels=1,
        dtype='float32'
    )
    sd.wait()
    
    audio = audio.flatten()
    
    if device_sr != 16000:
        audio = signal.resample(audio, int(len(audio) * 16000 / device_sr))
    
    chunk_size = 8000
    
    for i in range(0, len(audio), chunk_size):
        chunk = audio[i:i+chunk_size]
        
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        
        response = agent.process_audio_chunk(chunk)
        
        if response is not None and len(response) > 0:
            logger.success("Got voice response, playing...")
            
            output_sr = get_valid_output_sample_rate()
            
            if agent.tts.sample_rate != output_sr:
                response = signal.resample(
                    response,
                    int(len(response) * output_sr / agent.tts.sample_rate)
                ).astype(np.int16)
            
            audio_float = response.astype(np.float32) / 32768.0
            sd.play(audio_float, output_sr)
            sd.wait()
            break

def test_latency_breakdown():
    agent = shared_agent
    
    text = "What is AI?"
    
    logger.info(f"Testing latency with: {text}")
    
    agent.process_text(text)
    
    if agent.conversation_history:
        last = agent.conversation_history[-1]
        logger.info(f"Latency breakdown:")
        logger.info(f"  STT: {last['latency']['stt']:.0f}ms")
        logger.info(f"  LLM: {last['latency']['llm']:.0f}ms")
        logger.info(f"  TTS: {last['latency']['tts']:.0f}ms")
        logger.info(f"  Total: {last['latency']['total']:.0f}ms")

if __name__ == "__main__":
    logger.info("=== Pipeline Tests ===")
    test_full_pipeline_text()
    test_latency_breakdown()
    
    try:
        test_full_pipeline_voice()
    except Exception as e:
        logger.warning(f"Voice test skipped: {e}")