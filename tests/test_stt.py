import numpy as np
import sounddevice as sd
from src.models.stt import FasterWhisperSTT
from src.config import settings
from loguru import logger
import time
import scipy.signal as signal

def get_valid_sample_rate():
    try:
        devices = sd.query_devices()
        default_input = sd.query_devices(kind='input')
        supported_rate = default_input['default_samplerate']
        return int(supported_rate)
    except:
        return 48000

def test_stt_with_recording():
    stt = FasterWhisperSTT(
        model_size=settings.WHISPER_MODEL,
        device=settings.DEVICE
    )
    
    logger.info("Recording 5 seconds... Say something!")
    
    duration = 5
    device_sample_rate = get_valid_sample_rate()
    
    audio = sd.rec(
        int(duration * device_sample_rate),
        samplerate=device_sample_rate,
        channels=1,
        dtype='float32'
    )
    sd.wait()
    
    audio = audio.flatten()
    
    if device_sample_rate != 16000:
        audio = signal.resample(audio, int(len(audio) * 16000 / device_sample_rate))
    
    logger.info("Transcribing...")
    start = time.time()
    text = stt.transcribe(audio)
    latency = (time.time() - start) * 1000
    
    logger.success(f"Transcription: '{text}'")
    logger.info(f"Total latency: {latency:.0f}ms")
    
    if latency > settings.MAX_STT_LATENCY_MS:
        logger.warning(f"⚠️  Latency exceeded target ({settings.MAX_STT_LATENCY_MS}ms)")
    else:
        logger.success(f"✓ Latency within target")

def test_stt_streaming():
    stt = FasterWhisperSTT(
        model_size=settings.WHISPER_MODEL,
        device=settings.DEVICE
    )
    
    logger.info("Recording 5 seconds for streaming test...")
    
    duration = 5
    device_sample_rate = get_valid_sample_rate()
    
    audio = sd.rec(
        int(duration * device_sample_rate),
        samplerate=device_sample_rate,
        channels=1,
        dtype='float32'
    )
    sd.wait()
    
    audio = audio.flatten()
    
    if device_sample_rate != 16000:
        audio = signal.resample(audio, int(len(audio) * 16000 / device_sample_rate))
    
    logger.info("Streaming transcription:")
    for word in stt.transcribe_streaming(audio):
        print(word, end=' ', flush=True)
    print()

def test_stt_latency_benchmark():
    stt = FasterWhisperSTT(
        model_size=settings.WHISPER_MODEL,
        device=settings.DEVICE
    )
    
    logger.info("Latency benchmark (10 iterations)")
    
    latencies = []
    
    for i in range(10):
        audio = np.random.randn(16000 * 2).astype(np.float32) * 0.1
        
        start = time.time()
        _ = stt.transcribe(audio)
        latency = (time.time() - start) * 1000
        latencies.append(latency)
        
        logger.info(f"Run {i+1}: {latency:.0f}ms")
    
    avg_latency = np.mean(latencies)
    p50_latency = np.percentile(latencies, 50)
    p95_latency = np.percentile(latencies, 95)
    
    logger.info(f"Average: {avg_latency:.0f}ms")
    logger.info(f"P50: {p50_latency:.0f}ms")
    logger.info(f"P95: {p95_latency:.0f}ms")

if __name__ == "__main__":
    logger.info("=== STT Tests ===")
    try:
        test_stt_with_recording()
    except Exception as e:
        logger.warning(f"Recording test skipped: {e}")
    
    try:
        test_stt_streaming()
    except Exception as e:
        logger.warning(f"Streaming test skipped: {e}")
    
    test_stt_latency_benchmark()