from src.models.tts import PiperTTS
from src.config import settings
from loguru import logger
import sounddevice as sd
import time
import scipy.signal as signal
import numpy as np

def resample_audio(audio, orig_sr, target_sr):
    if orig_sr == target_sr:
        return audio
    
    num_samples = int(len(audio) * target_sr / orig_sr)
    return signal.resample(audio, num_samples).astype(np.int16)

def get_valid_output_sample_rate():
    try:
        default_output = sd.query_devices(kind='output')
        return int(default_output['default_samplerate'])
    except:
        return 48000

def test_tts_basic():
    tts = PiperTTS(voice=settings.PIPER_VOICE)
    
    text = "Hello, this is a test of the text to speech system."
    
    logger.info(f"Synthesizing: {text}")
    
    start = time.time()
    audio = tts.synthesize(text)
    latency = (time.time() - start) * 1000
    
    logger.success(f"Audio generated: {len(audio)} samples")
    logger.info(f"Latency: {latency:.0f}ms")
    
    if latency > settings.MAX_TTS_LATENCY_MS:
        logger.warning(f"⚠️  Latency exceeded target ({settings.MAX_TTS_LATENCY_MS}ms)")
    else:
        logger.success(f"✓ Latency within target")
    
    if len(audio) > 0:
        logger.info("Playing audio...")
        device_sr = get_valid_output_sample_rate()
        
        if tts.sample_rate != device_sr:
            import numpy as np
            audio = resample_audio(audio, tts.sample_rate, device_sr)
        
        audio_float = audio.astype(np.float32) / 32768.0
        sd.play(audio_float, device_sr)
        sd.wait()

def test_tts_streaming():
    tts = PiperTTS(voice=settings.PIPER_VOICE)
    
    text = "This is sentence one. This is sentence two. This is sentence three."
    
    logger.info("Streaming synthesis:")
    
    device_sr = get_valid_output_sample_rate()
    
    for i, audio_chunk in enumerate(tts.synthesize_streaming(text)):
        if len(audio_chunk) > 0:
            logger.info(f"Playing chunk {i+1}")
            
            if tts.sample_rate != device_sr:
                import numpy as np
                audio_chunk = resample_audio(audio_chunk, tts.sample_rate, device_sr)
            
            audio_float = audio_chunk.astype(np.float32) / 32768.0
            sd.play(audio_float, device_sr)
            sd.wait()

def test_tts_latency_benchmark():
    tts = PiperTTS(voice=settings.PIPER_VOICE)
    
    texts = [
        "Hello world.",
        "How are you doing today?",
        "This is a test of the speech synthesis system.",
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence is transforming our world."
    ]
    
    logger.info("Latency benchmark (10 iterations)")
    
    latencies = []
    
    for i in range(10):
        text = texts[i % len(texts)]
        
        start = time.time()
        audio = tts.synthesize(text)
        latency = (time.time() - start) * 1000
        latencies.append(latency)
        
        logger.info(f"Run {i+1}: {latency:.0f}ms | Text: {text[:30]}...")
    
    import numpy as np
    avg_latency = np.mean(latencies)
    p50_latency = np.percentile(latencies, 50)
    p95_latency = np.percentile(latencies, 95)
    
    logger.info(f"Average: {avg_latency:.0f}ms")
    logger.info(f"P50: {p50_latency:.0f}ms")
    logger.info(f"P95: {p95_latency:.0f}ms")

if __name__ == "__main__":
    logger.info("=== TTS Tests ===")
    test_tts_basic()
    test_tts_streaming()
    test_tts_latency_benchmark()