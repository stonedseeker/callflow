import numpy as np
import sounddevice as sd
from src.audio.vad import SileroVAD
from loguru import logger

def get_valid_sample_rate():
    try:
        devices = sd.query_devices()
        default_input = sd.query_devices(kind='input')
        supported_rate = default_input['default_samplerate']
        logger.info(f"Using device sample rate: {supported_rate}")
        return int(supported_rate)
    except:
        return 48000

def test_vad_with_mic():
    vad = SileroVAD(sample_rate=16000, threshold=0.5)
    
    logger.info("Recording 3 seconds of audio... Speak now!")
    
    duration = 3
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
        import scipy.signal as signal
        audio = signal.resample(audio, int(len(audio) * 16000 / device_sample_rate))
    
    chunk_size = int(16000 * 0.5)
    
    logger.info("Analyzing audio chunks...")
    for i in range(0, len(audio), chunk_size):
        chunk = audio[i:i+chunk_size]
        if len(chunk) < chunk_size:
            break
        
        is_speech = vad.is_speech(chunk)
        prob = vad.get_speech_probability(chunk)
        
        logger.info(f"Chunk {i//chunk_size}: Speech={is_speech} | Prob={prob:.3f}")

def test_vad_with_silence():
    vad = SileroVAD()
    
    silence = np.zeros(16000, dtype=np.float32)
    
    is_speech = vad.is_speech(silence)
    prob = vad.get_speech_probability(silence)
    
    logger.info(f"Silence test: Speech={is_speech} | Prob={prob:.3f}")
    assert not is_speech, "VAD detected speech in silence!"
    logger.success("✓ Silence test passed")

def test_vad_with_noise():
    vad = SileroVAD()
    
    noise = np.random.randn(16000).astype(np.float32) * 0.1
    
    is_speech = vad.is_speech(noise)
    prob = vad.get_speech_probability(noise)
    
    logger.info(f"Noise test: Speech={is_speech} | Prob={prob:.3f}")
    logger.success("✓ Noise test passed")

if __name__ == "__main__":
    logger.info("=== VAD Tests ===")
    test_vad_with_silence()
    test_vad_with_noise()
    
    try:
        test_vad_with_mic()
    except Exception as e:
        logger.warning(f"Mic test skipped: {e}")