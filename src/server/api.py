from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import numpy as np
import asyncio
from pathlib import Path

from src.pipeline.voice_agent import VoiceAgent

app = FastAPI(title="VoiceFlow AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = VoiceAgent()
logger.success("✓ Voice Agent initialized")

@app.get("/")
async def root():
    return {"message": "VoiceFlow AI Server", "status": "running"}

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "llm_type": agent.llm.__class__.__name__,
        "stt_device": agent.stt.device
    }


@app.get("/demo")
async def demo():
    return FileResponse("frontend/index.html")


@app.websocket("/ws/voice")
async def websocket_voice_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connected")
    
    try:
        while True:
            data = await websocket.receive_bytes()
            
            audio_chunk = np.frombuffer(data, dtype=np.float32)
            
            audio_chunk_16k = audio_chunk
            if len(audio_chunk_16k) != 8000:
                if len(audio_chunk_16k) < 8000:
                    audio_chunk_16k = np.pad(audio_chunk_16k, (0, 8000 - len(audio_chunk_16k)))
                else:
                    audio_chunk_16k = audio_chunk_16k[:8000]
            
            response = agent.process_audio_chunk(audio_chunk_16k)
            
            if response is not None and len(response) > 0:
                await websocket.send_json({
                    "type": "audio_response",
                    "sample_rate": agent.tts.sample_rate
                })
                
                await websocket.send_bytes(response.tobytes())
                
                if agent.conversation_history:
                    last = agent.conversation_history[-1]
                    await websocket.send_json({
                        "type": "metadata",
                        "user": last["user"],
                        "assistant": last["assistant"],
                        "latency": last["latency"]
                    })
    
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.close()

@app.post("/api/text")
async def text_to_speech(request: dict):
    text = request.get("text", "")
    
    if not text:
        return {"error": "No text provided"}
    
    try:
        audio = agent.process_text(text)
        
        return {
            "success": True,
            "audio_length": len(audio),
            "sample_rate": agent.tts.sample_rate,
            "response": agent.conversation_history[-1]["assistant"] if agent.conversation_history else ""
        }
    except Exception as e:
        logger.error(f"Text processing error: {e}")
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
