from llama_cpp import Llama
from loguru import logger
import time
from typing import Generator

class LlamaCppLLM:
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 2048,
        n_gpu_layers: int = 0,
        verbose: bool = False
    ):
        logger.info(f"Loading Llama model from {model_path}")
        start = time.time()
        
        self.model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=8,
            verbose=verbose
        )
        
        load_time = (time.time() - start) * 1000
        logger.success(f"✓ Llama loaded in {load_time:.0f}ms")
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 150,
        temperature: float = 0.7,
        stop: list = None
    ) -> str:
        start = time.time()
        
        if stop is None:
            stop = []
        
        response = self.model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
            echo=False
        )
        
        latency = (time.time() - start) * 1000
        text = response['choices'][0]['text'].strip()
        
        logger.info(f"LLM latency: {latency:.0f}ms | Tokens: {response['usage']['completion_tokens']}")
        
        return text
    
    def generate_streaming(
        self,
        prompt: str,
        max_tokens: int = 150,
        temperature: float = 0.7
    ) -> Generator[str, None, None]:
        stream = self.model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True
        )
        
        for output in stream:
            token = output['choices'][0]['text']
            yield token
    
    def format_prompt(self, user_message: str, system_prompt: str = None) -> str:
        if system_prompt is None:
            system_prompt = "You are a helpful AI assistant. Keep responsesconcise and natural."
        
        return f"""<s>[INST] <<SYS>>
{system_prompt}
<</SYS>>

{user_message} [/INST]"""