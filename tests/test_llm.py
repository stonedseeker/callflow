from src.models.llm import LlamaCppLLM
from src.config import settings
from loguru import logger
import time
import numpy as np

def test_llm_basic_generation():
    llm = LlamaCppLLM(
        model_path=str(settings.LLAMA_MODEL_PATH),
        n_gpu_layers=35
    )
    
    user_message = "What is the capital of France?"
    prompt = llm.format_prompt(user_message)
    
    logger.info(f"User: {user_message}")
    
    start = time.time()
    response = llm.generate(prompt, max_tokens=50)
    latency = (time.time() - start) * 1000
    
    logger.success(f"Assistant: {response}")
    logger.info(f"Latency: {latency:.0f}ms")
    
    if latency > settings.MAX_LLM_LATENCY_MS:
        logger.warning(f"⚠️  Latency exceeded target ({settings.MAX_LLM_LATENCY_MS}ms)")
    else:
        logger.success(f"✓ Latency within target")

def test_llm_streaming():
    llm = LlamaCppLLM(
        model_path=str(settings.LLAMA_MODEL_PATH),
        n_gpu_layers=35
    )
    
    user_message = "Tell me a short joke."
    prompt = llm.format_prompt(user_message)
    
    logger.info(f"User: {user_message}")
    logger.info("Assistant (streaming): ", end='')
    
    start = time.time()
    for token in llm.generate_streaming(prompt, max_tokens=100):
        print(token, end='', flush=True)
    print()
    
    latency = (time.time() - start) * 1000
    logger.info(f"Total latency: {latency:.0f}ms")

def test_llm_conversation_style():
    llm = LlamaCppLLM(
        model_path=str(settings.LLAMA_MODEL_PATH),
        n_gpu_layers=35
    )
    
    questions = [
        "Hi, how are you?",
        "What's the weather like?",
        "Tell me a fun fact.",
    ]
    
    for question in questions:
        prompt = llm.format_prompt(question)
        logger.info(f"\nUser: {question}")
        
        response = llm.generate(prompt, max_tokens=80, temperature=0.8)
        logger.success(f"Assistant: {response}")

def test_llm_latency_benchmark():
    llm = LlamaCppLLM(
        model_path=str(settings.LLAMA_MODEL_PATH),
        n_gpu_layers=35
    )
    
    logger.info("Latency benchmark (10 iterations)")
    
    latencies = []
    prompts = [
        "What is AI?",
        "Explain quantum computing.",
        "What's the meaning of life?",
        "How does the internet work?",
        "What is machine learning?"
    ]
    
    for i in range(10):
        question = prompts[i % len(prompts)]
        prompt = llm.format_prompt(question)
        
        start = time.time()
        _ = llm.generate(prompt, max_tokens=50)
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
    logger.info("=== LLM Tests ===")
    test_llm_basic_generation()
    test_llm_streaming()
    test_llm_conversation_style()
    test_llm_latency_benchmark()