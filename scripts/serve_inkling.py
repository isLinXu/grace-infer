#!/usr/bin/env python3
"""
Inkling-2-Mini OpenAI-Compatible Server
========================================
Transformers-native inference server for Inkling-2-Mini (26.4B params, MoE NVFP4).
Exposes /v1/chat/completions and /v1/completions endpoints.

Usage:
  python serve_inkling.py --model /home/linxu/Models/Inkling-2-Mini --port 8000

Notes:
  - FlashAttention-2 / causal_conv1d not available → fallback to PyTorch eager
  - torch.compile may improve throughput by ~2x
  - Loop/MTP/MoE all run via PyTorch reference kernels
"""
import os
import sys
import json
import time
import uuid
import argparse
import threading
from typing import Optional

# ── GPU / CUDA ──────────────────────────────────────────────────────────────
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import torch
import torch.nn.functional as F

# ── FastAPI ─────────────────────────────────────────────────────────────────
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    import uvicorn
except ImportError:
    print("Installing FastAPI + uvicorn...")
    os.system(f"{sys.executable} -m pip install fastapi uvicorn httpx --quiet")
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    import uvicorn

# ── Model state (global, loaded once) ───────────────────────────────────────
MODEL = None
TOKENIZER = None
DEVICE = "cuda"
MAX_MODEL_LEN = 4096
MODEL_LOCK = threading.Lock()  # serialize generates


def load_model(model_path: str, max_model_len: int, dtype_str: str = "bfloat16"):
    """Load Inkling-2-Mini model into GPU"""
    global MODEL, TOKENIZER, DEVICE, MAX_MODEL_LEN
    MAX_MODEL_LEN = max_model_len

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_str]

    print(f"Loading tokenizer from {model_path}...", flush=True)
    TOKENIZER = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    print(f"Loading model (dtype={dtype_str})...", flush=True)
    t0 = time.time()
    MODEL = Inkling2LoopForConditionalGeneration.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    MODEL.cuda()
    MODEL.eval()

    load_time = time.time() - t0
    total = sum(p.numel() for p in MODEL.parameters())
    print(f"✅ Loaded in {load_time:.1f}s | {total:,} params | dtype={dtype}", flush=True)


def generate(prompt: str, max_tokens: int, temperature: float = 0.7,
             top_p: float = 0.9, stream: bool = False):
    """Run one generation. Returns (text, stats_dict)"""
    with MODEL_LOCK:
        inputs = TOKENIZER(prompt, return_tensors="pt")
        input_len = inputs["input_ids"].shape[1]
        inputs = {k: v.cuda() for k, v in inputs.items()}

        do_sample = temperature > 0 and len(set((temperature, top_p))) > 1

        t_load_start = time.time()
        with torch.no_grad():
            outputs = MODEL.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p if top_p < 1.0 else None,
                do_sample=do_sample,
                pad_token_id=TOKENIZER.eos_token_id,
            )
        total_time = time.time() - t_load_start

    new_tokens = outputs.shape[1] - input_len
    text = TOKENIZER.decode(
        outputs[0][input_len:], skip_special_tokens=True
    )

    # rough first-token latency (no stream, approximate)
    tokens_per_sec = new_tokens / total_time if total_time > 0 else 0

    stats = {
        "prompt_tokens": input_len,
        "completion_tokens": new_tokens,
        "total_tokens": input_len + new_tokens,
        "total_time_s": round(total_time, 2),
        "tokens_per_sec": round(tokens_per_sec, 1),
    }
    return text, stats


# ── FastAPI app ─────────────────────────────────────────────────────────────
app = FastAPI(title="Inkling-2-Mini Server")


@app.get("/health")
async def health():
    return JSONResponse({
        "status": "ok",
        "model_loaded": MODEL is not None,
        "device": DEVICE,
        "max_model_len": MAX_MODEL_LEN,
    })


@app.get("/v1/models")
async def list_models():
    return JSONResponse({
        "object": "list",
        "data": [{
            "id": "Inkling-2-Mini",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "local",
        }]
    })


@app.post("/v1/chat/completions")
async def chat_completions(request: dict):
    """OpenAI-compatible chat completions endpoint"""
    if MODEL is None:
        raise HTTPException(500, "Model not loaded")

    messages = request.get("messages", [])
    max_tokens = request.get("max_tokens", 512)
    temperature = request.get("temperature", 0.7)
    top_p = request.get("top_p", 0.9)

    # Apply chat template
    try:
        prompt = TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception as e:
        raise HTTPException(400, f"Failed to apply chat template: {e}")

    text, stats = generate(prompt, max_tokens, temperature, top_p)

    return JSONResponse({
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "Inkling-2-Mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": stats["prompt_tokens"],
            "completion_tokens": stats["completion_tokens"],
            "total_tokens": stats["total_tokens"],
        },
        "_debug": {k: v for k, v in stats.items() if k.endswith("_time") or "per_sec" in k},
    })


@app.post("/v1/completions")
async def completions(request: dict):
    """OpenAI-compatible text completions endpoint"""
    if MODEL is None:
        raise HTTPException(500, "Model not loaded")

    prompt = request.get("prompt", "")
    max_tokens = request.get("max_tokens", 512)
    temperature = request.get("temperature", 0.7)

    text, stats = generate(prompt, max_tokens, temperature)

    return JSONResponse({
        "id": f"cmpl-{uuid.uuid4().hex}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": "Inkling-2-Mini",
        "choices": [{
            "text": text,
            "index": 0,
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": stats["prompt_tokens"],
            "completion_tokens": stats["completion_tokens"],
            "total_tokens": stats["total_tokens"],
        },
    })


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Inkling-2-Mini OpenAI server")
    parser.add_argument("--model", default="/home/linxu/Models/Inkling-2-Mini")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16"])
    args = parser.parse_args()

    print("=" * 60)
    print("  Inkling-2-Mini OpenAI Server (transformers native)")
    print("=" * 60)
    print(f"  Model:  {args.model}")
    print(f"  Host:   {args.host}:{args.port}")
    print(f"  MaxLen: {args.max_len}")
    print(f"  Dtype:  {args.dtype}")
    print(f"  GPU:    {torch.cuda.get_device_name(0)}")
    print("=" * 60, flush=True)

    load_model(args.model, args.max_len, args.dtype)

    # Warmup
    print("\nWarmup...", flush=True)
    generate("Hello", max_tokens=5, temperature=0)
    print("✅ Ready.", flush=True)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
