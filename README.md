# Unified Memory Training Fix

**Train 70B+ models on NVIDIA's unified memory GPUs (DGX Spark, Jetson) without OOM crashes.**

Every major ML framework (Unsloth, HuggingFace, bitsandbytes, PyTorch, Accelerate) assumes CPU and GPU have separate memory pools. On unified memory hardware, this assumption causes a double-copy OOM that kills model loading.

This repository contains a detection + bypass fix that no framework has shipped yet.

## The Problem

On NVIDIA GB10 (DGX Spark) and Jetson, CPU and GPU share the same physical RAM. When loading a 70B model:

1. Framework allocates ~70 GB on CPU
2. Copies ~70 GB to CUDA
3. Both copies live in the SAME 128 GB pool
4. 140 GB needed. 128 GB available. OOM.

### What Doesn't Work

| Attempted Fix | Result |
|---------------|--------|
| `low_cpu_mem_usage=True` | OOM |
| `device_map="auto"` | OOM |
| `device_map="cuda"` | OOM |
| `load_in_4bit` (bitsandbytes) | OOM |
| `memory_fraction` tricks | OOM |

## The Fix

One PyTorch property that's existed for years:

```python
torch.cuda.get_device_properties(0).is_integrated
```

Returns `True` on any unified memory GPU. No framework checks it.

### Quick Start

```python
from unified_memory_fix import load_model

model, tokenizer = load_model(
    "your-model-name",
    max_seq_length=2048,
)
```

Or use the detection function directly:

```python
from unified_memory_fix import is_unified_memory

if is_unified_memory():
    # Use direct CUDA placement
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
        torch_dtype=torch.bfloat16,
    )
```

### How It Works

1. **Detect** unified memory via `is_integrated` property
2. **Bypass** Unsloth's `FastModel` (creates CPU copies internally)
3. **Load** via plain `transformers.AutoModelForCausalLM` with `device_map={"": "cuda:0"}`
4. **Clean up** Accelerate dispatch hooks (`delattr(model, "hf_device_map")`)
5. **Apply LoRA** with PEFT fallback if Unsloth patching fails

Result: 70B model loads at 69.3 GB instead of 140 GB.

## Validated Results

| Stage | GPU Memory | Status |
|-------|-----------|--------|
| Before loading | 0 GB | Clean |
| After model load | 69.3 GB | No CPU copy |
| After LoRA | ~70 GB | +0.7 GB adapters |
| Training peak | ~77 GB | Within 128 GB budget |

## Affected Hardware

- **NVIDIA DGX Spark** (GB10 — Grace Blackwell, 128 GB unified)
- **NVIDIA Jetson** (Orin, Xavier — all use unified memory)
- **Any future GPU** where `is_integrated == True`

## Known Open Issues Across Frameworks

| Source | Issue | Status |
|--------|-------|--------|
| ComfyUI #10896 | safetensors double memory on DGX Spark | Partial fix |
| NVIDIA Forums 361990 | HuggingFace double memory | UNRESOLVED |
| NeMo #1156 | Checkpoint saving double memory | Fixed saving only |
| PyTorch #174358 | System hangs instead of OOM | OPEN |
| bitsandbytes #1780 | 4-bit uses more RAM than bf16 | OPEN |
| Unsloth #3898 | DGX Spark warning | Docs only |

## The Universal Prompt

Feed this to any LLM to implement the fix in your own codebase:

> "Write a Python function that detects unified memory GPUs via `torch.cuda.get_device_properties(0).is_integrated`. If True, bypass Unsloth's FastModel and load with `AutoModelForCausalLM.from_pretrained()` using `device_map={"": "cuda:0"}`, `low_cpu_mem_usage=True`, `torch_dtype=torch.bfloat16`. After loading: `delattr(model, "hf_device_map")`, remove Accelerate hooks via `remove_hook_from_module()`, set `model.max_seq_length` manually. For LoRA: catch Unsloth patch failures, fall back to plain PEFT `get_peft_model()`. Between training stages: `del model; gc.collect(); torch.cuda.empty_cache()`."

## Installation

```bash
pip install unified-memory-fix
# or just copy unified_memory_fix.py into your project
```

## License

MIT
