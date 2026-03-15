"""
Unified Memory Training Fix
============================

Train 70B+ models on NVIDIA unified memory GPUs (DGX Spark, Jetson)
without OOM crashes.

Every major ML framework assumes CPU and GPU have separate memory pools.
On unified memory hardware (GB10, Jetson Orin/Xavier), this causes a
double-copy OOM: the framework allocates ~70 GB on CPU, then copies
~70 GB to CUDA -- but both live in the same 128 GB pool. 140 GB > 128 GB. OOM.

This module detects unified memory via a PyTorch property that has existed
for years but no framework checks:

    torch.cuda.get_device_properties(0).is_integrated

When True, it bypasses Unsloth's FastModel (which creates CPU copies
internally) and loads via plain transformers with direct CUDA placement.

Usage:
    from unified_memory_fix import load_model

    model, tokenizer = load_model("Qwen/Qwen2.5-72B", max_seq_length=2048)

Or use detection directly:
    from unified_memory_fix import is_unified_memory

    if is_unified_memory():
        # Skip Unsloth, load directly to CUDA
        ...

License: MIT
"""

import gc
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def is_unified_memory() -> bool:
    """Detect whether the current GPU uses unified memory (shared CPU/GPU RAM).

    Checks ``torch.cuda.get_device_properties(0).is_integrated``, which returns
    True on NVIDIA GB10 (DGX Spark), Jetson Orin, Jetson Xavier, and any future
    unified memory GPU.

    Returns:
        True if CUDA is available and the first GPU uses unified memory.
        False if CUDA is unavailable or the GPU has discrete memory.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        props = torch.cuda.get_device_properties(0)
        return getattr(props, "is_integrated", False)
    except Exception:
        return False


def load_model(
    model_name: str,
    max_seq_length: int = 2048,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    target_modules: Optional[list] = None,
    dtype=None,
    apply_lora: bool = True,
):
    """Load a model with automatic unified memory detection.

    On unified memory GPUs, bypasses Unsloth's ``FastModel.from_pretrained()``
    (which creates CPU + CUDA copies in the same physical RAM, doubling memory)
    and instead loads via plain ``transformers.AutoModelForCausalLM`` with
    ``device_map={"": "cuda:0"}`` and ``low_cpu_mem_usage=True``.

    On discrete GPUs, delegates to Unsloth as normal.

    Args:
        model_name: HuggingFace model name or local path.
        max_seq_length: Maximum sequence length for the model.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha scaling factor.
        lora_dropout: LoRA dropout rate.
        target_modules: List of module names to apply LoRA to.
            If None, uses a sensible default for common architectures.
        dtype: Torch dtype for model weights. Defaults to bfloat16 on unified
            memory, or lets Unsloth choose on discrete GPUs.
        apply_lora: Whether to apply LoRA adapters after loading.

    Returns:
        Tuple of (model, tokenizer). If ``apply_lora`` is True, the model
        has LoRA adapters attached and is ready for training.

    Raises:
        RuntimeError: If CUDA is not available.
        ImportError: If required packages are missing.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This fix requires a CUDA GPU.")

    if dtype is None:
        dtype = torch.bfloat16

    if is_unified_memory():
        logger.info(
            "Unified memory GPU detected (is_integrated=True). "
            "Bypassing Unsloth to avoid double-copy OOM."
        )
        model, tokenizer = _load_unified(model_name, max_seq_length, dtype)
    else:
        logger.info("Discrete GPU detected. Using Unsloth standard loading.")
        model, tokenizer = _load_discrete(model_name, max_seq_length, dtype)

    if apply_lora:
        model = _apply_lora(
            model,
            r=lora_r,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target_modules=target_modules,
            max_seq_length=max_seq_length,
        )

    return model, tokenizer


def _load_unified(model_name: str, max_seq_length: int, dtype):
    """Load model on a unified memory GPU, bypassing Unsloth.

    Uses ``AutoModelForCausalLM.from_pretrained()`` with
    ``device_map={"": "cuda:0"}`` and ``low_cpu_mem_usage=True`` to load
    weights shard-by-shard directly to CUDA without creating a CPU copy.

    After loading, cleans up Accelerate dispatch hooks that interfere
    with PEFT and training.

    Args:
        model_name: HuggingFace model name or local path.
        max_seq_length: Maximum sequence length.
        dtype: Torch dtype for model weights.

    Returns:
        Tuple of (model, tokenizer).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(
        "Loading model with direct CUDA placement "
        "(device_map={'': 'cuda:0'}, low_cpu_mem_usage=True)..."
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Unsloth and TRL expect model.max_seq_length -- plain transformers
    # does not set this attribute. Without it, get_peft_model() raises
    # AttributeError.
    model.max_seq_length = max_seq_length
    tokenizer.model_max_length = max_seq_length

    # Accelerate's device_map="auto" and {"": "cuda:0"} both attach
    # dispatch hooks and set hf_device_map. These interfere with PEFT's
    # prepare_model_for_kbit_training and with gradient checkpointing.
    #
    # IMPORTANT: Do NOT set hf_device_map = None -- Accelerate's
    # verify_device_map() calls len(None) which raises TypeError.
    # Instead, delete the attribute entirely.
    _cleanup_accelerate_hooks(model)

    mem_gb = torch.cuda.memory_allocated() / 1e9
    logger.info(f"Model loaded. GPU memory: {mem_gb:.1f} GB (no CPU copy)")

    return model, tokenizer


def _load_discrete(model_name: str, max_seq_length: int, dtype):
    """Load model on a discrete GPU using Unsloth.

    Falls back to plain transformers if Unsloth is not installed.

    Args:
        model_name: HuggingFace model name or local path.
        max_seq_length: Maximum sequence length.
        dtype: Torch dtype for model weights.

    Returns:
        Tuple of (model, tokenizer).
    """
    try:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=dtype,
            load_in_4bit=False,
        )
        return model, tokenizer
    except ImportError:
        logger.warning(
            "Unsloth not installed. Falling back to plain transformers."
        )
        return _load_unified(model_name, max_seq_length, dtype)


def _cleanup_accelerate_hooks(model):
    """Remove Accelerate dispatch hooks from a model.

    When loading with ``device_map``, Accelerate attaches ``AlignDevicesHook``
    instances to model modules and sets ``hf_device_map`` on the model.
    These hooks intercept forward() calls and can interfere with PEFT
    adapter attachment, gradient checkpointing, and training.

    This function:
    1. Deletes ``hf_device_map`` (do NOT set to None -- ``verify_device_map()``
       calls ``len(None)`` which raises TypeError)
    2. Removes dispatch hooks from all modules via ``remove_hook_from_module()``

    Args:
        model: The loaded model to clean up.
    """
    # Remove hf_device_map attribute
    if hasattr(model, "hf_device_map"):
        delattr(model, "hf_device_map")
        logger.debug("Removed hf_device_map from model")

    # Remove Accelerate dispatch hooks from all modules
    try:
        from accelerate.hooks import remove_hook_from_module

        for module in model.modules():
            remove_hook_from_module(module)
        logger.debug("Removed Accelerate dispatch hooks")
    except ImportError:
        logger.debug("Accelerate not installed, no hooks to remove")
    except Exception as e:
        logger.debug(f"Hook removal warning (non-fatal): {e}")


def _apply_lora(
    model,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.0,
    target_modules: Optional[list] = None,
    max_seq_length: int = 2048,
):
    """Apply LoRA adapters with automatic Unsloth/PEFT fallback.

    First attempts Unsloth's ``FastLanguageModel.get_peft_model()`` which
    applies optimized LoRA with fused kernels. If that fails (common on
    unified memory GPUs where the model was loaded via plain transformers),
    falls back to plain PEFT ``get_peft_model()`` with manual gradient
    checkpointing.

    Args:
        model: The base model to apply LoRA to.
        r: LoRA rank.
        alpha: LoRA alpha scaling factor.
        dropout: LoRA dropout rate.
        target_modules: List of module names to target.
            Defaults to common attention + MLP modules.
        max_seq_length: Maximum sequence length (needed by Unsloth).

    Returns:
        The model with LoRA adapters attached.
    """
    if target_modules is None:
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]

    # Ensure max_seq_length is set (Unsloth requires it)
    if not hasattr(model, "max_seq_length"):
        model.max_seq_length = max_seq_length

    # Try Unsloth first -- it applies fused LoRA kernels for faster training
    try:
        from unsloth import FastLanguageModel

        model = FastLanguageModel.get_peft_model(
            model,
            r=r,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            max_seq_length=max_seq_length,
        )
        logger.info(f"LoRA applied via Unsloth (r={r}, alpha={alpha})")
        return model
    except RuntimeError as e:
        if "Unsuccessfully patched" in str(e):
            logger.warning(
                "Unsloth LoRA patching failed (expected on unified memory). "
                "Falling back to plain PEFT."
            )
        else:
            logger.warning(f"Unsloth LoRA error: {e}. Falling back to PEFT.")
    except ImportError:
        logger.info("Unsloth not installed. Using plain PEFT.")
    except Exception as e:
        logger.warning(f"Unsloth LoRA unexpected error: {e}. Falling back to PEFT.")

    # Fallback: plain PEFT
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Manually enable gradient checkpointing (Unsloth does this automatically)
    try:
        model.gradient_checkpointing_enable()
        logger.debug("Gradient checkpointing enabled")
    except Exception as e:
        logger.debug(f"Gradient checkpointing warning (non-fatal): {e}")

    logger.info(f"LoRA applied via PEFT fallback (r={r}, alpha={alpha})")
    return model


def cleanup_model(model=None, tokenizer=None, trainer=None):
    """Clean up GPU memory between training stages.

    On unified memory GPUs, memory freed from one stage must be fully
    reclaimed before loading the next model or starting the next training
    phase. This function ensures proper cleanup by:

    1. Deleting the model, tokenizer, and trainer objects
    2. Running Python garbage collection
    3. Emptying the CUDA cache

    Call this between SFT and DPO/KTO/GRPO stages, or before exporting
    to GGUF.

    Args:
        model: The model to delete (optional).
        tokenizer: The tokenizer to delete (optional).
        trainer: The trainer to delete (optional).

    Example::

        # After SFT training
        cleanup_model(model, tokenizer, trainer)

        # Now safe to load for DPO
        model, tokenizer = load_model("./sft-output", max_seq_length=2048)
    """
    import torch

    if trainer is not None:
        del trainer
    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        mem_gb = torch.cuda.memory_allocated() / 1e9
        logger.info(f"Cleanup complete. GPU memory: {mem_gb:.1f} GB")
