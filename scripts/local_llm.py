"""
Shared vLLM inference helper for offline data-generation scripts.

Uses tensor_parallel_size to shard the teacher model across available GPUs.
Set CUDA_VISIBLE_DEVICES before launching to control which GPUs are used.
"""

from __future__ import annotations

import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # avoid flashinfer JIT against wrong CUDA

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3.6-27B"  # teacher — used by distillation/synth scripts

_llm: LLM | None = None
_tokenizer: AutoTokenizer | None = None
_model_name: str | None = None


def get_llm(model_name: str = DEFAULT_MODEL, tensor_parallel_size: int = 1,
            max_model_len: int = 2048) -> LLM:
    global _llm, _model_name
    if _llm is None or _model_name != model_name:
        _llm = LLM(
            model=model_name,
            dtype="bfloat16",
            gpu_memory_utilization=0.85,
            max_model_len=max_model_len,
            tensor_parallel_size=tensor_parallel_size,
            enforce_eager=True,  # skip CUDA graph capture; avoids flashinfer JIT mismatch
            # Qwen3.5/3.6 are GDN (linear-attn) hybrids; the FlashInfer GDN prefill JIT
            # hangs in this env -> force the Triton/FLA kernel instead.
            additional_config={"gdn_prefill_backend": "triton"},
        )
        _model_name = model_name
    return _llm


def _get_tokenizer(model_name: str) -> AutoTokenizer:
    global _tokenizer
    if _tokenizer is None or _model_name != model_name:
        _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    return _tokenizer


def _build_prompt(tokenizer: AutoTokenizer, system: str, user: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    # Disable thinking mode for Qwen3 models so output is plain text, not <think>…</think>
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def chat(
    system: str,
    user: str,
    model_name: str = DEFAULT_MODEL,
    max_tokens: int = 512,
    temperature: float = 0.7,
    tensor_parallel_size: int = 1,
) -> str:
    return chat_batch(
        [(system, user)],
        model_name=model_name,
        max_tokens=max_tokens,
        temperature=temperature,
        tensor_parallel_size=tensor_parallel_size,
    )[0]


def chat_batch(
    conversations: list[tuple[str, str]],  # [(system, user), ...]
    model_name: str = DEFAULT_MODEL,
    max_tokens: int = 512,
    temperature: float = 0.7,
    tensor_parallel_size: int = 1,
    max_model_len: int = 2048,
    n: int = 1,
    top_p: float = 1.0,
):
    """Batch inference. If n==1 returns list[str]; if n>1 returns list[list[str]]
    (the n samples per prompt, for self-consistency)."""
    llm = get_llm(model_name, tensor_parallel_size, max_model_len=max_model_len)
    tokenizer = _get_tokenizer(model_name)
    prompts = [_build_prompt(tokenizer, sys, usr) for sys, usr in conversations]
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, n=n, top_p=top_p)
    outputs = llm.generate(prompts, params)
    if n == 1:
        return [o.outputs[0].text.strip() for o in outputs]
    return [[c.text.strip() for c in o.outputs] for o in outputs]
