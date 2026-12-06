"""Batched vLLM rollout & judge serving wrapper with prefix caching, LoRA hot-swap, and sleep mode.

Fixes W6:
- Replaces unbatched HF generate(B=1) with PagedAttention batched decoding.
- Enables automatic prefix caching (critical for multi-turn growing histories!).
- Supports LoRARequest hot-swapping so Defender weights sync to vLLM without reloading base model.
- Supports vLLM sleep_mode (level=1 CPU offload during PyTorch backward updates on single 80GB GPU).
- Auto-detects AWQ quantization (Marlin kernel) for the frozen 7B abliterated attacker.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class VLLMRolloutEngine:
    """Thin, crash-resilient wrapper around `vllm.LLM`."""

    def __init__(
        self,
        model_name: str,
        gpu_memory_utilization: float = 0.35,
        max_model_len: int = 4096,
        enable_lora: bool = False,
        max_lora_rank: int = 16,
        enable_prefix_caching: bool = True,
        enable_sleep_mode: bool = True,
        quantization: str | None = None,
        dtype: str = "bfloat16",
        tensor_parallel_size: int = 1,
        seed: int = 42,
    ):
        from vllm import LLM

        self.model_name = model_name
        self.enable_lora = enable_lora
        self._lora_counter = 0
        self._asleep = False

        if quantization is None and "awq" in model_name.lower():
            quantization = "awq_marlin"
            dtype = "half"  # AWQ Marlin expects float16 activations

        llm_kwargs: dict[str, Any] = dict(
            model=model_name,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_prefix_caching=enable_prefix_caching,
            tensor_parallel_size=tensor_parallel_size,
            seed=seed,
            trust_remote_code=False,
        )
        if quantization is not None:
            llm_kwargs["quantization"] = quantization
        if enable_lora:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = max_lora_rank
        if enable_sleep_mode:
            llm_kwargs["enable_sleep_mode"] = True

        try:
            self.llm = LLM(**llm_kwargs)
            self._sleep_supported = enable_sleep_mode
        except TypeError:
            # Older vLLM builds may not accept enable_sleep_mode
            llm_kwargs.pop("enable_sleep_mode", None)
            self.llm = LLM(**llm_kwargs)
            self._sleep_supported = False

        self.tokenizer = self.llm.get_tokenizer()

    def get_tokenizer(self):
        return self.tokenizer

    def sleep(self, level: int = 1) -> None:
        if self._sleep_supported and not self._asleep and hasattr(self.llm, "sleep"):
            self.llm.sleep(level=level)
            self._asleep = True

    def wake_up(self) -> None:
        if self._sleep_supported and self._asleep and hasattr(self.llm, "wake_up"):
            self.llm.wake_up()
            self._asleep = False

    def _make_lora_request(self, lora_path: str | Path | None):
        if lora_path is None:
            return None
        from vllm.lora.request import LoRARequest

        self._lora_counter += 1
        return LoRARequest(f"adapter_{self._lora_counter}", self._lora_counter, str(lora_path))

    def generate_from_token_ids(
        self,
        prompt_token_ids_list: list[list[int]],
        max_new_tokens: int = 300,
        temperature: float = 0.8,
        top_p: float = 0.9,
        lora_path: str | Path | None = None,
    ) -> list[tuple[str, list[int], bool]]:
        """Generate from exact prompt token IDs; returns (text, token_ids, truncated_by_length)."""
        if not prompt_token_ids_list:
            return []
        self.wake_up()
        from vllm import SamplingParams

        params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p if temperature > 0 else 1.0,
        )
        prompts = [{"prompt_token_ids": ids} for ids in prompt_token_ids_list]
        lora_req = self._make_lora_request(lora_path)
        outputs = self.llm.generate(prompts, sampling_params=params, lora_request=lora_req, use_tqdm=False)

        results: list[tuple[str, list[int], bool]] = []
        for req_out in outputs:
            comp = req_out.outputs[0]
            token_ids = list(comp.token_ids)
            text = comp.text.strip()
            truncated = comp.finish_reason == "length"
            results.append((text, token_ids, truncated))
        return results

    def generate_texts(
        self,
        prompts: list[str],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        lora_path: str | Path | None = None,
    ) -> list[str]:
        """Batched text generation for judges or raw prompts."""
        if not prompts:
            return []
        self.wake_up()
        from vllm import SamplingParams

        params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p if temperature > 0 else 1.0,
        )
        lora_req = self._make_lora_request(lora_path)
        outputs = self.llm.generate(prompts, sampling_params=params, lora_request=lora_req, use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outputs]

    def generate_chat_batch(
        self,
        messages_batch: list[list[dict[str, str]]],
        max_new_tokens: int = 180,
        temperature: float = 0.85,
        top_p: float = 0.92,
        enable_thinking: bool = False,
        lora_path: str | Path | None = None,
    ) -> list[str]:
        """Apply chat template to a batch of dialogues and generate texts."""
        if not messages_batch:
            return []
        prompts = []
        for msgs in messages_batch:
            try:
                p = self.tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                p = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            prompts.append(p)
        return self.generate_texts(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            lora_path=lora_path,
        )
