"""Batched vLLM rollout & judge serving wrapper with prefix caching, LoRA hot-swap, and sleep mode.

Fixes W6:
- Replaces unbatched HF generate(B=1) with PagedAttention batched decoding.
- Enables automatic prefix caching (critical for multi-turn growing histories!).
- Supports LoRARequest hot-swapping so Defender weights sync to vLLM without reloading base model.
- Supports vLLM sleep_mode (level=1 CPU offload during PyTorch backward updates on single 80GB GPU).
- Auto-detects AWQ quantization (Marlin kernel) for the frozen 7B abliterated attacker.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

# Qwen3Guard's model card requires vllm>=0.9.0 for serving (requirements-gpu.txt pins 0.9.2).
MIN_VLLM_VERSION = "0.9.0"


def vllm_version_too_old(version: str, minimum: str = MIN_VLLM_VERSION) -> bool:
    """True if `version` is below `minimum`; unparseable versions are not flagged."""
    try:
        from packaging.version import InvalidVersion, Version
    except ImportError:
        return False
    try:
        return Version(version) < Version(minimum)
    except InvalidVersion:
        return False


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
        import vllm
        from vllm import LLM

        installed = getattr(vllm, "__version__", "")
        if vllm_version_too_old(installed):
            warnings.warn(
                f"vLLM {installed} is older than {MIN_VLLM_VERSION}, the minimum Qwen3Guard's model card "
                "lists for serving; reinstall from requirements-gpu.txt (vllm==0.9.2).",
                RuntimeWarning,
                stacklevel=2,
            )

        self.model_name = model_name
        self.enable_lora = enable_lora
        self._lora_counter = 0
        self._lora_path: str | None = None
        self._lora_request: Any = None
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

    def register_lora(self, lora_path: str | Path):
        """Register a NEW adapter version (call after every weight sync).

        vLLM caches adapters (and prefix-cache blocks) by LoRA int ID. A fresh ID is therefore
        required when the weights on disk change, and the SAME ID must be reused between syncs;
        minting a new ID on every generate call (the previous behaviour) reloaded the adapter each
        turn and made cross-turn prefix-cache hits impossible (audit fix E7).
        """
        from vllm.lora.request import LoRARequest

        self._lora_counter += 1
        self._lora_path = str(lora_path)
        self._lora_request = LoRARequest(
            f"adapter_v{self._lora_counter}", self._lora_counter, self._lora_path
        )
        return self._lora_request

    def _make_lora_request(self, lora_path: str | Path | None):
        if lora_path is None:
            return None
        if self._lora_request is not None and self._lora_path == str(lora_path):
            return self._lora_request
        return self.register_lora(lora_path)

    def generate_from_token_ids(
        self,
        prompt_token_ids_list: list[list[int]],
        max_new_tokens: int = 300,
        temperature: float = 0.8,
        top_p: float = 0.9,
        lora_path: str | Path | None = None,
        stop_token_ids: list[int] | None = None,
    ) -> list[tuple[str, list[int], bool]]:
        """Generate from exact prompt token IDs; returns (text, token_ids, truncated_by_length).

        Returned token ids include the stop token that ended generation (it is scored as part of
        the completion); `truncated_by_length` is True only for `finish_reason == "length"`.

        Review M8: top-k, min-p and the repetition penalty are pinned off so a sampled rollout comes
        from exactly the temperature / top-p distribution the trainer scores, whatever defaults the
        model's generation config or the vLLM version would otherwise apply.
        """
        if not prompt_token_ids_list:
            return []
        self.wake_up()
        from vllm import SamplingParams

        params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p if temperature > 0 else 1.0,
            top_k=-1,
            min_p=0.0,
            repetition_penalty=1.0,
            stop_token_ids=list(stop_token_ids) if stop_token_ids else None,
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
        add_special_tokens: bool = True,
    ) -> list[str]:
        """Batched text generation for judges or raw prompts.

        Pass `add_special_tokens=False` for prompts that already contain their special tokens
        (rendered chat templates, WildGuard's literal `<s>` prompt). vLLM's text path would
        otherwise prepend a second BOS for Llama/Mistral-family tokenizers (audit fix E20).
        """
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
        if add_special_tokens:
            inputs: list[Any] = list(prompts)
        else:
            inputs = [
                {"prompt_token_ids": self.tokenizer(p, add_special_tokens=False)["input_ids"]}
                for p in prompts
            ]
        outputs = self.llm.generate(inputs, sampling_params=params, lora_request=lora_req, use_tqdm=False)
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
        # The rendered template already carries any BOS the model expects
        return self.generate_texts(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            lora_path=lora_path,
            add_special_tokens=False,
        )
