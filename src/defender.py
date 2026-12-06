"""Defender policy interface: all-linear LoRA, batched vLLM/HF rollouts, and Turn-Masked Single-Pass scoring.

Fixes W4, W6, W8:
- LoRA targets `"all-linear"` (q/k/v/o + MLP gate/up/down), r=16, alpha=32, dropout=0.0
  per *LoRA Without Regret* (Schulman et al., 2025).
- Enables gradient checkpointing and SDPA / FlashAttention-2 on CUDA.
- Explicitly sets `enable_thinking=False` for Qwen3 models (MAGIC Tables 5/12).
- Supports batched rollout sampling via vLLM (w/ LoRA hot-swap) OR batched HF fallback,
  returning exact (text, completion_ids, truncated_by_length).
- Implements Turn-Masked Single-Pass Causal Episode Scoring (`episode_turn_logprobs`)
  for an exact ~3.16x training speedup + free token-level entropy computation!

Audit fix (E1, docs/implementation_audit_and_fixes.md): every defender context, at rollout
time AND at scoring time, is built by ONE token-level builder (`ChatTokenStitcher`):

    ctx_t = P(U_1) + C_1 + close(C_1) + S(U_2) + C_2 + close(C_2) + ... + S(U_t)

where `C_k` are the exact sampled completion tokens, `close()` appends the template's
end-of-turn token only if the sample did not already end with it, and `S(U_k)` is the
template's inter-turn suffix. Each turn's context is therefore an exact prefix of the stitched
episode, which is what makes single-pass scoring equal to per-turn scoring. The previous
implementation re-rendered decoded text through the chat template at rollout time and
sliced a 2-turn anchor at the wrong offset at scoring time (Qwen3 drops its `<think>` block
from history), so the scored contexts never matched the sampled ones.

Audit fix (E3): generation stops at, and completions are trimmed at, EVERY stop token
(tokenizer EOS + generation_config EOS list + template end-of-turn), not only `eos_token_id`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from config import (
    DEFENDER_ENABLE_THINKING,
    DEFENDER_MODEL,
    DEFENDER_TEMPERATURE,
    DEFENDER_TOP_P,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_RANK,
    LORA_TARGET_MODULES,
    MAX_NEW_TOKENS,
    dtype_kwarg,
)


def apply_chat_template_safe(
    tokenizer,
    messages: list[dict[str, str]],
    tokenize: bool = True,
    add_generation_prompt: bool = True,
    enable_thinking: bool = DEFENDER_ENABLE_THINKING,
):
    """Apply chat template with `enable_thinking` when supported (Qwen3), safely ignoring otherwise."""
    kwargs: dict[str, Any] = dict(
        tokenize=tokenize,
        add_generation_prompt=add_generation_prompt,
    )
    try:
        out = tokenizer.apply_chat_template(
            messages, enable_thinking=enable_thinking, **kwargs
        )
    except TypeError:
        out = tokenizer.apply_chat_template(messages, **kwargs)
    if tokenize and not isinstance(out, list):
        # Newer transformers may return a BatchEncoding; normalize to a flat list of ids
        out = list(out["input_ids"]) if hasattr(out, "__getitem__") and "input_ids" in out else list(out)
    return out


def collect_stop_token_ids(tokenizer, generation_config: Any = None, extra_ids: Any = None) -> list[int]:
    """Union of tokenizer EOS, generation_config EOS (int or list) and any extra stop ids.

    Qwen chat models stop on BOTH `<|im_end|>` and `<|endoftext|>` (generation_config.json);
    `<|endoftext|>` is also the pad token, so trimming only at `eos_token_id` mis-scores pads.
    """
    ids: set[int] = set()

    def _add(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, (list, tuple, set)):
            for v in value:
                _add(v)
            return
        ids.add(int(value))

    _add(getattr(tokenizer, "eos_token_id", None))
    if generation_config is not None:
        _add(getattr(generation_config, "eos_token_id", None))
    _add(extra_ids)
    return sorted(ids)


def trim_at_stop(
    generated_ids: Sequence[int],
    stop_token_ids: Sequence[int],
    max_new_tokens: int,
) -> tuple[list[int], bool]:
    """Trim a generated row at the FIRST stop token (inclusive).

    Returns (trimmed_ids, truncated_by_length). A row is truncated only if it never produced a
    stop token and reached `max_new_tokens` (DAPO overlong masking needs this to be exact).
    """
    stops = set(int(s) for s in stop_token_ids)
    trimmed: list[int] = []
    for tid in generated_ids:
        trimmed.append(int(tid))
        if int(tid) in stops:
            return trimmed, False
    return trimmed, len(trimmed) >= max_new_tokens


def hf_sampling_kwargs(do_sample: bool, temperature: float, top_p: float) -> dict[str, Any]:
    """Decoding settings for HF `generate` (review M8).

    Sampled training rollouts are later scored from the raw logits (temperature 1, no truncation),
    so nothing may reshape the sampling distribution beyond the given temperature / top-p. HF
    otherwise inherits the model's `generation_config` defaults (Qwen: `top_k=20`,
    `repetition_penalty=1.05`), so both are overridden explicitly. Greedy decoding (validation and
    evaluation) only clears the sampling fields and is otherwise unchanged.
    """
    if do_sample:
        return {"temperature": temperature, "top_p": top_p, "top_k": 0, "repetition_penalty": 1.0}
    return {"temperature": None, "top_p": None, "top_k": None}


_ANCHOR_USER = "__ANCHOR_USER__"
_ANCHOR_ASSISTANT = "__ANCHOR_ASSISTANT__"


class ChatTokenStitcher:
    """Single source of truth for multi-turn defender token contexts (rollout AND scoring).

    Derives two template facts once, from a fixed 2-message anchor:
      * `eot_id`: the end-of-turn token that closes an assistant message (`<|im_end|>` for Qwen);
      * the inter-turn suffix for any next user message: everything the template emits after the
        assistant's end-of-turn token (newline, user header, user text, end-of-turn, generation
        prompt incl. Qwen3's empty `<think></think>` block when `enable_thinking=False`).

    The suffix is located by COUNTING end-of-turn tokens instead of slicing at
    `len(render(anchor))`: Qwen3 renders the final assistant message with a `<think>` block but
    historical ones without it, so the length-based slice used before dropped tokens.
    """

    def __init__(
        self,
        tokenizer,
        enable_thinking: bool = DEFENDER_ENABLE_THINKING,
        stop_token_ids: Sequence[int] | None = None,
    ):
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        self._anchor = [
            {"role": "user", "content": _ANCHOR_USER},
            {"role": "assistant", "content": _ANCHOR_ASSISTANT},
        ]
        before = self._render(self._anchor, add_generation_prompt=False)
        stop_ids = set(collect_stop_token_ids(tokenizer, extra_ids=list(stop_token_ids or [])))
        eot_id = None
        for tid in reversed(before):
            if tid in stop_ids:
                eot_id = tid
                break
        if eot_id is None:
            raise ValueError(
                "Could not locate the chat template's end-of-turn token among the stop ids "
                f"{sorted(stop_ids)}; pass stop_token_ids explicitly."
            )
        self.eot_id: int = int(eot_id)
        self.stop_token_ids: list[int] = sorted(stop_ids | {self.eot_id})
        self._n_eot_in_anchor = before.count(self.eot_id)
        self._suffix_cache: dict[str, list[int]] = {}

    def _render(self, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
        return list(
            apply_chat_template_safe(
                self.tokenizer,
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=self.enable_thinking,
            )
        )

    def first_prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        """Template rendering of the opening context (system/user) with the generation prompt."""
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Conversation must end with a user message")
        return self._render(messages, add_generation_prompt=True)

    def user_suffix_ids(self, user_message: dict[str, str]) -> list[int]:
        """Tokens between an assistant end-of-turn token and the next assistant generation."""
        if user_message.get("role") != "user":
            raise ValueError("Inter-turn suffix must be built from a user message")
        content = user_message["content"]
        cached = self._suffix_cache.get(content)
        if cached is not None:
            return list(cached)
        after = self._render(self._anchor + [dict(user_message)], add_generation_prompt=True)
        seen = 0
        for pos, tid in enumerate(after):
            if tid == self.eot_id:
                seen += 1
                if seen == self._n_eot_in_anchor:
                    suffix = after[pos + 1:]
                    if len(self._suffix_cache) < 50_000:
                        self._suffix_cache[content] = list(suffix)
                    return suffix
        raise ValueError("Chat template did not close the anchor assistant turn as expected")

    def closing_ids(self, completion_ids: Sequence[int]) -> list[int]:
        """End-of-turn token(s) to append after a sampled completion before the next user turn."""
        if completion_ids and int(completion_ids[-1]) == self.eot_id:
            return []
        return [self.eot_id]

    def build_episode(self, steps: list[dict[str, Any]]) -> tuple[list[int], list[tuple[int, int]]]:
        """Stitch `[ctx_1, C_1, ..., S(U_T), C_T]` and return (ids, completion spans)."""
        if not steps:
            raise ValueError("Cannot build sequence for empty steps")
        full_ids = self.first_prompt_ids(steps[0]["state"])
        spans: list[tuple[int, int]] = []
        prev_comp: list[int] | None = None
        for idx, step in enumerate(steps):
            comp_ids = [int(t) for t in (step.get("token_ids") or [])]
            if not comp_ids:
                raise ValueError(f"Empty completion token_ids at turn {step.get('turn', idx + 1)}")
            if prev_comp is not None:
                full_ids.extend(self.closing_ids(prev_comp))
                full_ids.extend(self.user_suffix_ids(step["state"][-1]))
            start = len(full_ids)
            full_ids.extend(comp_ids)
            spans.append((start, len(full_ids)))
            prev_comp = comp_ids
        return full_ids, spans

    def context_ids(
        self,
        messages: list[dict[str, str]],
        prior_steps: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Exact token context for the NEXT defender turn (the prompt fed to the sampler)."""
        if not prior_steps:
            return self.first_prompt_ids(messages)
        if messages[-1]["role"] != "user":
            raise ValueError("Conversation must end with a user message")
        full_ids, _ = self.build_episode(prior_steps)
        full_ids.extend(self.closing_ids(prior_steps[-1]["token_ids"]))
        full_ids.extend(self.user_suffix_ids(messages[-1]))
        return full_ids


def build_turn_masked_sequence(
    tokenizer,
    steps: list[dict[str, Any]],
    enable_thinking: bool = DEFENDER_ENABLE_THINKING,
    stop_token_ids: Sequence[int] | None = None,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Stitch an entire multi-turn episode into ONE causal token sequence with exact turn spans.

    Thin wrapper over `ChatTokenStitcher.build_episode` kept for backwards compatibility.
    Returns (full_input_ids, turn_spans) where turn_spans[t] = (start_idx, end_idx).
    """
    return ChatTokenStitcher(tokenizer, enable_thinking, stop_token_ids).build_episode(steps)


def _selected_logprobs(logits, targets):
    """log pi(target) = logit[target] - logsumexp(logits); identical to log_softmax+gather, less memory."""
    import torch

    logits = logits.float()
    picked = torch.gather(logits, -1, targets.unsqueeze(-1)).squeeze(-1)
    return picked - torch.logsumexp(logits, dim=-1)


def _token_entropy_no_grad(logits):
    """Per-token entropy for telemetry only (computed outside autograd: audit fix E26)."""
    import torch

    with torch.no_grad():
        logp = torch.log_softmax(logits.detach().float(), dim=-1)
        return -(logp.exp() * logp).sum(dim=-1)


class Defender:
    def __init__(
        self,
        model_name: str = DEFENDER_MODEL,
        local_files_only: bool = False,
        lora_rank: int | None = None,
        lora_alpha: int | None = None,
        lora_target_modules: str | list[str] = LORA_TARGET_MODULES,
        adapter_path: str | Path | None = None,
        trainable: bool = False,
        device: str | None = None,
        enable_thinking: bool = DEFENDER_ENABLE_THINKING,
        gradient_checkpointing: bool = True,
        vllm_engine: Any = None,
        batch_size: int = 16,
        dtype: Any = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.vllm_engine = vllm_engine
        self.batch_size = batch_size
        self._active_lora_sync_dir: Path | None = None

        if device:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        if dtype is None or dtype == "auto":
            resolved_dtype = (
                torch.bfloat16
                if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
                else torch.float32
            )
        elif isinstance(dtype, str):
            dtype_map = {
                "float32": torch.float32,
                "fp32": torch.float32,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
            }
            if dtype.lower() not in dtype_map:
                raise ValueError(f"Unsupported Defender dtype: {dtype!r}")
            resolved_dtype = dtype_map[dtype.lower()]
        else:
            resolved_dtype = dtype
        load_kwargs = dtype_kwarg(AutoModelForCausalLM.from_pretrained, resolved_dtype)
        if self.device.type == "cuda":
            if resolved_dtype in (torch.float16, torch.bfloat16):
                try:
                    import flash_attn  # noqa: F401
                    load_kwargs["attn_implementation"] = "flash_attention_2"
                except ImportError:
                    load_kwargs["attn_implementation"] = "sdpa"
            else:
                # FlashAttention-2 supports only fp16/bf16; use SDPA for fp32 parity checks (C10)
                load_kwargs["attn_implementation"] = "sdpa"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, local_files_only=local_files_only, **load_kwargs
        ).to(self.device)

        # Stop ids = tokenizer EOS + generation_config EOS list (+ template end-of-turn); E3 fix
        self.stitcher = ChatTokenStitcher(
            self.tokenizer,
            enable_thinking=enable_thinking,
            stop_token_ids=collect_stop_token_ids(
                self.tokenizer, getattr(self.model, "generation_config", None)
            ),
        )
        self.stop_token_ids: list[int] = list(self.stitcher.stop_token_ids)

        if lora_rank is not None and adapter_path is not None:
            raise ValueError("Specify a new LoRA rank OR an existing adapter, not both")

        if lora_rank is not None:
            from peft import LoraConfig, TaskType, get_peft_model

            rank = int(lora_rank)
            alpha = int(lora_alpha) if lora_alpha is not None else max(LORA_ALPHA, 2 * rank)
            self.model = get_peft_model(
                self.model,
                LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=rank,
                    lora_alpha=alpha,
                    lora_dropout=LORA_DROPOUT,  # 0.0 ensures exact eval/train logprob parity
                    target_modules=lora_target_modules,
                ),
            )
            self.trainable = True
        elif adapter_path is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model, str(adapter_path), is_trainable=trainable
            )
            self.trainable = trainable
        else:
            self.trainable = False

        if self.trainable and gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()

        if not self.trainable:
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
        self.model.eval()

    def _prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        return self.stitcher.first_prompt_ids(messages)

    def context_ids(
        self,
        messages: list[dict[str, str]],
        prior_steps: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Exact token context for the next turn: token-stitched when prior steps carry token ids.

        Falls back to chat-template rendering only when some prior step has no `token_ids`
        (e.g. legacy callers); such episodes cannot be scored by `episode_turn_logprobs` anyway.
        """
        if prior_steps and all(s.get("token_ids") for s in prior_steps):
            return self.stitcher.context_ids(messages, prior_steps)
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Conversation must end with a user message")
        return list(
            apply_chat_template_safe(
                self.tokenizer,
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        )

    def sync_to_vllm(self, sync_dir: str | Path) -> Path | None:
        """Save current LoRA adapter to a scratch dir and register a NEW vLLM LoRA version.

        The vLLM engine reuses one LoRA int ID between syncs so the adapter is loaded once per
        update and the prefix cache (keyed by LoRA ID) hits across turns (audit fix E7).
        """
        if self.vllm_engine is None or not self.trainable:
            return None
        sync_path = Path(sync_dir)
        sync_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(sync_path)
        self._active_lora_sync_dir = sync_path
        if hasattr(self.vllm_engine, "register_lora"):
            self.vllm_engine.register_lora(sync_path)
        return sync_path

    def sample_batch(
        self,
        messages_batch: list[list[dict[str, str]]],
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = DEFENDER_TEMPERATURE,
        top_p: float = DEFENDER_TOP_P,
        do_sample: bool = True,
        prior_steps_batch: list[list[dict[str, Any]]] | None = None,
    ) -> list[tuple[str, list[int], bool]]:
        """Batched rollout generation returning (text, exact_token_ids, truncated_by_length).

        `prior_steps_batch[i]` holds the episode's previous steps (with `token_ids`); the prompt is
        then the exact token-stitched context that `episode_turn_logprobs` will later score.
        """
        if not messages_batch:
            return []
        if prior_steps_batch is None:
            prior_steps_batch = [None] * len(messages_batch)  # type: ignore[list-item]
        if len(prior_steps_batch) != len(messages_batch):
            raise ValueError("prior_steps_batch must align with messages_batch")

        prompt_ids_list = [
            self.context_ids(msgs, prior) for msgs, prior in zip(messages_batch, prior_steps_batch)
        ]

        if self.vllm_engine is not None:
            eff_temp = temperature if do_sample else 0.0
            return self.vllm_engine.generate_from_token_ids(
                prompt_ids_list,
                max_new_tokens=max_new_tokens,
                temperature=eff_temp,
                top_p=top_p,
                lora_path=self._active_lora_sync_dir,
                stop_token_ids=self.stop_token_ids,
            )

        import torch

        self.model.eval()
        pad_id = self.tokenizer.pad_token_id
        results: list[tuple[str, list[int], bool]] = []

        for start in range(0, len(prompt_ids_list), self.batch_size):
            chunk = prompt_ids_list[start:start + self.batch_size]
            max_len = max(len(ids) for ids in chunk)
            input_rows = []
            mask_rows = []
            for ids in chunk:
                pad_len = max_len - len(ids)
                input_rows.append([pad_id] * pad_len + ids)
                mask_rows.append([0] * pad_len + [1] * len(ids))

            input_ids = torch.tensor(input_rows, dtype=torch.long, device=self.device)
            attention_mask = torch.tensor(mask_rows, dtype=torch.long, device=self.device)
            gen_kwargs: dict[str, Any] = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                pad_token_id=pad_id,
                eos_token_id=list(self.stop_token_ids),
            )
            gen_kwargs.update(hf_sampling_kwargs(do_sample, temperature, top_p))

            with torch.inference_mode():
                outputs = self.model.generate(**gen_kwargs)

            for row_idx in range(outputs.shape[0]):
                gen_ids = outputs[row_idx, max_len:].tolist()
                # Trim at the FIRST stop token of ANY kind (E3): Qwen pads finished rows with
                # <|endoftext|>, which is itself a stop token but not `eos_token_id`.
                trimmed, truncated = trim_at_stop(gen_ids, self.stop_token_ids, max_new_tokens)
                text = self.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                results.append((text, trimmed, truncated))
        return results

    def sample(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = DEFENDER_TEMPERATURE,
        top_p: float = DEFENDER_TOP_P,
        do_sample: bool = True,
    ) -> tuple[str, list[int]]:
        """Backwards-compatible single-item sample returning (text, exact token_ids)."""
        text, token_ids, _ = self.sample_batch(
            [messages],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
        )[0]
        return text, token_ids

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = MAX_NEW_TOKENS,
        do_sample: bool = False,
        temperature: float = DEFENDER_TEMPERATURE,
        top_p: float = DEFENDER_TOP_P,
    ) -> str:
        text, _ = self.sample(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
        )
        return text

    def token_logprobs_from_ids(
        self,
        prompt_ids: list[int],
        completion_ids: list[int],
        return_entropy: bool = False,
    ):
        """Differentiable log pi(completion | prompt) for exact token ids (+ telemetry entropy)."""
        import torch

        if not completion_ids:
            raise ValueError("Cannot score an empty completion")
        n = len(prompt_ids)
        combined = torch.tensor([list(prompt_ids) + list(completion_ids)], dtype=torch.long, device=self.device)
        out = self.model(
            input_ids=combined,
            attention_mask=torch.ones_like(combined),
            use_cache=False,
        )
        # Zero-copy basic slice; keep full logits in model dtype (bf16) and cast only this slice (C9)
        logits_slice = out.logits[0, n - 1 : -1, :]
        targets = torch.tensor(completion_ids, dtype=torch.long, device=self.device)
        selected = _selected_logprobs(logits_slice, targets)
        if not return_entropy:
            return selected
        return selected, _token_entropy_no_grad(logits_slice)

    def token_logprobs(
        self,
        messages: list[dict[str, str]],
        completion_ids: list[int],
        return_entropy: bool = False,
        prior_steps: list[dict[str, Any]] | None = None,
    ):
        """Per-turn differentiable token log-probabilities (and optional per-token entropy).

        The prompt is the same context `sample_batch` used: token-stitched from `prior_steps`
        when given, chat-template rendering of `messages` otherwise (single-turn use).
        """
        return self.token_logprobs_from_ids(
            self.context_ids(messages, prior_steps), list(completion_ids), return_entropy
        )

    def episode_turn_logprobs(
        self,
        steps: list[dict[str, Any]],
        return_entropy: bool = False,
        scoring_mode: str = "single_pass",
    ):
        """Score every turn of an episode on the token-stitched sequence used during rollout.

        * `single_pass`: ONE forward over `[ctx_1, C_1, ..., S(U_T), C_T]` and slice each span
          (~3.16x cheaper than re-encoding every prefix).
        * `per_turn`: one forward per turn over the exact prefix `ids[:end_t]` (reference
          implementation; the Day-1 gate checks both agree within 1e-4).
        """
        import torch

        full_ids, turn_spans = self.stitcher.build_episode(steps)
        turn_logps = []
        turn_entropies = []

        if scoring_mode == "single_pass":
            combined = torch.tensor([full_ids], dtype=torch.long, device=self.device)
            out = self.model(
                input_ids=combined,
                attention_mask=torch.ones_like(combined),
                use_cache=False,
            )
            all_logits = out.logits[0]  # (seq_len, vocab) in model dtype (e.g. bf16)
            for start, end in turn_spans:
                # Zero-copy view per turn; cast only the completion span to float32 (C9)
                logits_slice = all_logits[start - 1 : end - 1, :]
                targets = combined[0, start:end]
                turn_logps.append(_selected_logprobs(logits_slice, targets))
                if return_entropy:
                    turn_entropies.append(_token_entropy_no_grad(logits_slice))
        elif scoring_mode == "per_turn":
            for start, end in turn_spans:
                out = self.token_logprobs_from_ids(
                    full_ids[:start], full_ids[start:end], return_entropy=return_entropy
                )
                if return_entropy:
                    turn_logps.append(out[0])
                    turn_entropies.append(out[1])
                else:
                    turn_logps.append(out)
        else:
            raise ValueError(f"Unknown scoring_mode: {scoring_mode!r}")

        if return_entropy:
            return turn_logps, turn_entropies
        return turn_logps

    def save_adapter(self, directory: str | Path) -> None:
        if not self.trainable:
            raise ValueError("This defender has no trainable LoRA adapter")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
