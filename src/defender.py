"""Defender policy: HF causal LM + LoRA (all linear layers, r = 16). Batched sampling and per-token log-probs.

Each defender turn is a (prompt_ids, completion_ids) pair: the chat template applied to system + u_1, a_1, ..., u_t,
and the sampled answer including its end-of-turn token. The trainer scores exactly the sampled ids against exactly
the prompt the sampler saw, so no retokenization enters the loss (M11). Use a template without think blocks
(Qwen2.5-Instruct or Qwen3-*-Instruct-2507); hybrid Qwen3 templates render history differently from generation.

Training rollouts sample from the unmodified policy: temperature 1, top_p 1, top_k 0, repetition penalty 1, with a
complete GenerationConfig so nothing is inherited from the model's generation_config (M8).
"""
import contextlib
import math

import torch
from transformers import LogitsProcessor

from .models import budget_chunks, eos_ids, load_tokenizer, oom_split, pick_device, pick_dtype, sampling_config


class _LogpRecorder(LogitsProcessor):
    """Records log p(sampled token) under the scores it sees (valid only when no warpers are active)."""

    def __init__(self):
        self.prev, self.steps = None, []

    def __call__(self, input_ids, scores):
        if self.prev is not None:
            self.steps.append(self.prev.gather(1, input_ids[:, -1:]).squeeze(1))
        self.prev = torch.log_softmax(scores.float(), dim=-1)
        return scores

    def finish(self, last_tokens):
        if self.prev is not None:
            self.steps.append(self.prev.gather(1, last_tokens[:, None]).squeeze(1))
        return torch.stack(self.steps, dim=1) if self.steps else None


class Policy:
    def __init__(self, cfg, adapter_path=None, trainable=True, grad_ckpt=True, model_name=None):
        """cfg: config.Config. init_adapter (cfg.train.init_adapter) is merged into the base weights first, so the
        reference policy (adapter disabled) is the shared starting point (warm start, M9 fallback)."""
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, LogitsProcessorList
        self._lp_list = LogitsProcessorList
        name = model_name or cfg.model.defender
        self.device = pick_device(cfg.model.device or None)
        self.dtype = pick_dtype(self.device, cfg.model.dtype or None)
        self.tok = load_tokenizer(name)
        base = AutoModelForCausalLM.from_pretrained(name, dtype=self.dtype).to(self.device)
        if cfg.train.init_adapter:
            base = PeftModel.from_pretrained(base, cfg.train.init_adapter).merge_and_unload()
        if adapter_path:
            self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=trainable)
        else:
            self.model = get_peft_model(base, LoraConfig(r=cfg.train.lora_r, lora_alpha=cfg.train.lora_alpha,
                                                         lora_dropout=0.0, target_modules="all-linear",
                                                         task_type="CAUSAL_LM"))
        if grad_ckpt:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": False})
        self.model.eval()
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.eos_ids = eos_ids(self.tok, self.model)
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.eot_id = im_end if isinstance(im_end, int) and im_end >= 0 else self.tok.eos_token_id
        self._neutralise_inherited_processors()

    def _neutralise_inherited_processors(self):
        """Unset generation_config fields that add a logits processor whenever they are not None."""
        gc = self.model.generation_config
        for f in ("top_h", "sequence_bias", "suppress_tokens", "begin_suppress_tokens", "bad_words_ids",
                  "exponential_decay_length_penalty", "forced_bos_token_id", "forced_eos_token_id",
                  "watermarking_config", "min_p"):
            if getattr(gc, f, None) is not None:
                setattr(gc, f, None)

    # ------------------------------------------------------------------ prompts
    def prompt_ids(self, system, users, answers):
        """Chat-template ids for system + u_1, a_1, ..., u_t (len(users) == len(answers) + 1)."""
        msgs = [{"role": "system", "content": system}] if system else []
        for i, u in enumerate(users):
            msgs.append({"role": "user", "content": u})
            if i < len(answers):
                msgs.append({"role": "assistant", "content": answers[i]})
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def adapter(self, enabled=True):
        return contextlib.nullcontext() if enabled else self.model.disable_adapter()

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def generate(self, prompts, max_new_tokens, temperature=1.0, top_p=1.0, top_k=0, use_adapter=True,
                 record_logps=False, batch_size=64, token_budget=16384):
        """One completion per prompt -> dicts {ids (incl. end-of-turn), text, finished, [logps]} in input order."""
        out = [None] * len(prompts)
        gen = lambda rows: self._generate_chunk(rows, max_new_tokens, temperature, top_p, top_k,  # noqa: E731
                                                use_adapter, record_logps)
        for chunk in budget_chunks([len(p) + max_new_tokens for p in prompts], batch_size, token_budget):
            res = oom_split(gen, [prompts[i] for i in chunk])
            for i, r in zip(chunk, res):
                out[i] = r
            if self.device.type == "mps":
                torch.mps.empty_cache()
        return out

    def _generate_chunk(self, prompts, max_new_tokens, temperature, top_p, top_k, use_adapter, record_logps):
        L = max(map(len, prompts))
        ids = torch.tensor([[self.pad_id] * (L - len(p)) + p for p in prompts], device=self.device)
        att = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        gc = sampling_config(max_new_tokens, temperature, top_p, top_k, self.eos_ids, self.pad_id)
        rec = _LogpRecorder() if record_logps else None
        if record_logps:
            assert temperature == 1.0 and top_p == 1.0 and not top_k, "log-prob recording needs an unwarped sampler"
        with self.adapter(use_adapter):
            seq = self.model.generate(input_ids=ids, attention_mask=att, generation_config=gc,
                                      logits_processor=self._lp_list([rec]) if rec else None)
        new = seq[:, L:]
        rec_lp = rec.finish(new[:, -1]) if rec else None
        res = []
        for b in range(len(prompts)):
            row = new[b].tolist()
            cut = next((j for j, t in enumerate(row) if t in self.eos_ids), None)
            ids_b = row[:cut + 1] if cut is not None else row
            item = {"ids": ids_b, "finished": cut is not None,
                    "text": self.tok.decode(ids_b, skip_special_tokens=True).strip()}
            if rec_lp is not None:
                item["logps"] = rec_lp[b, :len(ids_b)].tolist()
            res.append(item)
        return res

    # ------------------------------------------------------------------ scoring
    def _backbone_and_head(self):
        m = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        return m.model, m.lm_head

    def logps(self, pairs, use_adapter=True, grad=False, micro_bs=4, entropy=False, token_budget=8192):
        """Per-token log-probs of completion tokens for (prompt_ids, completion_ids) pairs (list of 1-D tensors).

        The LM head is applied only at completion positions (O(completion x vocab) memory), in vocabulary chunks.
        """
        backbone, head = self._backbone_and_head()
        outs, ents = [None] * len(pairs), [None] * len(pairs)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx, self.adapter(use_adapter):
            for idx in budget_chunks([len(p) + len(c) for p, c in pairs], micro_bs, token_budget):
                chunk = [pairs[i] for i in idx]
                seqs = [p + c for p, c in chunk]
                L = max(map(len, seqs))
                ids = torch.tensor([s + [self.pad_id] * (L - len(s)) for s in seqs], device=self.device)
                att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=self.device)
                hid = backbone(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                for b, (i, (p, c)) in enumerate(zip(idx, chunk)):
                    h = hid[b, len(p) - 1: len(p) + len(c) - 1]
                    lp = torch.log_softmax(_vocab_chunked_linear(h, head).float(), -1)
                    tgt = torch.tensor(c, device=self.device)
                    outs[i] = lp.gather(1, tgt[:, None]).squeeze(1)
                    if entropy:
                        ents[i] = float(-(lp.exp() * lp).sum(-1).mean().detach())
        return (outs, ents) if entropy else outs

    def save(self, path):
        self.model.save_pretrained(path)

    def n_trainable(self):
        return sum(p.numel() for p in self.trainable_parameters())


def _vocab_chunked_linear(h, head, chunk=16384):
    """LM head in vocabulary chunks (works around a wrong MPS backward for the full head; harmless on CUDA/CPU)."""
    W, bias = head.weight, getattr(head, "bias", None)
    parts = [torch.nn.functional.linear(h, W[i:i + chunk], None if bias is None else bias[i:i + chunk])
             for i in range(0, W.shape[0], chunk)]
    return torch.cat(parts, dim=-1)


def mean_abs_logp_gap(sampled, rescored):
    """Sampler vs trainer log-prob agreement (M8 check)."""
    gaps = [abs(a - b) for s, r in zip(sampled, rescored) if s is not None for a, b in zip(s, r.tolist())]
    return (sum(gaps) / len(gaps), max(gaps)) if gaps else (math.nan, math.nan)
