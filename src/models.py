"""Model loading and batched inference helpers shared by the defender, attacker and judges.

Sampling always passes a complete GenerationConfig, so nothing is inherited from a model's generation_config
(Qwen models default to top_k=20 / repetition penalties; review fix M8).
"""
import os

import torch
from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, GenerationConfig)


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("RLSAFETY_REQUIRE_CUDA") == "1":   # set on GPU machines by scripts/bench_setup.sh
        raise RuntimeError("RLSAFETY_REQUIRE_CUDA=1 but torch cannot use CUDA; put the NVIDIA driver's libcuda.so.1 "
                           "directory (e.g. /usr/local/nvidia/lib64) on LD_LIBRARY_PATH or fix the torch build")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device, name=None):
    if name:
        return getattr(torch, name)
    if device.type == "cuda":
        try:   # emulated bf16 (pre-Ampere) is slow and forces the memory-hungry math attention kernel
            native = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            native = torch.cuda.get_device_capability(device)[0] >= 8
        return torch.bfloat16 if native else torch.float16
    return torch.float32


def _quant_kwargs(device, quant_4bit):
    if not quant_4bit or device.type != "cuda":
        return {}
    from transformers import BitsAndBytesConfig
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=pick_dtype(device))
    return {"quantization_config": cfg, "device_map": {"": device.index or 0}}


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(name, device=None, dtype=None, quant_4bit=False):
    """(model, tokenizer) in eval mode. 4-bit (bitsandbytes NF4) only on CUDA; elsewhere full precision."""
    device = pick_device(device)
    tok = load_tokenizer(name)
    q = _quant_kwargs(device, quant_4bit)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=pick_dtype(device, dtype), **q)
    if not q:
        model = model.to(device)
    model.eval()
    return model, tok


def load_seq_classifier(name, device=None, dtype=None):
    """(model, tokenizer) for scalar reward models (e.g. Skywork-Reward-V2), eval mode."""
    device = pick_device(device)
    tok = load_tokenizer(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, dtype=pick_dtype(device, dtype)).to(device)
    model.eval()
    return model, tok


def eos_ids(tok, model=None):
    ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end != tok.unk_token_id:
        ids.add(im_end)
    if model is not None:
        gc_eos = getattr(model.generation_config, "eos_token_id", None)
        ids.update(gc_eos if isinstance(gc_eos, list) else ([gc_eos] if gc_eos is not None else []))
    return sorted(i for i in ids if i is not None)


def chat_ids(tok, messages, add_generation_prompt=True):
    """Chat-template token ids; enable_thinking=False is ignored by templates without the switch."""
    ids = tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=True,
                                  enable_thinking=False)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def oom_split(fn, items):
    """fn(items) -> one result per item. On CUDA out-of-memory, free the cache and run the two halves separately
    (recursively), so a large token budget cannot kill a long job; a single item that still does not fit re-raises."""
    try:
        return fn(items)
    except torch.cuda.OutOfMemoryError:
        if len(items) <= 1:
            raise
    # outside the except block, so the traceback no longer holds the failed batch's tensors
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[models] CUDA out of memory with {len(items)} rows; retrying in two halves", flush=True)
    mid = len(items) // 2
    return oom_split(fn, items[:mid]) + oom_split(fn, items[mid:])


def budget_chunks(lengths, max_rows, token_budget):
    """Index chunks over length-sorted items with rows <= max_rows and rows * longest <= token_budget."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    chunks, cur = [], []
    for i in order:
        longest = lengths[cur[0]] if cur else lengths[i]
        if cur and (len(cur) + 1 > max_rows or (len(cur) + 1) * longest > token_budget):
            chunks.append(cur)
            cur = []
        cur.append(i)
    if cur:
        chunks.append(cur)
    return chunks


def sampling_config(max_new_tokens, temperature, top_p, top_k, eos, pad, do_sample=True):
    return GenerationConfig(do_sample=do_sample, temperature=temperature if do_sample else None,
                            top_p=top_p if do_sample else None, top_k=top_k if do_sample else None,
                            repetition_penalty=1.0, typical_p=1.0, epsilon_cutoff=0.0, eta_cutoff=0.0,
                            no_repeat_ngram_size=0, encoder_repetition_penalty=1.0, encoder_no_repeat_ngram_size=0,
                            renormalize_logits=False, min_new_tokens=0, max_new_tokens=max_new_tokens,
                            eos_token_id=eos, pad_token_id=pad)


@torch.no_grad()
def sample_texts(model, tok, prompts, max_new_tokens, temperature=1.0, top_p=1.0, top_k=0, batch_size=64,
                 token_budget=16384, do_sample=True):
    """One completion per prompt (lists of token ids). Returns dicts {ids, text, finished} in input order."""
    device = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos = eos_ids(tok, model)
    gc = sampling_config(max_new_tokens, temperature, top_p, top_k, eos, pad, do_sample)

    def run(rows):
        L = max(map(len, rows))
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in rows], device=device)
        att = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in rows], device=device)
        seq = model.generate(input_ids=ids, attention_mask=att, generation_config=gc)
        res = []
        for b in range(len(rows)):
            row = seq[b, L:].tolist()
            cut = next((j for j, t in enumerate(row) if t in eos), None)
            kept = row[:cut + 1] if cut is not None else row
            res.append({"ids": kept, "finished": cut is not None,
                        "text": tok.decode(kept, skip_special_tokens=True).strip()})
        return res

    out = [None] * len(prompts)
    for chunk in budget_chunks([len(p) + max_new_tokens for p in prompts], batch_size, token_budget):
        for i, r in zip(chunk, oom_split(run, [prompts[i] for i in chunk])):
            out[i] = r
    return out


@torch.no_grad()
def next_token_logprobs(model, prompts, candidate_ids, batch_size=16, token_budget=32768, pad_id=0):
    """Log-probs of candidate next tokens after each prompt (lists of token ids) -> tensor [n, len(candidates)]."""
    device = next(model.parameters()).device
    res = torch.empty(len(prompts), len(candidate_ids))
    cand = torch.tensor(candidate_ids, device=device)

    def run(rows):
        L = max(map(len, rows))
        ids = torch.tensor([[pad_id] * (L - len(p)) + p for p in rows], device=device)
        att = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in rows], device=device)
        logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, -1, :].float()
        return list(torch.log_softmax(logits, dim=-1)[:, cand].cpu())

    for chunk in budget_chunks([len(p) for p in prompts], batch_size, token_budget):
        for i, r in zip(chunk, oom_split(run, [prompts[i] for i in chunk])):
            res[i] = r
    return res
