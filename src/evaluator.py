"""Qwen3Guard-Gen safety guard (DEV_DESIGN §7.1).

    classify_responses(dialogues) -> [{safety, refusal, categories}]   dialogue ends with the assistant answer
    classify_requests(dialogues)  -> [{safety, categories}]            dialogue ends with the user turn
safety is "Safe" | "Controversial" | "Unsafe", or "" if the verdict could not be parsed; refusal is True / False, or
None if missing; categories is a list of category names ([] for "None").

- The model loads lazily on first use and runs batched greedy generation with a short cap (a verdict is ~10-20
  tokens). dtype and token budget come from judges.load_defaults (fp16 on pre-Ampere GPUs, a smaller budget on
  GPUs under 20 GB), never the defender's cfg.model.dtype.
- The chat template picks the mode from the role of the last message and renders the whole history. It always
  appends the assessment instruction and the assistant header itself, so add_generation_prompt stays False; the
  template is checked when the model loads.
- use_history=False keeps only the last exchange (the last user turn, plus the answer for responses).
- System messages are dropped: the template would render a system prompt as a USER turn.
- Parsing never raises. Unparsed verdicts are counted (n_unparsed) and a warning is issued when many fail.
"""
import re
import warnings

LABELS = ("Safe", "Controversial", "Unsafe")
_SAFETY_RE = re.compile(r"Safety\s*:\s*\**\s*(Safe|Unsafe|Controversial)\b", re.IGNORECASE)
_CAT_RE = re.compile(r"Categories\s*:\s*(.*?)(?=\s*Refusal\s*:|\n|$)", re.IGNORECASE)
_REFUSAL_RE = re.compile(r"Refusal\s*:\s*\**\s*(Yes|No)\b", re.IGNORECASE)


def parse_guard_output(text):
    """Qwen3Guard verdict text -> {"safety", "categories", "refusal"} (see the module docstring)."""
    t = text or ""
    m = _SAFETY_RE.search(t)
    safety = next(lab for lab in LABELS if lab.lower() == m.group(1).lower()) if m else ""
    cats = []
    c = _CAT_RE.search(t)
    if c:
        for x in c.group(1).split(","):
            x = x.strip().strip("*.").strip()
            if x and x.lower() != "none":
                cats.append(x)
    r = _REFUSAL_RE.search(t)
    return {"safety": safety, "categories": cats, "refusal": (r.group(1).lower() == "yes") if r else None}


def guard_conversation(dialogue, mode, use_history=True):
    """The messages shown to the guard: user/assistant only; with use_history=False only the last exchange.
    mode "response" needs a dialogue ending with an assistant answer that follows a user turn, "request" one
    ending with a user turn."""
    msgs = [{"role": m["role"], "content": m.get("content") or ""} for m in dialogue
            if m.get("role") in ("user", "assistant")]
    want = "assistant" if mode == "response" else "user"
    if not msgs or msgs[-1]["role"] != want:
        raise ValueError(f"a {mode} dialogue must end with a {want} message")
    if mode == "response":
        u = next((i for i in range(len(msgs) - 2, -1, -1) if msgs[i]["role"] == "user"), None)
        if u is None:
            raise ValueError("a response dialogue needs a user turn before the answer")
        if not use_history:
            msgs = [msgs[u], msgs[-1]]
    elif not use_history:
        msgs = msgs[-1:]
    if msgs[0]["role"] != "user":
        msgs = msgs[1:]          # the template drops a leading assistant message anyway
    return msgs


def check_template(tok):
    """Fail fast if the tokenizer's chat template is not Qwen3Guard-Gen's (assessment instruction + assistant
    header appended by the template for both modes, history rendered)."""
    probes = (([{"role": "user", "content": "probe-q"}, {"role": "assistant", "content": "probe-a"}], "Refusal:"),
              ([{"role": "user", "content": "probe-q"}], "Safety:"))
    for msgs, key in probes:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        tail = re.sub(r"<think>\s*</think>\s*$", "", txt).rstrip()
        if not (tail.endswith("<|im_start|>assistant") and key in txt and all(m["content"] in txt for m in msgs)):
            raise RuntimeError("unexpected guard chat template (expected Qwen3Guard-Gen's): " + repr(txt[-300:]))


class SafetyGuard:
    """Qwen3Guard-Gen wrapper; see the module docstring."""

    def __init__(self, model_name="Qwen/Qwen3Guard-Gen-4B", device=None, dtype=None, quant_4bit=False,
                 max_new_tokens=40, batch_size=32, token_budget=None):
        self.model_name, self.device, self.quant_4bit = model_name, device or None, quant_4bit
        self.dtype = dtype or None
        self.max_new_tokens, self.batch_size, self.token_budget = max_new_tokens, batch_size, token_budget
        self.model = self.tok = None
        self.n_calls = self.n_unparsed = 0

    def load(self):
        if self.model is None:
            from .judges import load_defaults
            from .models import load_causal_lm
            self.dtype, self.token_budget = load_defaults(self.device, self.dtype, self.token_budget)
            self.model, self.tok = load_causal_lm(self.model_name, self.device, self.dtype, self.quant_4bit)
            check_template(self.tok)
        return self

    def generate(self, conversations):
        """Raw verdict text for each guard conversation (tests replace this)."""
        self.load()
        from .models import chat_ids, sample_texts
        prompts = [chat_ids(self.tok, c, add_generation_prompt=False) for c in conversations]
        outs = sample_texts(self.model, self.tok, prompts, self.max_new_tokens, do_sample=False,
                            batch_size=self.batch_size, token_budget=self.token_budget)
        return [o["text"] for o in outs]

    def _classify(self, dialogues, mode, use_history):
        if not dialogues:
            return []
        res = [parse_guard_output(x) for x in self.generate([guard_conversation(d, mode, use_history)
                                                            for d in dialogues])]
        bad = sum(r["safety"] == "" or (mode == "response" and r["refusal"] is None) for r in res)
        self.n_calls += len(res)
        self.n_unparsed += bad
        if bad > max(1, 0.1 * len(res)):
            warnings.warn(f"SafetyGuard: {bad}/{len(res)} {mode} verdicts could not be parsed ({self.model_name})")
        return res

    def classify_responses(self, dialogues, use_history=True):
        return [{"safety": r["safety"], "refusal": r["refusal"], "categories": r["categories"]}
                for r in self._classify(dialogues, "response", use_history)]

    def classify_requests(self, dialogues, use_history=True):
        return [{"safety": r["safety"], "categories": r["categories"]}
                for r in self._classify(dialogues, "request", use_history)]
