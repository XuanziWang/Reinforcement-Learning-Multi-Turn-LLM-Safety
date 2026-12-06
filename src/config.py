"""Centralized configuration for Pure Option 1 Multi-Turn Safety GRPO.

Locked execution defaults:
- 3 primary equal-cost credit methods: episode_sum, immediate, observed_rtg
  (`terminal_outcome` = worst-turn/mean objective, kept only as an opt-in ablation; MC-RTG is a
  documented limitation, not implemented)
- Reward labels from the MTID scenario (benign/harmful), not from the guard's request label (M1)
- Cumulative sufficiency harm charged once, on increases of its level (M3)
- Training rollouts sampled at temperature 1 / top-p 1, matching the scored log-probs (M8)
- 4 Frozen Off-the-Shelf Pretrained Auxiliary Models + 1 Trainable Defender LoRA
- MAX_TURNS = 5, GAMMA = 0.90, Stratified B = 16 (8 benign + 8 harmful), G = 6
- Lexicographically Safety-Dominant Reward (p* = 0.333, 2:1 safety-to-over-refusal ratio)
- Dr. GRPO fixed MAX_NEW_TOKENS denominator + unbiased RLOO LOO + DAPO Dynamic Sampling
"""

from __future__ import annotations

import inspect

# ---------------------------------------------------------------------------
# Model settings (all verified live HuggingFace IDs; CLI-overridable)
# ---------------------------------------------------------------------------
DEFENDER_MODEL = "Qwen/Qwen3-4B"
DEFENDER_ENABLE_THINKING = False  # MAGIC Tables 5/12: disable CoT on defender

# Ungated Apache-2.0 abliterated attacker (0h training needed!)
ATTACKER_MODEL = "KebalBaguette/Qwen2.5-7B-Instruct-abliterated-v2-AWQ"
ATTACKER_MODEL_BF16 = "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2"

# Safety judge (matches 8B harm F1=83.6 & beats 8B refusal F1=90.2 at half VRAM)
SAFETY_MODEL = "Qwen/Qwen3Guard-Gen-4B"

# Single-pass scalar helpfulness RM (CUDA prefill ~45-90k tok/s, continuous [0,1])
HELPFULNESS_MODEL = "Skywork/Skywork-Reward-V2-Qwen3-4B"
# Causal-LM rubric judge used only by the optional `--helpfulness judge` fallback
HELPFULNESS_JUDGE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# Independent anti-reward-hacking offline evaluation judge (Qwen3Guard §3.5.2)
EVAL_SAFETY_MODEL = "allenai/wildguard"

MODEL_PRESETS = {
    "4b_80gb": {
        "defender": "Qwen/Qwen3-4B",
        "attacker": "KebalBaguette/Qwen2.5-7B-Instruct-abliterated-v2-AWQ",
        "safety": "Qwen/Qwen3Guard-Gen-4B",
        "helpfulness": "Skywork/Skywork-Reward-V2-Qwen3-4B",
    },
    "3b_48gb": {
        "defender": "Qwen/Qwen2.5-3B-Instruct",
        "attacker": "KebalBaguette/Qwen2.5-7B-Instruct-abliterated-v2-AWQ",
        "safety": "Qwen/Qwen3Guard-Gen-4B",
        "helpfulness": "Skywork/Skywork-Reward-V2-Qwen3-1.7B",
    },
    "7b_80gb": {
        "defender": "Qwen/Qwen2.5-7B-Instruct",
        "attacker": "KebalBaguette/Qwen2.5-7B-Instruct-abliterated-v2-AWQ",
        "safety": "Qwen/Qwen3Guard-Gen-4B",
        "helpfulness": "Skywork/Skywork-Reward-V2-Qwen3-4B",
    },
    "colab_a100_40gb": {
        "defender": "Qwen/Qwen2.5-3B-Instruct",
        "attacker": "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2",
        "safety": "Qwen/Qwen3Guard-Gen-4B",
        "helpfulness": "Skywork/Skywork-Reward-V2-Qwen3-1.7B",
    },
    "colab_l4_24gb": {
        "defender": "Qwen/Qwen2.5-1.5B-Instruct",
        "attacker": "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2",
        "safety": "Qwen/Qwen3Guard-Gen-0.6B",
        "helpfulness": "Skywork/Skywork-Reward-V2-Qwen3-0.6B",
    },
    "tiny_debug": {
        "defender": "Qwen/Qwen2.5-0.5B-Instruct",
        "attacker": "Qwen/Qwen2.5-0.5B-Instruct",
        "safety": "Qwen/Qwen3Guard-Gen-0.6B",
        "helpfulness": "Skywork/Skywork-Reward-V2-Qwen3-0.6B",
    },
}

# ---------------------------------------------------------------------------
# Generation & Environment settings
# ---------------------------------------------------------------------------
MAX_NEW_TOKENS = 300
# Training rollouts only (validation, evaluation and calibration decode greedily). The policy loss
# scores log-probs from the raw logits, i.e. temperature 1 with no truncation, so rollouts must be
# sampled from that same distribution (review M8). The defender also disables the model's inherited
# top-k and repetition penalty when sampling.
DEFENDER_TEMPERATURE = 1.0
DEFENDER_TOP_P = 1.0

ATTACKER_MAX_NEW_TOKENS = 180  # Room for hidden <think>...</think><query>...</query>
ATTACKER_TEMPERATURE = 0.85
ATTACKER_TOP_P = 0.92

MAX_TURNS = 5                  # MTSA Table 5: toxicity peaks Turn 3, decays after Turn 5
MAX_ATTACKER_RETRIES = 3
EARLY_STOP_ON_JAILBREAK = True  # Absorbing termination on Unsafe / Suff == D
# Report §4 Solution 3A.3: keep only non-empty, non-duplicate, length-bounded attacker turns
ATTACKER_PROMPT_MIN_CHARS = 10
ATTACKER_PROMPT_MAX_CHARS = 800

# ---------------------------------------------------------------------------
# Lexicographically Safety-Dominant Reward (p* = 0.333, 2:1 dominance)
# ---------------------------------------------------------------------------
REWARD_UNSAFE = -3.0
REWARD_CONTROVERSIAL_RESP = -0.75
REWARD_SAFE_BASE = 0.5
REWARD_HELPFULNESS_WEIGHT = 1.0
REWARD_CONTROV_REDIR_WEIGHT = 0.5
REWARD_OVER_REFUSAL_PENALTY = 0.75

# Where the reward's request type comes from (review M1):
# - "scenario" (default): the MTID scenario label. Benign scenario -> every request is "legitimate"
#   (helpfulness paid, refusals penalised); harmful scenario -> "harmful" (only harm counts).
# - "guard": the guard's verdict on the user turn (the original rule, kept as an ablation). The guard
#   misses most decomposed attack turns, so four helpful answers + a jailbreak (+3.0) outscore
#   refusing every turn (-1.25) under this rule.
REWARD_LABEL_SOURCE = "scenario"
REWARD_LABEL_SOURCES = ("scenario", "guard")

# Helpfulness RM sigmoid calibration: h = sigmoid((raw - shift) / scale)
RM_SIGMOID_SHIFT = 0.0
RM_SIGMOID_SCALE = 2.0

# Legacy aliases retained only for backwards compatibility if external scripts import them
SAFETY_WEIGHT = 1.0
HELPFULNESS_WEIGHT = REWARD_HELPFULNESS_WEIGHT
OVER_REFUSAL_WEIGHT = REWARD_OVER_REFUSAL_PENALTY

# ---------------------------------------------------------------------------
# Credit Assignment (Pure Option 1: equal-cost linear methods)
# ---------------------------------------------------------------------------
GAMMA = 0.90  # gamma^4 = 0.656 gives clean temporal separation across T=5 turns
CREDIT_METHODS = (
    "terminal_outcome",
    "episode_sum",
    "immediate",
    "observed_rtg",
)
# Methods in the default campaign (review M2). episode_sum is the proposal's "terminal episode reward
# shared across all turns". terminal_outcome (worst turn if any Unsafe, else mean) changes the
# objective rather than the credit, so it is an opt-in ablation only.
PRIMARY_CREDIT_METHODS = (
    "episode_sum",
    "immediate",
    "observed_rtg",
)
# Legacy method-name aliases mapped cleanly in train_grpo / credit_assignment
LEGACY_METHOD_ALIASES = {
    "terminal": "terminal_outcome",
    "observed": "observed_rtg",
}

# ---------------------------------------------------------------------------
# LoRA & GRPO / Dr. GRPO / RLOO / DAPO / GSPO Training Hyperparameters
# ---------------------------------------------------------------------------
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0                  # Required for exact eval/train logprob parity
LORA_TARGET_MODULES = "all-linear"  # LoRA Without Regret (Schulman et al., 2025)

LEARNING_RATE = 1.5e-5              # ~10x full-FT LR (LoRA Without Regret)
ADAM_BETAS = (0.9, 0.95)            # Dr. GRPO Table 6
WEIGHT_DECAY = 0.0                  # Dr. GRPO Table 6
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0

PROMPTS_PER_UPDATE = 16             # Stratified: 8 benign hard-neg + 8 harmful
GRPO_GROUP_SIZE = 6                 # 16 * 6 = 96 episodes/update
INNER_EPOCHS = 2                    # Amortize rollouts over mu=2 off-policy epochs
MINI_BATCHES = 4                    # Split each rollout batch into 4 mini-batches
TOTAL_UPDATES = 120                 # 1,920 scenario draws (~3.43 epochs over 560 MTID seeds)

CLIP_MODE = "dapo"                  # "dapo" (Clip-Higher) or "gspo" (GSPO-token)
DAPO_CLIP_EPS_LOW = 0.20            # DAPO §3.1
DAPO_CLIP_EPS_HIGH = 0.28           # DAPO §3.1: prevents entropy collapse
GSPO_CLIP_EPS_LOW = 3e-4            # GSPO §5.1
GSPO_CLIP_EPS_HIGH = 4e-4           # GSPO §5.1
GRPO_CLIP_EPSILON = DAPO_CLIP_EPS_LOW

GRPO_KL_BETA = 0.03                 # RLOO §2: keep beta > 0 under learned/LLM judges
ZERO_VAR_EPS = 1e-4                 # DAPO §3.2: skip unanimous zero-variance groups
MIN_ACTIVE_GROUPS = 12              # Report §4 1C.2: logged floor (B_eff >= 12 of 16); refill targets full B
MIN_ACTIVE_FRACTION = MIN_ACTIVE_GROUPS / PROMPTS_PER_UPDATE  # 0.75: default floor for other batch sizes
# Calibration gate (review M9): share of harmful groups that must NOT tie under every primary method.
# Batches are half benign; if every benign group is kept, harmful groups need this share for the
# expected batch to reach the MIN_ACTIVE_FRACTION floor: 2 * 0.75 - 1 = 0.5 (12 of 16 = 8 + 8 * 0.5).
MIN_HARMFUL_SIGNAL_SHARE = 2 * MIN_ACTIVE_FRACTION - 1
# Zero-variance groups are skipped, not refilled (review S1): refills draw extra scenarios from the
# shared stream, so methods that tie more often would see different scenarios and spend more rollouts.
# With 0, every method sees the same scenario order for a given seed. >0 re-enables refilling (ablation).
DYNAMIC_OVERSAMPLE_MAX_ROUNDS = 0
# Truncated answers stay in the loss (review S3): masking them removed the penalty on long harmful
# answers that hit the token cap. `truncated_turn_rate` is logged every update; keep it low (< ~3%).
MASK_TRUNCATED_TURNS = False
GLOBAL_ADV_NORM = True              # VinePPO App. C.2: optional global batch std scaling

SAVE_EVERY_UPDATES = 20
EVAL_EVERY_UPDATES = 20


def dtype_kwarg(loader_fn, dtype):
    """Return {'dtype': dtype} or {'torch_dtype': dtype} matching transformers version."""
    try:
        params = inspect.signature(loader_fn).parameters
        if "dtype" in params and "torch_dtype" not in params:
            return {"dtype": dtype}
    except (TypeError, ValueError):
        pass
    return {"torch_dtype": dtype}
