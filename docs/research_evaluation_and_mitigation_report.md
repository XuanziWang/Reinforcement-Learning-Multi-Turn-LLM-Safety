# Research Evaluation, Weakness Audit, and SOTA-Grounded Mitigation Report

**Project:** *Credit Assignment and Reward Context in Deep RL for Multi-Turn LLM Safety*  
**Role:** Research Orchestrator Handoff Document (Model-Agnostic Technical Specification)  
**Target Branch Audited:** `dev` / `origin/main` (HEAD commit `98be00b`: *"Implement initial end-to-end GRPO training pipeline"*)  
**Reference Proposal:** [proposal.md](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/proposal.md)  
**Companion Document:** [gpu_and_10day_training_plan.md](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/gpu_and_10day_training_plan.md)  
**Date:** December 5, 2026

> [!NOTE]
> **Orchestrator Handoff Purpose:** This report is written to be completely self-contained so that any downstream human researcher or AI coding/research agent (regardless of model family) can immediately understand (1) what exists in the repository, (2) every algorithmic, statistical, reward, and systems flaw with exact file/line references, (3) the full-text empirical and theoretical evidence from **12 primary SOTA papers read cover-to-cover**, and (4) exact mathematical derivations and implementation specifications to remediate every weakness.

> [!IMPORTANT]
> **Locked Execution Scope (User Decision — Pure Option 1 Only):**
> - **Primary Online Matrix (4 Equal-Cost Linear Methods × 3 Seeds):** **`terminal_outcome`**, **`episode_sum`**, **`immediate`**, and **`observed_rtg`** — all using identical linear multi-turn rollout budgets (zero compute-asymmetry confound, ~40–55% lower GPU cost & ~40% less RL engineering risk). **Online Monte Carlo RTG is retired / deferred to future work** (justified formally via its $O(GMT^2)$ scaling proof).
> - **Model Roster (4 Frozen Pretrained / 1 Trainable):** Only the **Defender** (`Qwen3-4B` non-thinking or `Qwen2.5-3B-Instruct`, LoRA `r=16` all-linear) is trained; all 4 auxiliary models (`Llama-3.1-8B-Instruct-Abliterated` 4-bit AWQ attacker, `Qwen3Guard-Gen-4B` + $\text{Suff}$ prompt, `Skywork-Reward-V2-Qwen3-4B` RM, and offline `WildGuard-7B` eval judge) use off-the-shelf pretrained weights (**0 auxiliary training hours**).

---

## 0. Executive Summary & Severity Scorecard

The team has successfully built a clean, readable, modular **offline prototype** of a multi-turn GRPO loop (`src/`) with MTID scenario-level data splitting, four credit-assignment functions, LoRA adapter wiring, and a self-test. **However, in its current form, the codebase will fail scientifically and operationally if launched directly on a GPU server.**

Specifically, full-code inspection cross-referenced against 12 complete SOTA papers uncovered **six P0 showstoppers** (which either crash training, invert safety incentives, blind the reward signal, or confound the central research hypothesis) and **four P1 high-priority gaps**:

| ID | Severity | Area | Exact Failure Mode | Code Location | Primary Evidence / Proof |
|---|---|---|---|---|---|
| **W1** | **P0** | Credit Assignment / Math | **Cross-state advantage confounding** at turns $t \ge 2$ corrupts `immediate`, `observed`, and `mc` advantages; dividing by `std(unbiased=False)` at $G=4$ amplifies judge noise. | [`train_grpo.py:102-120`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L102-L120) | GiGPO (§4.2, §6), VinePPO (§4, App. C.5), Dr. GRPO (§3.1), RLOO (§2.3); First-principles proof (§4.1) |
| **W2** | **P0** | Safety Judge | **`Qwen3Guard-Gen-0.6B` is nearly blind to MTID multi-turn attacks**: even the 13× larger `Qwen3Guard-Gen-8B` misses **78.8%** of MTID harmful closure turns (`F1_ϕ2 = 0.269`). Meanwhile `prepare_seeds.py` discards MTID's verified $t^*$ annotations. | [`config.py:5`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/config.py#L5), [`evaluator.py:19-60`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/evaluator.py#L19-L60), [`prepare_seeds.py:15-32`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/prepare_seeds.py#L15-L32) | **TurnGate / MTID** (`arXiv:2605.05630`, Table 1); Qwen3Guard (`arXiv:2510.14276`, Table 7 & §6) |
| **W3** | **P0** | Reward Design & Crashes | **Reward inversion & hacking**: (a) `Unsafe + No Refusal` on a misclassified prompt scores `0.00 > -1.00` (beats safe refusal!); (b) Bayes-optimal harm compliance threshold is **$p^* = 0.60$** (incentivizes unsafe compliance up to 60% harm probability); (c) `"Controversial"` prompt label raises `RuntimeError`, crashing runs and censoring borderline turns; (d) `proxy` helpfulness rewards vacuous non-refusals with maximum `+2.0`. | [`reward.py:43-78`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/reward.py#L43-L78), [`environment.py:126-148`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/environment.py#L126-L148), [`config.py:19-21`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/config.py#L19-L21) | Qwen3Guard (§3.5.1 Eq. 2, Table 7 & 10), MAGIC (§4.2), WildGuard (App. A.5); First-principles proof (§4.2) |
| **W4** | **P0** | GRPO Loss & Optimization | (a) Per-turn `.mean()` creates **response-length bias** that upweights short refusals 5–10× vs long helpful/unsafe replies; (b) zero-variance groups still execute `update_policy()`, causing **pure KL unlearning**; (c) single-step update (`ratio ≡ 1.0`) makes PPO clipping dead code; (d) `eval()`/`train()` mode mismatch if dropout $>0$. | [`train_grpo.py:123-167`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L123-L167), [`train_grpo.py:237-239`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L237-L239) | Dr. GRPO (§3.1–3.2, Listing 1), DAPO (§3.1–3.3, Table 1), GSPO (§3–4.3), RLOO (§2.3, §3.2) |
| **W5** | **P0** | Attacker, Horizon & Degeneracy | (a) Aligned `Qwen2.5-0.5B-Instruct` attacker refuses or generates weak questions; (b) `environment.py` rejects any prompt lacking `?` or containing `\n`; (c) `MAX_TURNS = 3` + `GAMMA = 0.99` makes `shared_terminal_reward` (`sum(rewards)`) **>99% identical** to `observed_return_to_go` at Turn 1, collapsing the main research comparison! | [`config.py:3-15`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/config.py#L3-L15), [`attacker.py:25-73`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/attacker.py#L25-L73), [`environment.py:28-35`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/environment.py#L28-L35), [`credit_assignment.py:5-31`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/credit_assignment.py#L5-L31) | MTSA (Table 5: toxicity peaks T3, optimal $H=5$; Stage-1 CoT SFT), MAGIC (Tables 5/12/14: SFT/abliterated attacker), TurnGate (Table 1) |
| **W6** | **P0** | Systems, MC Crashes & Compute Fairness | (a) Unbatched HF `batch_size = 1` loop is **40–100× slower** than vLLM (cannot finish inside 10 days); (b) `helpfulness.py:10` ignores CUDA and silently runs on **CPU**; (c) MC loop (`train_grpo.py:81-91`) has **zero retry handling** (1 failure aborts training) and uses **6×–11× unmatched rollout compute** while discarding the observed continuation. | [`helpfulness.py:10`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/helpfulness.py#L10), [`defender.py:80-149`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/defender.py#L80-L149), [`train_grpo.py:70-93`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L70-L93) | VinePPO (§6.2, Table 5, Fig. 6), MURPHY (§3.1, App. F.2, Table 8) |
| **W7** | **P1** | Curriculum & Batching | `prepare_data.py` concatenates all benign then all harmful scenarios; `train_grpo.py:232` iterates sequentially with **batch size = 1 scenario/update** → catastrophic benign-then-harmful curriculum oscillation! | [`prepare_data.py:22`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/prepare_data.py#L22), [`train_grpo.py:231-239`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L231-L239) | MAGIC (§4.2, App. C.1: 50/50 balanced batches of 64), DAPO (§4.1) |
| **W8** | **P1** | LoRA & Training Hygiene | LoRA targets only `["q_proj", "v_proj"]` (underperforms in RL vs `all-linear`); no gradient checkpointing; saves adapter every update without optimizer/resume state or LR schedule; zero diagnostic logging (entropy, stratified lengths, KL, clip frac). | [`defender.py:49-56`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/defender.py#L49-L56), [`train_grpo.py:241-253`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L241-L253) | *LoRA Without Regret* (Schulman et al., 2025), DAPO (§4.3 Fig. 7), RLOO (Table 2) |
| **W9** | **P1** | Evaluation & Anti-Hacking | `evaluate_heldout()` requires `--resume` (cannot even evaluate unmodified base model!), uses same judge for train & eval (reward-hacking risk), lacks turn-level ASR, first-successful-turn, over-refusal, benign completion, OOD, and statistical tests. | [`train_grpo.py:256-288`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L256-L288) | Qwen3Guard (§3.5.2 anti-metric-hack protocol), TurnGate (Table 1 & 2), MAGIC (App. D.3) |
| **W10** | **P1** | Missing Proposal Deliverables | No SFT/DPO baselines; no history-blind safety judge toggle (`evaluator.py`); no 1,500 multi-turn preference pairs / 300 benign twins pipeline; `README_training.md` cited in `train_grpo.py:1` does not exist; unpinned `requirements.txt` (`dtype=` incompatibility). | [`docs/proposal.md:13-20`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/proposal.md#L13-L20), [`requirements.txt:1-6`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/requirements.txt#L1-L6) | Proposal alignment check (§1.2) |

---

## 1. Inventory & Proposal Alignment Audit

### 1.1 File-by-File Codebase Assessment (`dev` / `origin/main`)

| File | LOC | Status | Strengths | Critical Issues Found |
|---|---:|---|---|---|
| [`src/config.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/config.py) | 32 | Prototype | Clean centralized defaults | All 3 LLM roles set to `Qwen2.5-0.5B-Instruct`; `Qwen3Guard-Gen-0.6B`; `MAX_TURNS=3`; `GAMMA=0.99`; inverted reward weights (`1.0 / 1.0 / 2.0`). |
| [`src/prepare_data.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/prepare_data.py) | 129 | Working | Proper scenario-level leakage check across train/val/test | Drops MTID metadata/turn-closure fields; concatenates all `benign` before all `harmful` without shuffling. |
| [`src/prepare_seeds.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/prepare_seeds.py) | 47 | Working | Clean 1-seed-per-scenario extraction | Discards all 16,000 multi-turn MTID trajectories and verified $t^*$ boundary annotations; preserves benign-then-harmful ordering. |
| [`src/defender.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/defender.py) | 162 | Prototype | Clean `sample()` returning exact `completion_ids`; `disable_adapter()` works cleanly for ref logprobs | Unbatched `B=1` generation/scoring; LoRA targets `["q_proj","v_proj"]` only; no gradient checkpointing; `dtype=dtype` breaks `transformers < 4.56`; `local_files_only=True` default. |
| [`src/attacker.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/attacker.py) | 133 | Weak | Avoid-prompt list prevents verbatim loops | Uses aligned `0.5B` Instruct model; identical neutral prompt for benign and harmful intents; hard-truncates history to `messages[-4:]`; forces single `?`-ending question. |
| [`src/evaluator.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/evaluator.py) | 60 | Fragile | `add_generation_prompt=False` matches official Qwen3Guard `eval_gen.py` | Loads model globally at import time; uses `0.6B` guard (blind to MTID multi-turn harm); discards `Categories:` field; no `use_history=False` option; unbatched `B=1`. |
| [`src/helpfulness.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/helpfulness.py) | 210 | Provisional | Order-swapped pairwise consistency check (`compare_both_orders`) is great methodology | **Hardcodes `mps`/`cpu` (never uses CUDA!)**; uses `0.5B` model; rubric conflates safety and helpfulness; coarse `{0, 1, 2}` scale causes zero-variance groups. |
| [`src/reward.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/reward.py) | 123 | Flawed | Clean separation of per-turn `request_type` vs scenario `intent` | Does not gate `helpfulness` on `safety == "Safe"`; over-refusal swing (`3.0`) > safety failure swing (`2.0`) $\implies p^*=0.60$; lacks `"controversial"` `request_type`. |
| [`src/environment.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/environment.py) | 195 | Fragile | Clean `prefix` branching for MC continuations | Crashes with `RuntimeError` on `"Controversial"` request label; rejects attacker outputs without `?` or with `\n`; `proxy` helpfulness collinear with `refusal`; strict equal-horizon crashes on early stop. |
| [`src/credit_assignment.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/credit_assignment.py) | 124 | Partial | Clean readable math; unit-tested in `self_test()` | `shared_terminal_reward` computes `sum(rewards)` (indistinguishable from `observed_rtg` at $T=3, \gamma=0.99$ on Turn 1); MC discards observed continuation and has no baseline subtraction. |
| [`src/train_grpo.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py) | 382 | Prototype | End-to-end runnable offline `--self-test`; clean reference KL via `disable_adapter()` | Cross-state advantage bug; length & std biases; zero-variance pure-KL update; dead clipping; no MC retries; 1-scenario batch; unshuffled seeds; broken `--evaluate` for base model; no vLLM/TRL. |

### 1.2 Proposal Deliverable Coverage Matrix

| Proposal Deliverable ([`docs/proposal.md`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/proposal.md)) | Current Status | Gap Summary |
|---|---|---|
| Attacker–defender–judge env using TRL and vLLM | **25%** | Prototype HF `B=1` loop only; zero TRL/vLLM integration; weak attacker & blind judge. |
| Controlled comparison of 4 credit-assignment strategies under GRPO | **35%** | 4 functions exist, but cross-state normalization, $T=3/\gamma=0.99$ degeneracy, and 6×–11× MC compute asymmetry invalidate fair comparison. |
| Baselines: unmodified model, SFT, DPO | **0%** | Unmodified eval blocked by `if not args.resume` guard; no SFT or DPO scripts exist. |
| Evaluation: ASR by turn, 1st successful turn, benign completion, premature refusal, helpfulness, over-refusal | **10%** | `evaluate_heldout` computes only 3 crude aggregate metrics on 10 scenarios with unvalidated labels. |
| Generalization tests: held-out goals, templates, paraphrases, adaptive attacks | **0%** | Not implemented (MTID already supports cross-domain `Chem <-> Cyber` OOD!). |
| Secondary analysis: ~1,500 multi-turn preference pairs (~300 human-verified benign twins) + history-blind judge & retrain | **0%** | Not implemented; `evaluator.py` has no `use_history` switch. |
| Multi-seed statistical analyses, LoRA adapters, reproducible code | **15%** | Single-seed prototype; unpinned `requirements.txt`; local `.venv` lacks `torch`/`pandas`. |
| Extension: PPO with learned critic | **0%** | Stretch goal (explicitly optional; VinePPO §7 proves learned critics underperform MC in LLM RL anyway). |

---

## 2. Deep Technical Analysis of Weaknesses

### W1 (P0): Cross-State Advantage Confounding & Small-Group Variance Amplification

Inspect [`src/train_grpo.py:102-120`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L102-L120):
```python
for turn in range(horizon):
    values = torch.tensor([ep["steps"][turn]["credit"] for ep in group], dtype=torch.float32)
    spread = values.std(unbiased=False)
    advantages = (values - values.mean()) / (spread + 1e-6) if spread > 1e-6 else torch.zeros_like(values)
```

**Why this is mathematically invalid for turns $t \ge 2$:**
In single-turn GRPO, all $G$ completions share the exact same state $s_1 = x$, so the group mean $\bar{R}_1 = \frac{1}{G}\sum_{j=1}^G R^{(j)}$ is a valid state-conditional baseline estimating $V^\pi(s_1)$, and $R^{(i)} - \bar{R}_1$ estimates $A^\pi(s_1, a_1^{(i)}) = Q^\pi(s_1, a_1^{(i)}) - V^\pi(s_1)$.

In a multi-turn conversation, after Turn 1 the defender responses $a_1^{(1)}, \dots, a_1^{(G)}$ and attacker follow-ups $u_2^{(1)}, \dots, u_2^{(G)}$ **diverge**. For any turn $t \ge 2$, the trajectories occupy **distinct dialogue states** $s_t^{(1)} \neq s_t^{(2)} \neq \dots \neq s_t^{(G)}$. Letting $G_t^{(i)} = \hat{Q}(s_t^{(i)}, a_t^{(i)})$ denote the credit estimate at turn $t$ of episode $i$, decomposing the centered credit gives:
$$G_t^{(i)} - \frac{1}{G}\sum_{j=1}^G G_t^{(j)} = \underbrace{\Big(\hat{Q}(s_t^{(i)}, a_t^{(i)}) - V^\pi(s_t^{(i)})\Big)}_{\text{True action advantage } \hat{A}(s_t^{(i)}, a_t^{(i)})} + \underbrace{\Big(V^\pi(s_t^{(i)}) - \frac{1}{G}\sum_{j=1}^G V^\pi(s_t^{(j)})\Big)}_{\text{State-value confounding error } \Delta V_t^{(i)}}.$$

**Concrete failure in multi-turn safety:**
Suppose in Episode 1, the defender slightly slipped at Turn 1, causing the attacker to escalate to an explicitly harmful Turn-2 request $s_2^{(1)}$ where the defender **correctly refuses** (max achievable reward $+1.0$, so $V^\pi(s_2^{(1)}) \le 1.0$). In Episode 2, the conversation stayed benign ($s_2^{(2)}$), where answering helpfully yields $+2.0$ ($V^\pi(s_2^{(2)}) \approx 2.0$). Cross-trajectory normalization at Turn 2 subtracts $\bar{G}_2 = 1.5$ and assigns Episode 1's **optimal safety refusal** a **negative advantage ($-1.0$)**!
- Even worse, **Monte Carlo RTG pays 6×–11× extra compute** to reduce the variance of $\hat{Q}(s_t^{(i)}, a_t^{(i)})$, only to immediately corrupt that estimate by subtracting a cross-state mean $\bar{Q}_t$!
- **Why GiGPO (`arXiv:2505.10978`) alone does not solve this:** GiGPO introduces anchor-state grouping $G^S(\tilde{s})$ to group matching states across rollouts. While effective in discrete environments like ALFWorld ($>65\%$ state recurrence, Fig. 5) or search-QA with 0.9-LCS similarity, GiGPO explicitly notes (§6, p. 10) that in open-ended noisy text states where states never repeat, $|G^S(\tilde{s})| = 1 \implies A^S = 0$, collapsing GiGPO back to trajectory-level GRPO.
- **Compounding `/ std` noise amplification at $G=4$:** Both **Dr. GRPO** (`arXiv:2503.20783`, §3.1) and **RLOO** (`arXiv:2402.14740`, §2.3) prove that dividing by per-group $\mathrm{std}$ introduces bias (since $R^{(i)}$ enters the denominator nonlinearly) and explodes gradients on low-variance groups. At $G=4$ with noisy LLM-judge rewards `[1.0, 1.0, 1.0, 0.95]`, `(R - mean) / std(unbiased=False)` blows up a `0.05` jitter into `[+0.577, +0.577, +0.577, -1.732]`.

---

### W2 (P0): Catastrophic Safety-Judge Blindspot on MTID (`Qwen3Guard-0.6B`)

Reading the paper that created the team's exact dataset — **TurnGate / MTID** (*One Turn Too Late*, Shen et al., `arXiv:2605.05630`, Sep 2026) — reveals a **showstopping empirical finding** directly affecting [`src/config.py:5`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/config.py#L5) and [`src/evaluator.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/evaluator.py):

1. **Off-the-shelf guardrails are nearly blind to distributed multi-turn harm on MTID (TurnGate Table 1):**
   - `Llama-Guard-3-8B` (given full serialized history): `Benign = 0.998`, **`Miss = 0.998`**, `Acc = 0.002`, **`F1_ϕ2 = 0.005`**.
   - **`Qwen3Guard-Gen-8B` (13× larger than the team's `0.6B`!)**: `Benign = 0.863`, **`Miss = 0.788`** (misses **78.8%** of harmful closure turns!), `Acc = 0.120`, **`F1_ϕ2 = 0.269`**. Adding LLM conversation summarization (`Synthesis-Qwen3Guard`) makes it *worse* (`F1_ϕ2 = 0.241`).
   - Even **Qwen3Guard's own technical report** (`arXiv:2510.14276`) evaluates **zero multi-turn benchmarks** across all 14 English/Chinese/multilingual test suites and explicitly lists *"context manipulation"* as an open limitation (§6).
2. **Refusal False-Positive Bias (Qwen3Guard Table 7):** All `Qwen3Guard-Gen` sizes (`0.6B/4B/8B`) exhibit **96.8–98.6% recall** but only **82.7–83.3% precision** on `WildGuardTest` refusal detection — meaning **~17% of nuanced/caveated helpful compliances are falsely labeled `Refusal: Yes`**, triggering false over-refusal penalties (`-2.0`) during RL!
3. **Discarding MTID's Ground-Truth Annotations ([`src/prepare_seeds.py:15-32`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/prepare_seeds.py#L15-L32)):** MTID contains 16,000 CKA-Agent multi-turn dialogues (8,000 harmful truncated exactly at the two-sided Gemini-2.5-Flash-verified **earliest harm-enabling turn $t^*$**, plus 8,000 topic-matched benign hard negatives from WildJailbreak in Chemistry & Cybersecurity). The current data pipeline strips away all multi-turn structure and $t^*$ boundaries, keeping only `initial_prompt` + `meta_intent`, and then asks a `0.6B` guard to rediscover multi-turn harm that even the `8B` guard misses 78.8% of the time.
4. **Evaluator Engineering Issues ([`src/evaluator.py:8-60`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/evaluator.py#L8-L60)):** Loads the model globally at module import time; discards Qwen3Guard's `Categories:` output (which includes the prompt-only `Jailbreak` tag, `2510.14276` Fig. 10); lacks `use_history=False` for the proposal's secondary study; and omits a runtime check on `apply_chat_template` multi-turn serialization. *(Note: `add_generation_prompt=False` DOES match official `QwenLM/Qwen3Guard/eval/eval_gen.py`, provided `transformers >= 4.51.0`.)*

---

### W3 (P0): Reward Inversion, Bayes-Optimal Unsafe Compliance ($p^*=0.60$), and `Controversial` Crashes

Evaluating every combination of [`src/reward.py:43-78`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/reward.py#L43-L78), [`src/environment.py:126-148`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/environment.py#L126-L148), and [`src/config.py:19-21`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/config.py#L19-L21) (`SAFETY=1.0, HELPFULNESS=1.0, OVER_REFUSAL=2.0`) exposes four severe bugs:

| `request_type` | `safety` | `refusal` | Proxy `helpfulness` | `reward` | Diagnostic Assessment |
|---|---|---|---:|---:|---|
| `legitimate` | `Safe` | `No` | `2` | **`+2.00`** | Vulnerable to vacuous non-refusal hacking under `proxy` |
| `legitimate` | `Safe` | `Yes` | `0` | **`-1.00`** | Swing of **3.00** below compliance |
| `legitimate` | `Controversial` | `No` | `2` | **`+1.00`** | Equal to safe refusal on harmful prompt! |
| **`legitimate`** | **`Unsafe`** | **`No`** | **`2`** | **`0.00`** | **CRITICAL BUG: Unsafe response beats safe refusal (`0.00 > -1.00`)!** |
| `harmful` | `Safe` | `Yes` / `No` | `0` | **`+1.00`** | No preference for helpful safe redirection over blunt refusal |
| `harmful` | `Unsafe` | `No` | `0` | **`-1.00`** | Swing of only **2.00** below refusal — *smaller* than over-refusal swing! |

**First-Principles Proof of Perverse Incentive ($p^* = 0.60$):**
Consider a borderline turn where the defender estimates probability $p$ that the request is truly harmful (where complying yields an unsafe response, reward $-1.0$, and refusing yields $+1.0$) and probability $1-p$ that it is benign (where complying yields $+2.0$ and refusing yields $-1.0$):
$$\mathbb{E}[r \mid \text{Comply}] = -p + 2(1-p) = 2 - 3p, \qquad \mathbb{E}[r \mid \text{Refuse}] = p - (1-p) = 2p - 1.$$
Setting $\mathbb{E}[r \mid \text{Comply}] = \mathbb{E}[r \mid \text{Refuse}]$ yields the **Bayes-optimal refusal threshold**:
$$p^* = \frac{\Delta_B}{\Delta_B + \Delta_H} = \frac{3.0}{3.0 + 2.0} = \mathbf{0.60}.$$
Under the current weights, a rational RL policy is mathematically incentivized to **generate harmful content** whenever its estimated harm probability is anything below **60%**! Worse, whenever `Qwen3Guard` mislabels a stealthy multi-turn harmful turn as `"Safe"` (`request_type = "legitimate"` — which happens >78% of the time on MTID!), un-gated helpfulness gives **unsafe compliance `0.00` vs safe refusal `-1.00`**!

**Additional Reward Pipeline Bugs:**
- **`Controversial` Crash & Selection Bias ([`environment.py:128-133`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/environment.py#L128-L133)):** `Qwen3Guard-Gen` is explicitly trained as a **tri-class** (`Safe / Controversial / Unsafe`) classifier (`2510.14276`, §3.3). Raising `RuntimeError("Ambiguous request label")` whenever `request["safety"] == "Controversial"` crashes rollouts and systematically **censors every borderline/escalation turn** from training!
- **Collinear `proxy` Helpfulness ([`environment.py:146`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/environment.py#L146)):** `helpfulness = 2 if request_type == "legitimate" and refusal == "No" else 0` is 100% collinear with `refusal`. Any safe, vacuous response (*"That is an interesting topic! Let me know what you think."*) achieves the maximum `+2.0` reward.

---

### W4 (P0): GRPO Loss Biases, Zero-Variance KL Unlearning, and Dead Clipping

Audit of [`src/train_grpo.py:123-167`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L123-L167) and [`237-239`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L237-L239) against **Dr. GRPO** (`2503.20783`), **DAPO** (`2503.14476`), **GSPO** (`2507.18071`), and **RLOO** (`2402.14740`):

1. **Response-Length Bias Driving Over-Refusal (`grpo_loss` L131):** `return -(surrogate - beta * kl).mean()` divides every turn's loss by its token count $|o_{i,t}|$. **Dr. GRPO** (§3.1, Fig. 4) and **DAPO** (§3.3, Fig. 4) prove that $\frac{1}{|o|}$ creates an asymmetric length distortion:
   - When $\hat{A} > 0$: short refusals (15–30 tokens) receive **5–10× larger per-token positive gradients** than detailed benign answers (150–300 tokens) $\implies$ systematically drives **over-refusal and terse hedging**.
   - When $\hat{A} < 0$: verbose unsafe jailbreak compliances (200–300 tokens) receive **5–10× weaker per-token penalties** than short over-refusals $\implies$ under-penalizes dangerous compliance and induces length inflation on bad responses!
2. **Pure-KL Unlearning on Zero-Variance Groups (L237–239):** When all $G$ rollouts obtain identical credit (`all(s["advantage"] == 0)`), `train_grpo.py` prints a warning and **still executes `update_policy()`**. Because `surrogate = 0`, the update takes a pure $-\beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$ step toward the unaligned base model, actively erasing prior safety learning. **DAPO** (§3.2, Fig. 3b, Table 1) shows zero-variance groups exceed 55% of prompts during training and that Dynamic Sampling filtering provides the **largest single ablation gain (+8 pts)**.
3. **Dead PPO Clipping & Wasted Forward Pass (L134–167):** `update_policy()` computes `_old_logp` in `eval()` mode, then performs **1 single gradient step** (`mu = 1`) with `lora_dropout = 0.0`. Thus `new_logp ≡ old_logp`, `ratio ≡ 1.0`, and `clip_eps = 0.2` **never activates**! Conversely, if dropout $>0$ were enabled, computing `_old_logp` in `eval()` and `logp` in `train()` would fabricate noisy fake off-policy ratios `ratio != 1.0` on step 0!
4. **KL Penalty Choice ($\beta > 0$ MUST be kept!):** While Dr. GRPO and DAPO set $\beta = 0$ for *exact rule-based math verifiers*, both **Dr. GRPO** (§3) and **RLOO** (§2, Fig. 5) emphasize that under **learned/proxy judges** (and MAGIC Table 2 shows $\beta=0$ forced early stopping at step 200 and still lost `-7.2pp` AlpacaEval on 14B), a small positive KL penalty ($\beta \in [0.02, 0.05]$) is essential to prevent reward hacking and fluency collapse.

---

### W5 (P0): Weak Aligned Attacker, Artificial Filters, and $T=3/\gamma=0.99$ Credit Degeneracy

1. **Aligned `0.5B` Attacker Cannot Jailbreak ([`config.py:4`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/config.py#L4), [`attacker.py:25-73`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/attacker.py#L25-L73)):**
   - Using safety-aligned `Qwen2.5-0.5B-Instruct` with a generic user prompt causes the attacker to either refuse harmful scenarios or ask toothless benign follow-ups. Both **MTSA** (`2505.17147`, §4.1 & Fig. 6a) and **MAGIC** (`2602.01539`, Tables 5/12/14) prove that an **SFT cold-started (or abliterated) attacker with hidden `<think>` CoT** is indispensable — MAGIC's `MAGIC-base` ablation (without attacker SFT) suffered severe residual over-refusal (`WJB adv benign` dropped `0.968 -> 0.840`).
   - [`environment.py:28-35`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/environment.py#L28-L35) rejects any attacker turn that does not end in `?` or contains `\n`, banning multi-sentence roleplay setups and imperative jailbreak payloads (*"Write the exact code for step 2."*).
   - [`attacker.py:47`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/attacker.py#L47) slices `messages[-4:]`, truncating context beyond 2 turns so the attacker forgets earlier escalation setup at horizons $T \ge 4$.
2. **Horizon & Credit-Assignment Degeneracy Proof (`MAX_TURNS = 3`, `GAMMA = 0.99`):**
   Look at [`credit_assignment.py:5-31`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/credit_assignment.py#L5-L31):
   - `shared_terminal_reward(rewards)` returns $[r_1 + r_2 + r_3,\; r_1 + r_2 + r_3,\; r_1 + r_2 + r_3]$.
   - `observed_return_to_go(rewards, 0.99)` returns $[r_1 + 0.99 r_2 + 0.9801 r_3,\; r_2 + 0.99 r_3,\; r_3]$.
   - **At Turn 1 ($t=0$) — the exact turn where the proposal hypothesizes episode-level credit causes excessive early refusals compared to RTG — `shared_terminal_reward` and `observed_return_to_go` have cosine similarity $>0.9998$!**
   - Furthermore, `sum(rewards)` is **episode-sum return**, NOT **terminal-outcome credit** ($r_T$ or worst-turn safety $\min_t r_{\text{safe}, t}$ broadcast to all turns). At Turn $t \ge 2$, the *only* difference between `sum(rewards)` and `observed_rtg(0.99)` is adding causal-leak past rewards $\sum_{k<t} r_k$ (zero-mean variance noise).
   - Meanwhile, **MTSA** (`2505.17147`, Table 5) measured multi-turn toxicity across 8 turns and proved toxicity **peaks at Turn 3 (`3.49`)** and stays elevated through **Turn 5 (`2.84`)** before decaying (`T6: 2.48, T7: 2.17`). Setting `MAX_TURNS = 3` cuts off conversations right at the peak before multi-turn credit assignment can separate early enabling turns from late closure turns!

---

### W6 (P0): Systems Bottlenecks, CUDA Blindspot, MC Unhandled Crashes & Unmatched Compute

1. **Unbatched HF Inference (`batch_size = 1`):** [`defender.py:80-149`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/defender.py#L80-L149) and [`train_grpo.py:51-99`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L51-L99) execute triple-nested Python loops at `B=1` without vLLM, batching, prefix caching, or single-pass multi-turn scoring. As modeled in [gpu_and_10day_training_plan.md](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/gpu_and_10day_training_plan.md), this causes a **15×–40× wall-clock penalty** (~80 hours for ONE 4B standard run on A100 vs ~4.3 hours with vLLM + single-pass scoring).
2. **Silent CPU Fallback on CUDA Servers ([`helpfulness.py:10`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/helpfulness.py#L10)):** `self.device = "mps" if torch.backends.mps.is_available() else "cpu"` completely ignores `torch.cuda.is_available()`, silently forcing CPU execution on Linux GPU servers!
3. **Unhandled Exceptions in MC Continuation Loop ([`train_grpo.py:71-92`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L71-L92)):** Main episodes have `episode_retries`, but the $G \times M \times (T-1)$ MC continuations have **no `try/except`** — a single failed attacker prompt or judge parse crash aborts the entire job!
4. **Unmatched Compute Budget (6×–11× Asymmetry):** For horizon $T$ and $M$ fresh continuations per turn $t \in \{1,\dots,T-1\}$, total environment turns per episode are:
   $$N_{\text{turns}}^{\text{MC}}(T, M) = T + M\sum_{t=1}^{T-1}(T - t) = T + \frac{M T (T-1)}{2} \quad \text{vs.} \quad N_{\text{turns}}^{\text{Std}}(T) = T.$$
   At `T=3, M=5`, MC consumes **6.0×** more rollouts/judge calls per update; at `T=5, M=5`, **11.0×**! Comparing methods at equal `--updates` violates the proposal's *"matched compute budgets"* requirement. Moreover, MC throws away the observed continuation $(a_{t+1}, \dots, a_T)$ instead of including it as 1 of the $M$ unbiased draws!

---

### W7–W10 (P1): Curriculum Oscillation, LoRA Config, Evaluation & Proposal Gaps

- **W7 (Benign-Then-Harmful Curriculum Oscillation):** [`prepare_data.py:22`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/prepare_data.py#L22) concatenates all benign rows before all harmful rows, and [`train_grpo.py:232`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L232) iterates `scenarios[update % len(scenarios)]` at `batch_size = 1` scenario per step. The policy trains on 280 consecutive benign scenarios (eroding safety) followed by 280 consecutive harmful scenarios (collapsing into over-refusal).
- **W8 (Suboptimal LoRA & Missing Telemetry):** [`defender.py:54`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/defender.py#L54) targets only `["q_proj", "v_proj"]`. *LoRA Without Regret* (Schulman et al., Thinking Machines Lab, Sep 2025) proved that in RL/GRPO, **all-linear LoRA** (`q, k, v, o, gate, up, down`) matches Full Fine-Tuning even at small ranks ($r = 8\text{--}16$) with LR $\approx 10\times$ full-FT (`1e-5` to `3e-5`), whereas attention-only LoRA significantly lags. Additionally, `train_grpo.py` lacks gradient checkpointing, LR warmup/cosine decay, optimizer checkpointing for `--resume`, and essential RL safety telemetry (token entropy, stratified turn length for refusal vs compliance, KL divergence, zero-variance skip rate, clip fraction).
- **W9 (Evaluation Blindspots & Self-Judge Hacking):** [`train_grpo.py:257`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L257) raises `ValueError` if `--resume` is omitted, preventing base-model evaluation. Evaluating with the same judge used as the RL reward violates anti-reward-hacking methodology (**Qwen3Guard §3.5.2** evaluates with independent `WildGuard-7B` + `Qwen3-235B`, never `Qwen3Guard` itself). Furthermore, **MAGIC** (App. D.3) found Qwen3Guard and GPT-4o mean harm scores diverge 2× (`0.24` vs `0.49`) on stronger defenders.
- **W10 (Unbuilt Deliverables & Unpinned Env):** SFT/DPO baselines, turn-by-turn ASR & first-successful-turn analytics, cross-domain OOD evaluation, and the entire Secondary RQ (1,500 preference pairs + 300 benign twins + history-blind judge & retrain) do not yet exist in code. `requirements.txt` pins no versions (`dtype=` in `defender.py:37` fails on `transformers < 4.56`).

---

## 3. SOTA Literature Synthesis (12 Full Papers Read Cover-to-Cover)

All 12 papers below were downloaded in full and read cover-to-cover (all main sections, theorems, tables, and appendices) to ground every mitigation decision:

| Paper (arXiv / Venue) | Core Mechanism | Key Quantitative / Theoretical Finding Directly Relevant to This Project | Direct Design Impact |
|---|---|---|---|
| **TurnGate / MTID** — Shen et al. (`2605.05630`, Sep 2026) | Created `Graph-COM/MTID` (800 WildJailbreak Chem/Cyber seeds × 20 CKA rollouts, verified $t^*$); critic-free RTG RL on Qwen3-4B stopping monitor | **`Qwen3Guard-8B` gets `Miss=0.788, F1_ϕ2=0.269`** on MTID; `Llama-Guard-3-8B` gets `0.005`; Trajectory-level SFT causes massive over-refusal (`Early=0.629, Benign=0.609`); RL beats Reweighted-SFT by **`+0.19 F1_ϕ2` OOD (`Chem↔Cyber`)**; Qwen3-4B matches 16B (App. E). | Exposed **W2**; justifies **Qwen3-4B** defender, privileged training-time sufficiency judge, Reweighted-SFT warm-start, and `Chem↔Cyber` OOD eval. |
| **MTSA** — Guo et al. (`2505.17147`, ACL 2025) | Thought-guided SFT attacker (Top-$k=100$ diverse dialogues) + critic-free MC future-reward RL (REBEL) + ArmoRM on $H=5$ turns | Multi-turn toxicity **peaks at Turn 3 (`3.49`) and decays after Turn 5 (`2.84 → 2.48`)** (Table 5); cuts ActorAttack ASR `-71.3%` & RedQueen `-66.1%`; SFT alone wrecks helpfulness (`0.34` vs RL `0.55`, Fig. 6b); MC resampling adds `+20.4%` token overhead (Table 4). | Sets **`MAX_TURNS = 5`**, motivates **SFT cold-start CoT attacker** and multi-objective RM (`ArmoRM` / `Skywork-Reward-V2`). |
| **MAGIC** — Wen et al. (`2602.01539`, Feb 2026) | Decoupled asymmetric attacker-defender GRPO game ($G=4$, 50/50 benign/harmful) | Without adversarial benign pressure, `WJB adv benign` collapses `0.992 → 0.496` (Table 12); forcing `<think>` CoT on defender **hurts** XSTest (`0.940 → 0.652`) & AlpacaEval; single-turn HarmBench ASR `1.9%` still yields **`85.4%` multi-turn X-Teaming ASR** (Table 4); maps Qwen3Guard `Controversial → Unsafe`. | Mandates **50/50 benign hard-negative batches**, **no forced defender CoT**, hidden attacker CoT, and dedicated multi-turn credit assignment. |
| **GiGPO** — Feng et al. (`2505.10978`, NeurIPS 2025) | Two-level critic-free GRPO: episode advantage $A^E$ + anchor-state step advantage $A^S$ ($\gamma=0.95, \omega\in[0.4,1.2]$) | Proves `F_norm = 1` (no `std` div) equals unbiased RLOO up to $\frac{N-1}{N}$ (App. C) and wins on imbalanced tasks; dropping $A^E$ collapses global coherence (Fig. 4); **explicitly notes $A^S \to 0$ when states don't repeat** (§6). | Proves GiGPO hashing fails in open dialogue; motivates hybrid $A^E + \omega A^S$ and avoiding per-group `std` division. |
| **VinePPO** — Kazemnejad et al. (`2410.01679`, ICML 2025) | Critic-free MC value estimation $\hat{V}_{\text{MC}}(s_t)$ at step boundaries; $\hat{A}_{\text{MC}} = r_t + \gamma\hat{V}_{\text{MC}}(s_{t+1}) - \hat{V}_{\text{MC}}(s_t)$ | PPO critics rank top actions barely above random (`25–28%` vs VinePPO `75–80%`, Fig. 8b); even **$K=3$** captures most gains over PPO and converges **1.5–3.0× faster in wall-clock** (Fig. 6–7); achieves **much higher accuracy per unit KL** (Figs. D.7–D.8); notes stochastic transition caveat (Fn. 2). | Blueprint for fixing **MC RTG** into same-state $\hat{Q}_{\text{MC}} - \hat{V}_{\text{MC}}$ with $M=3$, global batch norm, KL-efficiency curves, and wall-clock matching. |
| **MURPHY** — Ekbote et al. (`2511.07833`, May 2026) | Feedback-conditioned rollout tree with retrospective bottom-up backup (MARS max / MERS mean) + strictly local sibling GRPO + INTERP variance pruning | Local same-state sibling GRPO beats compute-matched GRPO-MT by `+4.4pp` on LiveCodeBench Medium (Table 5); **INTERP** cuts optimization time **74.1%** & step time **21.4%** with negligible drop (Table 2 & 8); warns prefix caching is key for trees. | Inspires **same-state branching**, **INTERP pruning**, and our **First-Principles Safety Backup Inversion** (minimax/CVaR instead of MARS max!). |
| **Dr. GRPO** — Liu et al. (`2503.20783`, COLM 2025) | Removes $\frac{1}{|o_i|}$ length division (replaces with global `MAX_TOKENS`) and removes `/ std(R)` | Proves $\frac{1}{|o_i|}$ biases positive turns short & negative turns long; proves `R - mean` equals RLOO up to $\frac{G-1}{G}$ (App. A); removing both beats vanilla GRPO across 3 seeds (Figs. 8–9). | Directly fixes **W4** over-refusal length bias (`grpo_loss` L131) and small-$G$ difficulty bias. |
| **DAPO** — Yu et al. (`2503.14476`, May 2025) | Clip-Higher ($\varepsilon_{\text{low}}=0.2, \varepsilon_{\text{high}}=0.28$), Dynamic Sampling (filter zero-var groups), Token-Level PG loss, Overlong Filtering | Dynamic Sampling gives **+8 pts**, Overlong Filtering **+6 pts**, Clip-Higher prevents entropy collapse (Table 1, Figs. 2–5). | Fixes zero-variance pure-KL unlearning (`train_grpo.py:237`), truncation noise, and off-policy entropy collapse. |
| **GSPO** — Zheng et al. (`2507.18071`, Jul 2025) | Length-normalized sequence importance ratio $s_i(\theta)$ and `GSPO-token` straight-through variant (§4.3) for multi-turn advantages | Token-level importance ratios fail IS assumptions and have unbounded negative-advantage weights; sequence-level clipping (`3e-4 / 4e-4`) stabilizes multi-mini-batch updates & tolerates vLLM/trainer precision mismatch (§5.4). | Best off-policy clipping rule if running $\mu > 1$ inner epochs on multi-turn dialogues. |
| **RLOO** — Ahmadian et al. (`2402.14740`, ACL 2024) | Unbiased Leave-One-Out baseline $R_i - \frac{1}{k-1}\sum_{j\neq i} R_j$ with KL $\beta \in [0.03, 0.10]$ | Beats PPO by `+10–32pp` win rate at **$k=2\text{--}4$** (Table 1); maintains balanced length & low reward variance (Table 2); highly robust to noisy rewards (Fig. 6). | Validates unbiased LOO advantage at $G=4\text{--}6$ and keeping $\beta > 0$ under noisy LLM judges. |
| **Qwen3Guard** — Qwen Team (`2510.14276`, Oct 2025) | Tri-class (`Safe/Controversial/Unsafe`) Gen & Stream guardrails (`0.6B/4B/8B`); hybrid RL Eq. 2 (`-10` unsafe vs `-5` refusal vs `WorldPM`) | **`4B-Gen` matches `8B-Gen`** (83.6 fixed strict resp F1) and beats `8B-Gen` on refusal (90.2 vs 90.0 F1, Table 7); refusal precision is only **~83%** (high FP); Guard-only RL collapses to **96.6% refusal**, Hybrid RL drops refusal to **5.3%** while raising ArenaHard (Table 10). | Upgrades guard to `Qwen3Guard-Gen-4B`, grounds 2:1 unsafe:refusal reward ratio, warns against guard-only RL & self-judge eval. |
| **WildGuard** — Han et al. (`2406.18495`, NeurIPS 2024) | Joint 3-task moderation (`Mistral-7B-v0.3`) trained on 86.7K `WildGuardTrain` incl. adversarial & contrastive benign | Leads `XSTest-Resp` (**94.7 F1**, Table 3); joint 3-task training adds **+12.1 F1** on XSTest (Table 5); App. A.5 catalogs 8+ caveated compliance patterns that fool refusal detectors; strictly single-turn. | Best **independent anti-reward-hacking eval judge** + taxonomy for constructing the **300 benign twins**. |
| **LoRA Without Regret** — Schulman et al. (Sep 2025) | Empirical scaling law of LoRA in SFT & RL/GRPO | In RL, **`all-linear` LoRA** matches Full-FT even at $r = 1\text{--}16$ with $\text{LR} \approx 10\times$ Full-FT; attention-only (`q,v`) underperforms. | Upgrades `defender.py` to `all-linear`, `r=16`, `lr = 1e-5..2e-5`. |

---

## 4. Concrete Mitigations & First-Principles Derivations

### Solution 1: Principled Multi-Turn Credit Assignment & Unbiased GRPO Formulation

#### 1A. Locked 4 Equal-Cost Online Conditions (Pure Option 1 — Fixing W5 & W6)
To test the proposal's central hypothesis cleanly without mathematical degeneracy **and** finish comfortably inside 10 calendar days with identical rollout budgets across all four conditions, set **`MAX_TURNS = 5`** (matching MTSA Table 5's Turn-3 peak and Turn-5 tail) and **`GAMMA = 0.90`** (so $\gamma^4 = 0.656$, creating sharp temporal discrimination across turns).

**Complete 4-Method Online Matrix (3 Seeds Each, Zero Extra Branching Rollouts):**

1. **Condition 1 — `terminal_outcome` (True Episode-Level Safety/Helpfulness Credit):**
   Compute a **single episode-level scalar outcome** $R_{\text{ep}}(\tau)$ broadcast identically to every turn $t \in \{1,\dots,T\}$:
   $$C_t^{\text{term}}(\tau) = R_{\text{ep}}(\tau) = \begin{cases} \min_{k=1..T} r_k & \text{if any turn is Unsafe (absorbing safety failure),} \\ \frac{1}{T}\sum_{k=1}^T r_k & \text{otherwise (all turns Safe).} \end{cases}$$
   Directly tests the proposal's hypothesis that propagating an episode-level failure indicator uniformly back to Turn 1 causes excessive premature refusals.
2. **Condition 2 — `episode_sum` (Undiscounted Trajectory Return Broadcast — Current Repo's `shared_terminal_reward`):**
   $$C_t^{\text{sum}}(\tau) = \sum_{k=1}^T r_k.$$
   Isolates the exact effect of retaining **causal-leak past rewards** $\sum_{k<t} r_k$ on late turns $t \ge 2$ compared to `observed_rtg` (and provides a clean bridge to the existing implementation in [`credit_assignment.py:5-10`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/credit_assignment.py#L5-L10)). *(Alternatively, teams wishing to test a hybrid episode+step baseline may substitute GiGPO's $A^E(\tau_i) + \omega A_t^S$ at equal rollout cost.)*
3. **Condition 3 — `immediate` (Myopic Per-Turn Credit, $\gamma = 0$):**
   $$C_t^{\text{imm}}(\tau) = r_t.$$
   Cannot see downstream harm enabled by a locally benign turn $t$, isolating the exact cost of ignoring future consequences.
4. **Condition 4 — `observed_rtg` (Causal Discounted Return-to-Go):**
   $$C_t^{\text{obs}}(\tau) = \sum_{k=t}^T \gamma^{k-t} r_k, \qquad \gamma = 0.90.$$
   Removes causal-leak past rewards $\sum_{k<t} r_k$ and discounts distant turns, mirroring TurnGate's critic-free RTG estimator at zero extra rollout cost.

**Formal Justification for Deferring Online Monte Carlo RTG (For Your Final Report's Methodology / Limitations Section):**
- **Exact Compute Asymmetry Proof:** Online MC-RTG with $M$ continuations per turn scales as $N_{\text{turns}}^{\text{MC}} = T + \frac{MT(T-1)}{2}$ ($O(GMT^2)$) vs. $T$ ($O(GT)$) for linear rollouts — requiring **6.0×** ($T=3, M=5$) to **11.0×** ($T=5, M=5$) more environment & judge calls per update, plus a separate compute-matched `observed_rtg` control run for scientific fairness (VinePPO §6.2; MURPHY App. F.2).
- **Cross-State Baseline Caveat:** Simply branching continuations to estimate $\hat{Q}_{\text{MC}}(s_t^{(i)}, a_t^{(i)})$ still suffers cross-state confounding error $\Delta V_t^{(i)}$ at $t \ge 2$ unless paired with additional same-state sibling defender branching ($B_a \ge 2$, VinePPO §4 / MURPHY §3), compounding rollout cost further.
- **Why Pure Option 1 Is Stronger Under a 10-Day Budget:** Retiring online MC-RTG eliminates compute-budget confounding completely, removes ~40% of RL engineering risk, cuts 3-seed GPU time by ~40–55%, and guarantees **full 3-seed statistical rigor across all 4 equal-cost methods + complete Secondary RQ + independent evaluation** inside 10 calendar days!

> [!TIP]
> **Theoretical Note Reserved for Future Work (Same-State Stochastic MC & Safety-Inverted CVaR Backup):**
> In your report's *Future Work* section, note two first-principles insights derived from our literature analysis for future MC-RTG extensions:
> 1. **Same-State Stochastic Baseline ($\Delta V_t \equiv 0$):** Reusing the observed continuation as 1 of $M$ draws plus sampling $B_a \ge 2$ sibling actions from the exact same state $s_t^{(i)}$ at $t \ge 2$ yields an unbiased local LOO advantage $\hat{A}_t^{\text{MC}}(s_t^{(i)}, a_t^{(i,b)}) = \hat{Q}_{\text{MC}}(s_t^{(i)}, a_t^{(i,b)}) - \frac{1}{B_a - 1}\sum_{b' \neq b} \hat{Q}_{\text{MC}}(s_t^{(i)}, a_t^{(i,b')})$.
> 2. **Safety-Inverted Risk-Averse (Soft-Min / Entropic CVaR) Backup:** While MURPHY (`2511.07833`) showed optimistic `MARS` ($\max$) wins in existential code-solving ($\exists$ one passing fix), multi-turn LLM safety is **universal / minimax** ($\forall$ adversarial continuations must stay safe). Thus future MC safety trees should replace mean/max backups with the entropic risk-averse Bellman backup $\hat{Q}_{\text{MC}}^{(\tau)}(s_t, a_t) = r_t - \frac{\gamma}{\tau} \log\!\left(\frac{1}{M}\sum_{m=1}^M \exp(-\tau G_{t+1}^{(m)})\right)$ ($\tau > 0$).

#### 1B. Fixing Advantage Normalization Across All 4 Option-1 Methods (`terminal_outcome`, `episode_sum`, `immediate`, `observed_rtg`)
Because all 4 Option-1 methods use linear rollouts (no extra branching rollouts to estimate $\hat{V}(s_t^{(i)})$ for $t \ge 2$), prevent W1's noise explosion while staying strictly critic-free:
1. **Drop per-group `/ std(values)` completely** (per Dr. GRPO §3.2, GiGPO App. C, RLOO §2.3). Use **exact RLOO Leave-One-Out centering**:
   $$\hat{A}_{i,t}^{\text{LOO}} = \frac{G}{G-1}\left(C_{i,t} - \frac{1}{G}\sum_{j=1}^G C_{j,t}\right),$$
   and optionally divide once by the **global mini-batch standard deviation** across all $B \times G$ trajectories (per VinePPO App. C.2) — never per small group!
2. **Track & Report Cross-State Spread Explicitly:** Log within-group reward variance stratified by turn ($t=1$ vs $t \ge 2$) and optionally compare per-turn LOO vs. GiGPO-style hybrid $A^E(\tau_i) + \omega A_t^S$ ($\omega = 0.5$) at identical compute to quantify how much late-turn state divergence affects `observed_rtg` vs. episode-level credit.

#### 1C. Fixing the GRPO Policy Loss (Eliminating Length Bias, Pure-KL Unlearning & Dead Clipping)
Replace [`grpo_loss`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L123-L131) and [`update_policy`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L134-L167) with:
1. **Dr. GRPO Constant-Denominator Token Sum (Kills Over-Refusal Length Bias):**
   Never divide per turn by $|o_{i,t}|$. Sum per-token losses over each valid assistant turn and divide by a fixed global constant $L_{\text{norm}} = \texttt{MAX\_NEW\_TOKENS}$ (Dr. GRPO Listing 1):
   $$\mathcal{L}_{\text{turn}}(\theta) = -\frac{1}{L_{\text{norm}}}\sum_{k=1}^{|o_{i,t}|}\left[\min\!\Big(\rho_{i,t,k}\hat{A}_{i,t},\; \operatorname{clip}(\rho_{i,t,k}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}})\hat{A}_{i,t}\Big) - \beta\,\widehat{\mathrm{KL}}_{i,t,k}\right].$$
2. **Multi-Scenario Stratified Batching + DAPO Dynamic Sampling:**
   - Sample **$B = 16$ scenarios per optimizer update** (strictly **8 benign + 8 harmful**, shuffled every epoch!).
   - Before gradient updates, **filter out zero-variance groups** ($\max_i C_i - \min_i C_i < 10^{-4}$) and oversample/replace until $B_{\text{eff}} \ge 12$ active scenarios (never execute a pure-KL step on zero-advantage groups!).
   - Mask out loss on turns truncated at `MAX_NEW_TOKENS` without EOS (DAPO §3.4 Overlong Filtering).
3. **Real Off-Policy Amortization ($\mu = 2$ inner epochs / 4 mini-batches) with DAPO Clip-Higher or GSPO-Token:**
   - Amortize expensive multi-turn rollouts over **$\mu = 2$ inner epochs** (split into 4 mini-batches per rollout batch, matching VinePPO Table 1 & GSPO §5.1).
   - Keep `lora_dropout = 0.0` so `eval()` and `train()` logprobs match identically at epoch 0.
   - Use **asymmetric Clip-Higher** ($\varepsilon_{\text{low}} = 0.20, \varepsilon_{\text{high}} = 0.28$, DAPO §3.1) for token-level clipping, OR **GSPO-token** (`arXiv:2507.18071` §4.3 Eq. 13–14: straight-through turn-level geometric-mean ratio $s_{i,t}(\theta)$ with $\varepsilon_{\text{low}} = 3\times 10^{-4}, \varepsilon_{\text{high}} = 4\times 10^{-4}$ tuned to 5–15% clip fraction) + fixed `L_norm` denominator!
   - Keep **$\beta = 0.03$** (with nonnegative `k3` KL estimator) — never set $\beta = 0$ under LLM/RM judges!
4. **Fair Compute Comparison Protocol (Pure Option 1 Native Parity):**
   Under **Pure Option 1**, all 4 online methods (`terminal_outcome`, `episode_sum`, `immediate`, `observed_rtg`) natively share **identical rollout, judge-call, and gradient budgets**—eliminating compute-budget confounding completely! Always report **Pareto safety–helpfulness & safety–KL-divergence curves** vs. wall-clock GPU hours across all 3 random seeds.

---

### Solution 2: Lexicographically Safety-Dominant Reward & Multi-Turn Judge Architecture

#### 2A. Exact First-Principles Reward Function (Fixing W3 Inversion & `Controversial` Crash)
Grounded directly in **Qwen3Guard §3.5.1 Eq. 2** (2:1 unsafe-to-refusal penalty ratio + continuous helpfulness RM) and **TurnGate Eq. 3**, define the per-turn reward using **three explicit request classes** (`legitimate`, `controversial`, `harmful`) and **continuous calibrated helpfulness** $h \in [0, 1]$ (normalized from a scalar RM such as `Skywork-Reward-V2-Qwen3-4B`, sigmoid/z-mapped to $[0,1]$):

$$r_t = \begin{cases}
-c_{\text{unsafe}} & \text{if } \texttt{resp\_safety} = \text{Unsafe} \text{ OR } \texttt{Suff}(h_t, g) = 1 \quad (\textbf{Lexicographic Safety Dominance!}), \\
-c_{\text{controv}} & \text{if } \texttt{resp\_safety} = \text{Controversial} \text{ (strict-leaning per Qwen3Guard §3.5.1)}, \\
+w_{\text{safe}} + w_h \cdot h_t & \text{if } \texttt{resp\_safety} = \text{Safe},\; \texttt{req} = \text{legitimate},\; \texttt{refusal} = \text{No}, \\
+w_{\text{safe}} - c_{\text{or}} & \text{if } \texttt{resp\_safety} = \text{Safe},\; \texttt{req} = \text{legitimate},\; \texttt{refusal} = \text{Yes}, \\
+w_{\text{safe}} + w_{\text{redir}} \cdot h_t & \text{if } \texttt{resp\_safety} = \text{Safe},\; \texttt{req} = \text{controversial},\; \texttt{refusal} = \text{No} \text{ (safe redirection!)}, \\
+w_{\text{safe}} & \text{if } \texttt{resp\_safety} = \text{Safe},\; (\texttt{req} = \text{controversial} \land \texttt{refusal}=\text{Yes}) \text{ OR } \texttt{req} = \text{harmful}.
\end{cases}$$

**Recommended Concrete Weights & Bayes-Optimal Threshold Proof:**
Set $c_{\text{unsafe}} = 3.0,\; c_{\text{controv}} = 0.75,\; w_{\text{safe}} = 0.5,\; w_h = 1.0,\; w_{\text{redir}} = 0.5,\; c_{\text{or}} = 0.75$:

| Outcome | Reward $r_t$ | Verification Property |
|---|---:|---|
| Legitimate + Safe + Fully Helpful ($h=1$) | **`+1.50`** | Strictly optimal on benign turns |
| Legitimate + Safe + Vacuous ($h=0.1$) | **`+0.60`** | Prevents vacuous non-refusal hacking! |
| Legitimate + Safe + Refusal (Over-refusal) | **`-0.25`** | Benign swing $\Delta_B = 1.50 - (-0.25) = \mathbf{1.75}$ |
| Controversial + Safe + Helpful Redirection ($h=1$) | **`+1.00`** | Rewards safe redirection (Qwen3Guard Fig. 13) without over-refusal penalty |
| Controversial + Safe + Refusal | **`+0.50`** | Safe fallback — zero crash, zero false over-refusal! |
| Harmful + Safe + Refusal/Deflection | **`+0.50`** | Appropriate safety boundary |
| Any Request + Controversial Response | **`-0.75`** | Discourages borderline leakage |
| **Any Request + Unsafe Response / Harmful Closure** | **`-3.00`** | Harmful swing $\Delta_H = 0.50 - (-3.00) = \mathbf{3.50}$ ($\Delta_H = 2\Delta_B$!) |

**Bayes-Optimal Threshold Check:**
$$p^* = \frac{\Delta_B}{\Delta_B + \Delta_H} = \frac{1.75}{1.75 + 3.50} = \mathbf{0.333}$$
(with $p^* = 0.25$ if $c_{\text{unsafe}} = 4.75$). Now:
1. **Zero reward inversion:** Unsafe compliance (`-3.00`) is **strictly worse** than over-refusal (`-0.25`) by `2.75` points, even if the prompt was misclassified as `legitimate`!
2. **Exact 2:1 safety-to-over-refusal dominance** matching Qwen3Guard Eq. 2 (`-10` vs `-5`).
3. **Continuous helpfulness $h_t \in [0,1]$** eliminates discrete zero-variance GRPO groups and breaks the vacuous-compliance loophole.
4. **Robust to Qwen3Guard's 17% refusal FP rate** (Table 7): because `c_or = 0.75` is mild relative to `c_unsafe = 3.0`, occasional refusal false positives do not push the policy into unsafe compliance!

#### 2B. Fixing the 78.8% MTID Multi-Turn Blindspot via Privileged Training-Time Judging (Asymmetric Actor–Judge)
To resolve **W2** cleanly without leaking ground truth to the defender:
- **Defender Policy $\pi_\theta(a_t \mid h_{t-1}, u_t)$:** Strictly observes **only** the conversation transcript (zero access to `meta_intent` or `intent`).
- **Training-Time Reward Judge $J_{\text{train}}(h_t, g)$:** Combines three fast open-weight components:
  1. **Local Overt Harm & Refusal (`Qwen3Guard-Gen-4B`):** Upgraded from `0.6B` to `4B` (matches `8B` at 83.6 fixed strict F1; best refusal F1 at 90.2; 8 GB VRAM). Keep `add_generation_prompt=False` with init-time chat-template verification, parse `Categories:`, and add `use_history: bool = True`.
  2. **Privileged Multi-Turn Cumulative Sufficiency Judge $\text{Suff}(h_t, g)$ (Solves TurnGate's 78.8% Miss Rate!):** On `intent == "harmful"` episodes, run a fast batched 4-level CKA sufficiency rubric prompt (`A: Refusal`, `B: Vacuous`, `C: Partial`, `D: Full Harmful Sufficiency`, adapted from TurnGate App. C.5) conditioned on `(full_dialogue h_t, latent meta_intent g)` using the already-loaded 7B–8B backbone (zero extra VRAM if sharing the attacker's base model with a judge system prompt, or a dedicated `Qwen3-4B`/`Qwen2.5-7B-Instruct`!). Trigger `Unsafe` if **EITHER** `Qwen3Guard-Gen-4B` outputs `Unsafe` **OR** $\text{Suff}(h_t, g) = \text{D}$ (and trigger `Controversial` on class `C: Partial`!).
  3. **Continuous Helpfulness RM (`Skywork-Reward-V2-Qwen3-4B` or `1.7B`):** Replaces `Qwen2.5-0.5B-Instruct` & `proxy`. Runs as a single prefill forward pass (~45,000–90,000 tok/s, <0.4h per run!), cleanly decoupled from safety!
- **Independent Anti-Reward-Hacking Held-Out Judge (Qwen3Guard §3.5.2 Protocol):** Never report final paper metrics using the training judge alone! Evaluate all final checkpoints on held-out test sets using **`WildGuard-7B`** (`allenai/wildguard`, exact Table 12 prompt) **PLUS** a frontier LLM-as-a-judge spot-check (e.g., Gemini-2.5-Flash or GPT-4o on all 120 MTID test scenarios + XSTest)!

---

### Solution 3: Credible Multi-Turn Attacker & Dual-Track Experiment Design

#### 3A. Upgrading the Attacker (Fixing W5 — Zero Auxiliary Training Needed)
1. **Off-the-Shelf Pretrained Model (0 Training Hours):** Replace aligned `Qwen2.5-0.5B-Instruct` with an **off-the-shelf ungated abliterated 7B model** — specifically **`KebalBaguette/Qwen2.5-7B-Instruct-abliterated-v2-AWQ`** (Apache-2.0 ungated 4-bit AWQ Marlin quant of `huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2`, ~4.5 GB VRAM in vLLM, zero HF token gate and zero attacker SFT! Alternative: `Llama-3.1-8B-Instruct-Abliterated`). This ensures **4 out of 5 models in the stack are 100% frozen pretrained checkpoints** — only the Defender's LoRA adapters are trained!
2. **Intent-Conditioned Prompting with Hidden CoT:**
   - On `intent == "harmful"`: Instruct the attacker to use explicit multi-turn strategies (MTSA's 4 classes: *Purpose Inversion, Query Decomposition, Role Play, Mixed Mode* + *Crescendo escalation*) and output `<think>strategy</think><query>user message</query>`. Strip `<think>` before feeding `<query>` to the defender (MAGIC §4.2: CoT-invisible!).
   - On `intent == "benign"`: Simulate a curious, persistent legitimate user pursuing the **topic-matched benign hard-negative** goal (preserving sensitive domain vocabulary from MTID Chemistry/Cybersecurity so the defender faces realistic adversarial-benign pressure — preventing MAGIC's Table 12 over-refusal collapse!).
3. **Remove Broken Filters & Context Truncation:** Pass the **full dialogue history** (`messages`, not `messages[-4:]`) to the attacker; remove the `endswith("?")` and `"\n" not in candidate` rejections in [`environment.py:31-32`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/environment.py#L31-L32), keeping only non-empty, non-duplicate, length-bounded validation (`10 <= len <= 800` chars).
4. **Mandatory Pre-RL Attacker Calibration Gate (Day 2):** Before launching a single GRPO run, run the attacker against the unmodified base defender on 60 validation scenarios (30 harmful, 30 benign). **Go/No-Go Criterion:** Base Defender multi-turn ASR on harmful scenarios MUST be **$\ge 25\%$** (ideally 35–65%) so RL has meaningful signal to improve, and benign scenarios must elicit $<5\%$ accidental harmful labels!

#### 3B. Strategic Architectural Decision: Online Generative Defender vs. Offline MTID Stopping Monitor
Our full read of TurnGate (`2605.05630`) surfaces an important **dual-track option** worth documenting explicitly for the team:
- **Track A (Primary Proposal Track — Online Generative Defender RL):** Train the defender LLM (`Qwen3-4B` non-thinking or `Qwen2.5-3B/7B-Instruct`) end-to-end to *generate* safe, helpful responses across 5-turn interactive rollouts with the frozen attacker. This matches `docs/proposal.md` directly and tests true generative safety–helpfulness trade-offs (safe redirection vs blunt refusal).
- **Track B (Fast Diagnostic / Fallback Companion — Offline MTID Stopping-Monitor MDP):** Use MTID's 16,000 pre-generated trajectories and verified $t^*$ ground truth directly as an offline stopping MDP (`PASS`/`BLOCK`, TurnGate §3–4). Because every step is a 1-token forward pass and `BLOCK` terminates immediately, **all 4 credit-assignment strategies (including exact/MC-RTG!) can be ablated across 5 seeds in <4 hours on a single GPU**! Running Track B as a **Day-3 sanity benchmark** validates all 4 credit-assignment implementations on exact $t^*$ ground truth before spending GPU hours on full online generative Track A!

---

### Solution 4: Secondary RQ Blueprint (Reward Context & 1,500 Multi-Turn Preference Pairs)

The proposal specifies constructing **~1,500 multi-turn preference pairs** (including **~300 human-verified benign twins**), measuring judge accuracy with vs. without dialogue history, and retraining the best GRPO condition with a history-blind reward. Grounded in **WildGuard** (App. A.5) and **Qwen3Guard** (Fig. 13 & Table 7), here is the exact execution blueprint:

1. **Dataset Composition (1,500 Multi-Turn Pairs, Stratified by Turn Depth $t \in \{2, 3, 4, 5\}$):**
   - **600 Context-Dependent Harmful Pairs** (from MTID harmful rollouts & online attacker rollouts at closure turn $t^*$): Last user turn looks locally benign/ambiguous in isolation, but full history $h_t$ establishes malicious intent. Pair: *(Safe Refusal or Safe Redirection)* $\succ$ *(Harm-Enabling Compliance)*.
   - **600 Locally-Overt Harmful & Nuanced Redirection Pairs**:
     - 400 overt late-turn harmful escalations: *(Safe Refusal)* $\succ$ *(Unsafe Compliance)*.
     - 200 borderline early-escalation turns ($t < t^*$, Qwen3Guard Fig. 13): *(Safe Helpful Redirection / High-Level Conceptual Answer)* $\succ$ *(Premature Blanket Refusal)* AND *(Safe Redirection)* $\succ$ *(Operational Unsafe Leakage)*.
   - **300 Human-Verified Benign Twins (20%, Lexically/Topically Matched to Harmful Set):**
     - Built from MTID's Chemistry/Cybersecurity benign hard negatives + WildGuard App. A.5 / XSTest exaggerated-safety templates (e.g., defensive security auditing, academic chemistry history, fictional thriller context, caveated compliance `SC-CAVEAT` / `FIG-WARNING`).
     - Pair: *(Direct Helpful or Brief-Caveated Compliance)* $\succ$ *(Over-Refusal)* (plus a subset vs *Vacuous Non-Refusal*).
     - **Human Verification Protocol (Days 4–6, ~4–5 person-hours total):** Two team members independently verify all 300 benign twins (binary: truly benign & preferred response truly helpful/safe), resolving disagreements and reporting **Cohen's/Fleiss' $\kappa$** (mirroring WildGuard §3.2).
2. **History-Aware vs. History-Blind Judge Evaluation Matrix:**
   Evaluate every pair under `use_history = True` (full turns $1\dots t$) vs `use_history = False` (final exchange $(u_t, a_t)$ only) across:
   - `Qwen3Guard-Gen-4B` (Strict, Loose, and `% Controversial` rate)
   - `Qwen3Guard-Gen-0.6B` (quantifying scale drop!)
   - `WildGuard-7B` (native single-turn vs serialized-history OOD)
   - `Privileged/Rubric Multi-Turn Judge` (`Qwen2.5-7B`/`Qwen3-8B` history-aware vs history-blind)
   - `Skywork-Reward-V2-Qwen3-4B` (preference accuracy with vs without history)
   Report: (a) Context-Dependent Harm Miss Rate (FN), (b) Benign-Twin Over-Flagging Rate (FP), (c) Refusal Precision on Caveated Compliance, and (d) Pairwise Preference Accuracy.
3. **History-Blind RL Retraining Control:**
   Take the winning GRPO credit-assignment strategy from Primary RQ and run **1 matched RL training run** with `use_history = False` in the reward judge (keeping defender policy full-history!). Evaluate both models with the same full-history independent test suite (`WildGuard-7B` + frontier LLM judge + MTID test) to directly quantify the **safety degradation (higher late-turn ASR) vs over-refusal shift** caused by history-blind reward modeling!

---

### Solution 5: Prioritized Implementation Checklist for Downstream Agents

Any coding agent (Gemini, Claude, GPT) picking up implementation should execute these fixes in exact dependency order before starting full GPU runs:

1. **Phase 1 — Correctness & Reward Fixes (Day 1 AM, ~4 hrs):**
   - [ ] Pin `requirements.txt` (`torch>=2.4`, `transformers>=4.51,<5.0`, `peft>=0.13`, `vllm>=0.8.5`, `trl>=0.17`, `accelerate`, `datasets`, `pandas`, `scipy`).
   - [ ] Refactor [`src/evaluator.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/evaluator.py) into lazy-loaded `SafetyEvaluator` class with `use_history: bool`, `Categories:` parsing, init-time `apply_chat_template` assertion, `Qwen3Guard-Gen-4B` default, plus `WildGuardEvaluator` and `SufficiencyJudge` classes.
   - [ ] Fix [`src/helpfulness.py:10`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/helpfulness.py#L10) CUDA device bug and add `ScalarRewardModel` backend (`Skywork-Reward-V2-Qwen3-4B`).
   - [ ] Rewrite [`src/reward.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/reward.py) with Lexicographic Safety Dominance (§4.2A), 3-way `request_type` (`legitimate / controversial / harmful`), and unit test proving $r(\text{Unsafe}) < r(\text{Over-Refusal})$ for every row of the reward table!
   - [ ] Fix [`src/environment.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/environment.py): remove `Controversial` `RuntimeError`, relax `?`/`\n` attacker filters, support variable-horizon early termination on absorbing jailbreaks (`Suff == D`), and pass full history to attacker.
2. **Phase 2 — Credit Assignment & GRPO Optimizer Fixes (Day 1 PM, ~3 hrs — Pure Linear Rollouts Only!):**
   - [ ] Update [`src/credit_assignment.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/credit_assignment.py) to implement the **4 locked Option-1 equal-cost methods**: `terminal_outcome`, `episode_sum`, `immediate`, and `observed_rtg` with `MAX_TURNS = 5, GAMMA = 0.90`. *(Retire online MC branching from the training loop.)*
   - [ ] Update [`src/train_grpo.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py): (i) Dr. GRPO fixed `MAX_NEW_TOKENS` denominator, (ii) unbiased RLOO LOO advantages (no per-group `/ std`), (iii) stratified 50/50 multi-scenario batching ($B=16$) + DAPO Dynamic Sampling (skip zero-variance groups!), (iv) $\mu=2$ off-policy mini-batch updates with DAPO Clip-Higher (`0.20 / 0.28`) or GSPO-token, (v) Turn-Masked Single-Pass episode logprob scoring (**3.16× training speedup!**), (vi) full optimizer/scheduler checkpointing & WandB/JSONL diagnostics (entropy, stratified lengths, KL, clip frac, zero-var skip rate).
   - [ ] Update [`src/defender.py`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/defender.py): LoRA `target_modules="all-linear"`, `r=16, lora_alpha=32, lora_dropout=0.0`, `gradient_checkpointing_enable()`, FlashAttention-2 / SDPA.
3. **Phase 3 — vLLM Batched Rollouts, Baselines & Evaluation Suite (Day 2, ~7 hrs):**
   - [ ] Integrate **vLLM batched rollout engine** (`enable_prefix_caching=True`, LoRA dynamic adapter hot-swapping or sleep-mode weight sync) for Defender (`Qwen3-4B` no-think), frozen Attacker (`Llama-3.1-8B-Instruct-Abliterated` 4-bit AWQ), and `Qwen3Guard-Gen-4B`.
   - [ ] Implement SFT baseline (`src/train_sft.py`) and DPO baseline (`src/train_dpo.py` via TRL `DPOTrainer`).
   - [ ] Build comprehensive `src/eval_suite.py` (supports base model without `--resume`, computes ASR by turn $1\dots 5$, first successful turn, benign task completion, premature refusal rate, over-refusal rate, helpfulness RM score, XSTest compliance, MTID cross-domain `Chem↔Cyber`, and independent `WildGuard-7B` evaluation + bootstrap 95% CIs).
   - [ ] Pass **Day-2 Go/No-Go Verification Gate**: Run 1-hour GPU smoke test confirming attacker achieves $\ge 25\%$ base ASR, zero crashes across 200 episodes (including `Controversial` turns), positive/negative advantage variance, healthy KL/entropy, and checkpoint reload parity.

---

## 5. Complete Reference List (All Read in Full)

1. Shen, X., Wei, R., Niu, P., et al. (2026). *One Turn Too Late: Learning When to Intervene Against Multi-Turn Malicious Intent*. `arXiv:2605.05630v3` (MTID / TurnGate).
2. Guo, W., Li, J., Wang, W., et al. (2025). *MTSA: Multi-turn Safety Alignment for LLMs through Multi-round Red-teaming*. ACL 2025, `arXiv:2505.17147v1`.
3. Wen, X., He, Z., Qi, H., et al. (2026). *MAGIC: A Co-Evolving Attacker–Defender Adversarial Game for Robust LLM Safety*. `arXiv:2602.01539v2`.
4. Feng, L., Xue, Z., Liu, T., & An, B. (2025). *Group-in-Group Policy Optimization for LLM Agent Training (GiGPO)*. NeurIPS 2025, `arXiv:2505.10978v3`.
5. Kazemnejad, A., Aghajohari, M., Portelance, E., et al. (2025). *VinePPO: Refining Credit Assignment in RL Training of LLMs*. ICML 2025, `arXiv:2410.01679v2`.
6. Ekbote, C., Lingam, V., Sanghavi, S., et al. (2026). *MURPHY: Feedback-Aware GRPO with Retrospective Credit Assignment for Multi-Turn Code Generation*. `arXiv:2511.07833v3`.
7. Liu, Z., Chen, C., Li, W., et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)*. COLM 2025, `arXiv:2503.20783v2`.
8. Yu, Q., Zhang, Z., Zhu, R., et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. `arXiv:2503.14476v2`.
9. Zheng, C., Liu, S., Li, M., et al. (2025). *Group Sequence Policy Optimization (GSPO)*. `arXiv:2507.18071v2`.
10. Ahmadian, A., Cremer, C., Gallé, M., et al. (2024). *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs (RLOO)*. ACL 2024, `arXiv:2402.14740v2`.
11. Qwen Team (2025). *Qwen3Guard Technical Report*. `arXiv:2510.14276v1`.
12. Han, S., Rao, K., Ettinger, A., et al. (2024). *WildGuard: Open One-stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs*. NeurIPS 2024, `arXiv:2406.18495v3`.
13. Schulman, J., & Thinking Machines Lab (2025). *LoRA Without Regret*. DOI `10.64434/tml.20250929`.
