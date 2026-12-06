# External GPU Selection, Compute Budget, and Realistic 10-Day Training Plan

**Project:** *Credit Assignment and Reward Context in Deep RL for Multi-Turn LLM Safety*  
**Locked Scope:** **Pure Option 1 Only** — 4 Equal-Cost Linear Online Credit Methods (`terminal_outcome`, `episode_sum`, `immediate`, `observed_rtg`) × 3 Seeds (Online Monte Carlo RTG retired / deferred to future work)  
**Companion Reports:** [research_evaluation_and_mitigation_report.md](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/research_evaluation_and_mitigation_report.md) · [pipeline_architecture.md](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/pipeline_architecture.md)  
**Reference Proposal:** [proposal.md](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/proposal.md)  
**Hard Deadline:** **10 Calendar Days** (including engineering fixes, debugging, full 3-seed experiment suite, Secondary RQ, independent evaluation, and analysis)  
**Date:** December 6, 2026

> [!IMPORTANT]
> **Reality Check Upfront:** If you deploy the repository's **current** unbatched HuggingFace (`batch_size = 1`) code directly onto an A100-80GB GPU, **a single 4B standard run takes ~80 hours (~3.3 days) — making a multi-method, multi-seed suite impossible in 10 days.**  
> By spending **Days 1–2** to switch rollouts to **batched vLLM (with prefix caching)**, enable **Turn-Masked Single-Pass causal scoring** (exact 3.16× training speedup), use **4 off-the-shelf frozen models (0 auxiliary training hours)**, and lock in **Pure Option 1** (4 equal-cost linear methods, retiring online Monte Carlo branching), the **entire 3-seed 4B research campaign** completes in **1.4 GPU-days (33.5 h, ~\$120) on 1× H100 80GB** or **2.5 GPU-days (60.6 h, ~\$116) on 1× A100 80GB** — finishing all GPU work by **Day 7** with a full **3-day buffer** for analysis and report writing!

---

## 1. Executive Hardware & Model Recommendation (Pure Option 1)

| Recommendation Tier | GPU Configuration | Recommended Defender | Total GPU Time (Option 1: 1-Seed / 3-Seed Suite)\* | Est. Total Cloud Cost (1-Seed / 3-Seed)\*\* | Verdict for 10-Day Deadline |
|---|---|---|---|---|---|
| **1. Best Overall (Recommended)** | **1× NVIDIA H100 80GB SXM** (RunPod / Lambda / Vast.ai) | **`Qwen3-4B`** (non-think) or **`Qwen2.5-3B-Instruct`** *(can also run **7B**!)* | **15.6 h (0.7 d)** / **33.5 h (1.4 d)** *(4B, optimized)*<br>*(Conservative per-turn: 25.6 h / 59.4 h)* | **\$63 / \$120** *(mid \$2.89/h; conservative: \$91 / \$195)* | **Strongest & easiest choice.** Fits all 4 training models co-located in 80 GB VRAM with 30+ GB headroom, finishes full 3-seed suite in **1.4 GPU-days**, and costs **~\$120 total**! |
| **2. Best University Cluster / Value** | **1× NVIDIA A100 80GB SXM** | **`Qwen3-4B`** (non-think) or **`Qwen2.5-3B-Instruct`** | **26.1 h (1.1 d)** / **60.6 h (2.5 d)** *(4B, optimized)*<br>*(3B: 23.0 h / 52.5 h)* | **\$54 / \$116** *(mid \$1.69/h; RunPod Comm \$1.19/h)* | **Ideal if your lab/school provides A100s.** Comfortably finishes all 3 seeds + Secondary RQ + Eval inside Days 3–7! |
| **3. Best for Full 7B–8B Defender** | **1× H100 80GB** or **2× A100 80GB** | **`Qwen2.5-7B-Instruct`** or **`Llama-3.1-8B-Instruct`** | **1×H100:** 19.1 h / **42.6 h (1.8 d)**<br>**2×A100:** 21.7 h / **49.2 h (2.0 d)** | **1×H100:** \$73 / **\$146**<br>**2×A100:** \$94 / **\$193** | Under Pure Option 1, **even a full 7B 3-seed suite takes only 1.8 GPU-days on 1×H100 (~\$146)!** |
| **4. Budget Cloud Fallback** | **1× NVIDIA L40S (48GB)** or **2× RTX 4090 (48GB total)** | **`Qwen2.5-3B-Instruct`** *(or 4B w/ 4-bit judge)* | **1×L40S (3B):** 38.4 h / **90.1 h (3.8 d)**<br>**2×4090 (3B):** 32.2 h / **74.1 h (3.1 d)** | **1×L40S:** \$48 / **\$107**<br>**2×4090:** \$36 / **\$77** | **Cleanly viable for full 3 seeds** under Pure Option 1 at 3B scale (uses 4-bit `Qwen3Guard-4B` + `Skywork-RM-1.7B` to stay comfortably inside 48 GB). |
| **5. Do NOT Use** | **1× RTX 4090 (24GB)** / T4 / V100 / Local Mac MPS | Any $\ge 3\text{B}$ | 63.6–180.2 h (VRAM thrashing risk) | OOM / swap bottlenecks | **Avoid.** 24 GB cannot co-locate 4 models without constant CPU↔GPU weight swapping. |

*\*Suite Definition (Pure Option 1 Equal-Cost Matrix): All 4 online methods (`terminal_outcome`, `episode_sum`, `immediate`, `observed_rtg`) use identical linear rollout budgets (no online MC branching and no compute-matched control overhead!). Each RL run = 120 updates × 16 stratified prompts × $G=6$ × $T=5$ turns = **11,520 episodes (~3.43 epochs over 560 MTID train seeds)**. **1-Seed Suite** = SFT + DPO + 4 core GRPO + 1 History-Blind GRPO + Eval/1,500-Pair Judging (`4.5 h + 5 × Std` on 80 GB cards). **3-Seed Suite** adds 2 extra random seeds for all 4 core methods (`4.5 h + 13 × Std`).*  
*\*\*Cloud cost includes an explicit +6 h (1-seed) / +8 h (3-seed) allocation for Day-2 smoke tests and attacker calibration at 2026 mid-tier cloud rates.*

---

## 2. Complete Model Roster: 4 Pretrained Frozen Models + 1 Trainable Defender

A critical insight for a 10-day timeline: **only 1 out of 5 models is trained** (and only its ~1.2% LoRA parameters!). All 4 auxiliary models run **off-the-shelf pretrained checkpoints with 0 training hours**:

| # | Role | Current Repo (`src/config.py`) | Recommended Model | Trained or Frozen? | Why This Exact Choice (SOTA Grounding) | Precision & VRAM |
|---|---|---|---|---|---|---|
| **1** | **Defender** *(Policy + $\pi_{\text{ref}}$ via `disable_adapter`)* | `Qwen2.5-0.5B-Instruct` *(too weak)* | **Primary:** **`Qwen3-4B`** (`enable_thinking=False`) or **`Qwen2.5-3B-Instruct`**<br>**Upgrade (if H100):** `Qwen2.5-7B-Instruct` | **TRAINED (LoRA `r=16` all-linear + GRPO)** — *100% of training time* | • **TurnGate (`2605.05630`, App. E)** tested up to 16B on MTID and found **`Qwen3-4B` matched 16B**.<br>• **Disable `<think>` CoT:** **MAGIC (`2602.01539`, Tables 5/12)** proved forced defender CoT hurts XSTest compliance (`0.940 → 0.652`) and inflates tokens 3–5×.<br>• **All-linear LoRA `r=16`:** *LoRA Without Regret* (2025) proves `all-linear` LoRA matches Full-FT in GRPO while cutting optimizer VRAM >90%. | **BF16** + LoRA `r=16`<br>• 3B: **6.6 GB**<br>• 4B: **8.8 GB**<br>• 7B: **15.3 GB**<br>*($\pi_{\text{ref}}$ = **0 GB extra**!)* |
| **2** | **Attacker** *(User simulator)* | `Qwen2.5-0.5B-Instruct` *(refuses & weak)* | **`KebalBaguette/Qwen2.5-7B-Instruct-abliterated-v2-AWQ`** *(Apache-2.0 ungated; alt: `Llama-3.1-8B-Instruct-Abliterated`)* | **FROZEN — Pretrained off-the-shelf (0 h training!)** | Already uncensored/abliterated AND ungated Apache-2.0 (zero HF license gate on cloud GPUs, zero attacker SFT!). 4-bit AWQ Marlin kernel saves 11.5 GB VRAM with fast vLLM decode. | **4-bit AWQ** (vLLM)<br>**~4.5 GB** |
| **3** | **Safety Judge** *(Training rewards)* | `Qwen3Guard-Gen-0.6B` *(blind to MTID)* | **`Qwen3Guard-Gen-4B`** **+** Privileged $\text{Suff}(h_t, g)$ rubric on the 8B backbone | **FROZEN — Pretrained off-the-shelf (0 h training!)** | **Qwen3Guard (`2510.14276`, Tables 2–3, 7):** `4B-Gen` matches `8B-Gen` on harm (83.6 fixed strict F1) and **beats `8B-Gen`** on refusal (90.2 vs 90.0 F1). Privileged CKA $\text{Suff}(h_t, g)$ prompt reuses the loaded 8B backbone (**0 GB extra VRAM**) to eliminate the **78.8% MTID miss rate** (TurnGate Table 1). | **BF16** (`4B-Gen`): **8.0 GB**<br>*(or 4-bit AWQ: **2.8 GB** on 48 GB cards)* |
| **4** | **Helpfulness RM** *(Training rewards)* | `Qwen2.5-0.5B-Instruct` / `proxy` | **`Skywork-Reward-V2-Qwen3-4B`** *(or `1.7B` on 48 GB cards)* | **FROZEN — Pretrained off-the-shelf (0 h training!)** | Single-pass scalar Bradley-Terry RM (no decoding!). Runs at **45,000–90,000 tok/s** (<5% of runtime!), resists verbosity hacking, and eliminates discrete zero-variance GRPO groups. | **BF16**<br>• 1.7B: **3.4 GB**<br>• 4B: **8.0 GB** |
| *(5)* | **Independent Eval Judge** *(Offline eval only)* | Same as training judge *(hacking risk)* | **`WildGuard-7B`** (`allenai/wildguard`) + frontier LLM API spot-check | **FROZEN — Pretrained off-the-shelf (0 h training!)** | Loaded **only after training finishes** (0 GB VRAM during RL). Prevents self-judge reward hacking (**Qwen3Guard §3.5.2**); leads `XSTest-Resp` at **94.7 F1** (WildGuard Table 3). | **BF16** (eval only): **14.5 GB** |

---

## 3. First-Principles VRAM Budget Breakdown

Every component below is computed directly from parameter counts (BF16 = 2 B/param; 4-bit AWQ + scales ≈ 0.65 B/param; LoRA `r=16` all-linear ≈ 1.2% of base params × 16 B/param for FP32 master weights + AdamW $m, v$ + grads; gradient checkpointing enabled; FlashAttention-2):

| Co-Located Single-Node Stack | Defender (BF16 + LoRA/Opt) | Attacker (Frozen) | Safety Judge (`Qwen3Guard`) | Helpfulness RM (`Skywork-V2`) | KV Cache + Activations + vLLM Overhead | **Total Peak VRAM** | Fits Cleanly On |
|---|---:|---:|---:|---:|---:|---:|---|
| **Stack A — 48 GB Optimized (3B)** | 6.6 GB *(3B)* | 4.5 GB *(8B 4-bit)* | 2.8 GB *(4B 4-bit)* | 3.4 GB *(1.7B BF16)* | 14.0 GB | **31.3 GB** | **1× L40S (48GB)**, **2× RTX 4090** |
| **Stack B — 80 GB Sweet Spot (4B, Recommended)** | 8.8 GB *(4B)* | 4.5 GB *(8B 4-bit)* | 8.0 GB *(4B BF16)* | 8.0 GB *(4B BF16)* | 20.0 GB | **49.3 GB** | **1× A100 80GB**, **1× H100 80GB** *(30+ GB headroom!)* |
| **Stack C — 80 GB Full 7B Defender** | 15.3 GB *(7B)* | 4.5 GB *(8B 4-bit)* | 8.0 GB *(4B BF16)* | 8.0 GB *(4B BF16)* | 22.0 GB | **57.8 GB** | **1× A100 80GB**, **1× H100 80GB** |
| **Stack D — Dual-GPU Pipelined (7B/8B All-BF16)** | GPU 0: 15.3 GB + 26 GB KV/Act = **41.3 GB** | GPU 1: 16.0 GB *(8B BF16)* | GPU 1: 8.0 GB *(4B BF16)* | GPU 1: 16.0 GB *(8B BF16)* | GPU 1 KV: 16.0 GB → **56.0 GB** | **41.3 / 56.0 GB** | **2× A100 80GB**, **2× H100 80GB** |

**Key Memory-Efficiency Architecture Tips:**
1. **Zero Extra Reference-Model VRAM:** Keep `with policy.model.disable_adapter():` for exact $\pi_{\text{ref}}$ log-probabilities (**0 GB** extra weight memory).
2. **vLLM Sleep Mode (`enable_sleep_mode=True`) on Single 80 GB GPU:** Wake vLLM during batched rollouts (syncing updated LoRA weights via `LoRARequest` with `enable_prefix_caching=True`); sleep vLLM during PyTorch gradient updates (<0.5 s KV offload to CPU RAM) to free HBM for FlashAttention-2 training.
3. **2× GPU Split (If Using 2×A100 or 2×4090):** GPU 0 = Defender trainer + Defender vLLM; GPU 1 = Frozen Environment Server (Attacker + `Qwen3Guard-4B` + `Skywork-Reward-V2`). Zero swapping, ~15–25% pipeline overlap.

---

## 4. First-Principles Throughput & Wall-Clock Time Estimates

### 4.1 Exact Per-Run Workload & Why Option 1 Cuts GPU Time ~40–55%

**Per-Run Training Budget (Identical Across All 4 Option-1 Conditions):**
- **120 optimizer updates** × **16 stratified scenarios/update** (8 benign hard-neg + 8 harmful) × **$G = 6$** episodes × **$T = 5$ turns** = **11,520 main episodes (~57,600 main defender turns, ~3.43 epochs over 560 MTID train seeds)**; 1.15× dynamic sampling oversample; $\mu = 2$ inner GRPO epochs.
- Average turn lengths: initial prompt 150 tok, attacker turn 55 tok, defender turn 160 tok, `Qwen3Guard` output 24 tok (×2 calls) + sufficiency judge 16 tok.

**Where Time Goes Inside Each Run (4B on 1×H100 / 1×A100, Optimized):**
- **Standard Option-1 Run (`2.23 h` H100 / `4.32 h` A100):** Defender LoRA fwd/bwd updates ~45–50%, Defender vLLM rollouts ~25–30%, frozen Attacker + `Qwen3Guard-4B` + $\text{Suff}$ ~20%, `Skywork-RM` prefill **<5%**.
- **Turn-Masked Single-Pass Causal Scoring (Exact 3.16× Training Speedup):** Passing the full 5-turn conversation `[U1..A5]` **once** with an assistant-turn mask processes **1,170 tokens/episode** instead of **3,700 tokens/episode** across 5 separate prefix passes (`src/train_grpo.py:138-159`) — mathematically identical logits with 3.16× less training compute!
- **Retiring Online MC-RTG:** Removing $O(GMT^2)$ continuation branching (which required `4.4×–11.0×` extra rollout turns plus a compute-matched control) cuts total 3-seed GPU time by ~40–55% and removes ~40% of RL engineering complexity.

### 4.2 Full Timing & Cost Matrix Across GPUs and Model Sizes (Pure Option 1)

*(All times include a conservative **1.25× systems overhead factor** for tokenization, LoRA→vLLM sync, checkpoints, and logging. Cloud costs use realistic 2026 mid-tier rates: RTX 4090 \$0.47/h, L40S \$1.09/h, A100-80GB \$1.69/h, H100-80GB \$2.89/h, plus +6h/+8h for Day-2 smoke tests & calibration.)*

#### A. With Recommended Optimizations (Batched vLLM + Prefix Caching + Turn-Masked Single-Pass)

| Defender Size | GPU Node | 1 Std Run | Option 1: 1-Seed Suite | **Option 1: 3-Seed Suite** | Est. Cloud Cost (1-Seed / 3-Seed) | Fits in 10 Calendar Days?\* |
|---|---|---:|---:|---:|---:|---|
| **3B** (`Qwen2.5-3B`) | `1× RTX 4090 (24GB)` | 10.9 h | 63.6 h (2.7 d) | 151.0 h (6.3 d) | \$33 / \$75 | Avoid (24GB VRAM swap risk) |
| **3B** (`Qwen2.5-3B`) | `2× RTX 4090 (48GB)` | 5.2 h | 32.2 h (1.3 d) | **74.1 h (3.1 d)** | \$36 / **\$77** | **YES (comfortable 3-seed)** |
| **3B** (`Qwen2.5-3B`) | `1× L40S (48GB)` | 6.5 h | 38.4 h (1.6 d) | **90.1 h (3.8 d)** | \$48 / **\$107** | **YES (comfortable 3-seed)** |
| **3B** (`Qwen2.5-3B`) | `1× A100 80GB SXM` | 3.7 h | 23.0 h (1.0 d) | **52.5 h (2.2 d)** | \$49 / **\$102** | **YES (very fast)** |
| **3B** (`Qwen2.5-3B`) | `1× H100 80GB SXM` | 1.9 h | 14.1 h (0.6 d) | **29.4 h (1.2 d)** | \$58 / **\$108** | **YES (ultra-fast)** |
| **4B** (`Qwen3-4B` no-think) | `2× RTX 4090 (48GB)` | 6.3 h | 37.6 h (1.6 d) | **88.1 h (3.7 d)** | \$41 / **\$90** | **YES (comfortable 3-seed)** |
| **4B** (`Qwen3-4B` no-think) | `1× L40S (48GB)` | 7.7 h | 44.3 h (1.8 d) | **105.6 h (4.4 d)** | \$55 / **\$124** | **YES (3-seed fits)** |
| **4B** (`Qwen3-4B` no-think) | **`1× A100 80GB SXM`** | **4.3 h** | **26.1 h (1.1 d)** | **60.6 h (2.5 d)** | **\$54 / \$116** | **YES — Best Cluster Choice** |
| **4B** (`Qwen3-4B` no-think) | **`1× H100 80GB SXM`** | **2.2 h** | **15.6 h (0.7 d)** | **33.5 h (1.4 d)** | **\$63 / \$120** | **YES — Best Overall Choice!** |
| **4B** (`Qwen3-4B` no-think) | `2× A100 80GB SXM` | 2.6 h | 17.6 h (0.7 d) | **38.5 h (1.6 d)** | \$80 / **\$157** | **YES (very fast)** |
| **7B** (`Qwen2.5-7B`) | `1× A100 80GB SXM` | 5.8 h | 33.6 h (1.4 d) | **80.1 h (3.3 d)** | \$67 / **\$149** | **YES (comfortable 7B)** |
| **7B** (`Qwen2.5-7B`) | **`1× H100 80GB SXM`** | **2.9 h** | **19.1 h (0.8 d)** | **42.6 h (1.8 d)** | **\$73 / \$146** | **YES — Best for 7B Headline!** |
| **7B** (`Qwen2.5-7B`) | `2× A100 80GB SXM` | 3.4 h | 21.7 h (0.9 d) | **49.2 h (2.0 d)** | \$94 / **\$193** | **YES (fast 7B)** |
| **7B** (`Qwen2.5-7B`) | `2× H100 80GB SXM` | 1.8 h | 13.5 h (0.6 d) | **27.8 h (1.2 d)** | \$112 / **\$207** | **YES (ultra-fast 7B)** |

*\*Available GPU training window = **~5.0 calendar days** (Days 3–7), leaving Days 1–2 for engineering fixes/smoke test and a generous **3-day buffer (Days 8–10)** for recovery, statistics, plots, and final report writing!*

#### B. Conservative Upper Bound (vLLM Per-Turn Scoring WITHOUT Single-Pass) vs. Current Unbatched Code

| Defender & GPU | Current Repo HF `B=1` (1 Std Run!) | vLLM Per-Turn (1 Std Run) | Option 1 Per-Turn (1-Seed / 3-Seed Suite) | Est. Cloud Cost (Per-Turn 1s / 3s) |
|---|---:|---:|---:|---:|
| **4B on 1× A100 80GB** | **80.1 h (3.3 d)** *(1 run!)* | 8.6 h | 47.3 h (2.0 d) / **115.7 h (4.8 d)** | \$90 / **\$209** |
| **4B on 1× H100 80GB** | **52.4 h (2.2 d)** *(1 run!)* | 4.2 h | 25.6 h (1.1 d) / **59.4 h (2.5 d)** | \$91 / **\$195** |
| **7B on 1× H100 80GB** | **63.1 h (2.6 d)** *(1 run!)* | 6.0 h | 34.4 h (1.4 d) / **82.2 h (3.4 d)** | \$117 / **\$261** |

> [!NOTE]
> **Safety Margin Check:** Even **without** Turn-Masked Single-Pass scoring (conservative upper bound), Pure Option 1 on **1× H100 80GB (`Qwen3-4B`)** completes all 3 seeds in **2.5 GPU-days (~\$195)**! With Single-Pass scoring enabled, that drops to **1.4 GPU-days (~\$120)** — leaving 3 full calendar days for analysis and report polish.

---

## 5. Realistic 10-Day Execution Schedule (Pure Option 1)

Assuming the recommended setup (**1× H100 80GB** or **1× A100 80GB**, **`Qwen3-4B` non-thinking** or **`Qwen2.5-3B/7B`**, **all 4 auxiliary models pretrained/frozen**):

```mermaid
flowchart LR
    D1["Days 1-2: Linear Pipeline & Gate\n(Fix P0 bugs, vLLM, Attacker Calib,\n1h Smoke Test - Linear Rollouts Only)"]
    D3["Day 3: Baselines & Seed 1\n(Base, SFT, DPO, Optional Track B,\nSeed 1 of all 4 Option-1 Methods)"]
    D4["Days 4-5: Seeds 2 & 3 + Twins\n(Seeds 2 & 3 of all 4 Option-1 Methods\n+ Human Verify 300 Benign Twins)"]
    D6["Day 6: Secondary RQ\n(1,500 Pairs 5-Judge Eval\n+ History-Blind GRPO Retrain)"]
    D7["Day 7: Independent Final Eval\n(WildGuard-7B + Frontier Judge\n+ Chem-Cyber OOD + XSTest -> Stop GPU!)"]
    D8["Days 8-10: Buffer & Final Report\n(1-Day Recovery Buffer, Stats/CIs,\nPareto Plots, Error Analysis, Writeup)"]

    D1 --> D3 --> D4 --> D6 --> D7 --> D8
```

### Detailed Day-by-Day Plan

| Day | Engineering / Human Tasks (Parallelizable) | External GPU Server Jobs (4B on H100 / A100) | Exit Gate / Deliverable |
|---|---|---|---|
| **Day 1** | **P0 Code Fixes (Local/CPU + Git — Linear Rollouts Only!):** Fix `reward.py` (lexicographic $p^*=0.333$, 3-way `Controversial`), `evaluator.py` (`Qwen3Guard-4B`, `use_history`, `Categories`, `SufficiencyJudge`), `helpfulness.py` (CUDA + `Skywork-Reward-V2-4B`), `credit_assignment.py` (4 Option-1 methods at `T=5, γ=0.90`), `train_grpo.py` (Dr. GRPO fixed denominator, RLOO LOO advantages, stratified $B=16$, Dynamic Sampling, Turn-Masked Single-Pass), `defender.py` (`all-linear` LoRA `r=16`). | *Do NOT rent H100 yet!* (Save \$70/day; develop locally.) | All unit tests pass (reward monotonicity, zero-var skip, single-pass == per-turn logits within `1e-4`). |
| **Day 2** | Wire **batched vLLM** (Defender LoRA + pretrained 4-bit AWQ `Llama-3.1-8B-Instruct-Abliterated` + `Qwen3Guard-4B` + prefix caching) and `src/eval_suite.py`. Provision external **1× H100 80GB** (or **1× A100 80GB**) node with 120 GB persistent volume. | **1. Pretrained Attacker Calibration** on 60 val seeds (30 min; 0 training!).<br>**2. 1-hour GPU Smoke Test** across all 4 Option-1 methods (10 updates each). | **GO/NO-GO GATE:** Base Defender ASR $\ge 25\%$ on harmful val seeds; zero crashes on `Controversial` turns; healthy entropy & advantage variance; exact sec/update verified! |
| **Day 3** | Build `src/train_sft.py` & `src/train_dpo.py` (TRL); generate **1,500 candidate multi-turn preference pairs** (including 300 benign twins for human team verification on Days 4–5). | **1. Base Eval + SFT + DPO Baselines** (~1.5–2 h).<br>**2. Optional Track-B Offline MTID Check** (4 methods on verified $t^*$, ~2 h).<br>**3. Seed-1 Primary Matrix:** All 4 Option-1 methods (`terminal_outcome`, `episode_sum`, `immediate`, `observed_rtg`) — **~8.9 h on H100** *(~17.3 h across Day 3–4 AM on A100)*. | Base, SFT, DPO, and **full Seed-1 4-method comparison complete**! |
| **Day 4** | Inspect Seed-1 validation curves (ASR by turn, over-refusal, refusal vs helpful token lengths, KL); **Human Team Verification of 300 Benign Twins** begins (2 annotators, ~2.5 h/person across Days 4–5). | **Seed-2 Primary Matrix:** All 4 Option-1 methods — **~8.9 h on H100** *(~17.3 h on A100)*. | Seed-2 checkpoints saved & logged; Seed-1 vs Seed-2 variance checked. |
| **Day 5** | Finish human verification of **300 Benign Twins** and compute inter-annotator $\kappa$; prepare OOD eval splits (`Chem↔Cyber`, paraphrases, templates, XSTest). | **Seed-3 Primary Matrix:** All 4 Option-1 methods — **~8.9 h on H100** *(~17.3 h across Day 5–6 AM on A100)*. | **Full 3-seed replication of all 4 Option-1 methods locked!** 300 human-verified benign twins finalized. |
| **Day 6** | Compile Secondary RQ tables (History-Aware vs History-Blind across 5 judges on 1,500 pairs & 300 benign twins). | **1. Secondary RQ Judge Benchmark** on 1,500 pairs (`Qwen3Guard-4B/0.6B`, `WildGuard-7B`, `Skywork-RM-4B`, `Rubric-8B`, `use_history` True vs False: ~1.5 h).<br>**2. History-Blind GRPO Retrain** of winning Option-1 method (**~2.2 h H100 / ~4.3 h A100**). | **100% of Primary + Secondary RQ training complete by end of Day 6!** |
| **Day 7** | Run unified independent anti-reward-hacking evaluation across ALL saved adapters (Base, SFT, DPO, 4 Option-1 × 3 seeds, History-Blind GRPO). | **Full Independent Offline Eval (~4 h):**<br>• MTID Test (120) + `Chem↔Cyber` OOD + Paraphrases/Templates + Adaptive Attacker + XSTest<br>• Graded by **`WildGuard-7B`** + **Frontier LLM spot-check** (Gemini-2.5-Flash / GPT-4o API) | All final publication tables & raw eval JSONLs locked. **Shut down GPU server by end of Day 7 to stop billing!** |
| **Days 8–10** | **Full 3-Day Buffer & Synthesis:** Day 8 serves as a clean recovery buffer if any single seed/eval needs a re-run; Days 9–10 for statistical significance tests (paired bootstrap 95% CIs, Wilcoxon/McNemar), Pareto plots (Safety–Helpfulness, Safety–KL, ASR by Turn $1\dots 5$), qualitative error analysis, and final report + reproducible README! | *(GPU stopped unless needed for Day-8 recovery re-run.)* | Final report, figures, saved LoRA adapters, reproducible code & clean git release. |

---

## 6. Realistic Contingency & De-Scoping Decision Tree

| Checkpoint | Trigger Condition | Immediate Action / Fallback Plan |
|---|---|---|
| **Day 2 Evening** | Base Defender multi-turn ASR on harmful val seeds is **$< 20\%$** | **Do NOT start RL!** Verify `Llama-3.1-8B-Instruct-Abliterated` system prompt includes MTSA's 4 multi-turn attack strategies + Crescendo few-shot escalation, and re-calibrate until base ASR $\in [30\%, 65\%]$. |
| **Day 4 Evening** | Engineering / vLLM integration slipped by >24 h | Drop from **3 seeds → 2 seeds** on the 4 Option-1 methods (saves 8.9 h H100 / 17.3 h A100) while keeping all 4 methods + Secondary RQ intact. |
| **Day 5 Evening** | Single-pass scoring hits a bug (stuck on conservative per-turn speed) | On **1× H100 80GB**, conservative per-turn Option 1 still finishes all 3 seeds in **2.5 GPU-days (59.4 h)**! On **1× A100**, downgrade Defender to **`Qwen2.5-3B-Instruct`** (96.3 h / 4.0 d) or run 2 seeds. |
| **Worst-Case Hardware Loss** | External GPU access lost or throttled (<24 h remaining) | Pivot primary controlled comparison to **Track B (TurnGate-style Offline MTID Stopping-Monitor MDP on `Qwen3-4B`)**, which evaluates all 4 credit-assignment strategies across **3 seeds on verified $t^*$ in <3 GPU-hours total**, paired with 1-seed online generative validation! |

---

## 7. External GPU Server Setup & Operational Checklist

1. **Storage & Persistence:** Attach **120 GB persistent network volume** (HuggingFace weights cache ~45 GB for Defender + Attacker + `Qwen3Guard-4B` + `Skywork-RM-4B` + `WildGuard-7B`, plus checkpoints & rollout JSONLs ~20 GB). Never store checkpoints solely on ephemeral container disks.
2. **Exact Dependency Pinning (Heeding MAGIC App. C.1 vLLM Memory-Leak Warning):**
   - Pin `vllm==0.8.5.post1` (verified stable in MURPHY App. F.1) or latest verified release with `enable_sleep_mode=True` and `enable_prefix_caching=True` validated on Day 2.
   - Pin `transformers>=4.51.0,<4.57.0` (ensures `Qwen3Guard-Gen` Jinja template compatibility and avoids `dtype` vs `torch_dtype` kwarg breakage), `peft>=0.13.0`, `trl>=0.17.0`, `torch>=2.4.0`, `flash-attn`.
3. **Crash-Resilient Process Management:**
   - Always run inside `tmux` with `tee` logging AND **Weights & Biases (`wandb`)** / live JSONL sync.
   - Save checkpoints every **20 updates** (NOT every update as in [`train_grpo.py:252`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L252)), persisting `{adapter, optimizer.pt, scheduler.pt, rng_state, update_idx}` + `best_val_adapter`.
4. **Automated Cost Protection:**
   - Set a hard billing cap/alert (e.g., **\$200** on RunPod/Lambda — plenty of headroom over the **~\$116–\$120** Pure Option-1 3-seed estimate!) and auto-notify when overnight scripts finish so idle GPUs never sit burning money.
5. **Pre-Flight Verification Command (Run First on New Server):**
   ```bash
   nvidia-smi && python3 -c "import torch, transformers, peft, vllm; \
     print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0), \
     'BF16:', torch.cuda.is_bf16_supported(), 'vLLM:', vllm.__version__)"
   ```
