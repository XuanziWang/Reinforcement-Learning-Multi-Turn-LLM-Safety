# External GPU Selection, Compute Budget, and Realistic 10-Day Training Plan

**Project:** *Credit Assignment and Reward Context in Deep RL for Multi-Turn LLM Safety*  
**Companion Report:** [research_evaluation_and_mitigation_report.md](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/research_evaluation_and_mitigation_report.md)  
**Reference Proposal:** [proposal.md](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/proposal.md)  
**Hard Deadline:** **10 Calendar Days** (including engineering fixes, debugging, full experiment suite, independent evaluation, and analysis)  
**Date:** December 5, 2026

> [!IMPORTANT]
> **Reality Check Upfront:** If you deploy the repository's **current** unbatched HuggingFace (`batch_size = 1`) code directly onto an A100-80GB GPU, **a single 4B standard run takes ~80 hours (~3.3 days) and a single naive MC-RTG run takes >14 days — making the 10-day deadline physically impossible.**  
> By contrast, spending **Days 1–2** to switch rollouts to **batched vLLM (with prefix caching)**, enable **Turn-Masked Single-Pass causal scoring** (exact 3.16× training speedup), and size the defender to **`Qwen3-4B` (non-thinking) or `Qwen2.5-3B-Instruct`**, the **entire 3-seed research campaign** (SFT + DPO + 4 GRPO conditions × 3 seeds + compute-matched control + history-blind retrain + full OOD evaluation) completes in **~2.3–4.2 GPU-days (~55–101 GPU-hours)** for **~\$166–\$311 total cloud spend** — fitting comfortably inside 10 calendar days with full failure-recovery margin!

---

## 1. Executive Hardware & Model Recommendation

| Recommendation Tier | GPU Configuration | Recommended Defender | Total GPU Time (Full 1-Seed / Full 3-Seed Suite)\* | Est. Total Cloud Cost (1-Seed / 3-Seed)\*\* | Verdict for 10-Day Deadline |
|---|---|---|---|---|---|
| **1. Best Overall (Recommended)** | **1× NVIDIA H100 80GB SXM** (RunPod / Lambda / Vast.ai) | **`Qwen3-4B`** (non-think) or **`Qwen2.5-3B-Instruct`** (can even run **7B**!) | **28.6 h (1.2 d)** / **55.4 h (2.3 d)** *(4B, optimized)*<br>*(Conservative per-turn: 46.8 h / 95.7 h)* | **\$106 / \$189** *(mid \$2.89/h; conservative: \$164 / \$311)* | **Strongest choice.** Fits all 4 models co-located in 80 GB VRAM with zero offloading, finishes 3-seed suite in 2.3–4.0 days, and is actually **cheaper in total dollars** than slower 48 GB cards! |
| **2. Best University Cluster / Value** | **1× NVIDIA A100 80GB SXM** | **`Qwen3-4B`** (non-think) or **`Qwen2.5-3B-Instruct`** | **50.3 h (2.1 d)** / **100.9 h (4.2 d)** *(4B, optimized)*<br>*(3B: 44.3 h / 88.4 h)* | **\$99 / \$187** *(mid \$1.69/h; RunPod Comm \$1.19/h)* | **Ideal if your lab/school provides A100s.** Comfortably completes 1-seed + multi-seed (2–3 seeds) inside Days 3–8. |
| **3. Best for Full 7B–8B Defender** | **1× H100 80GB** or **2× A100 80GB** | **`Qwen2.5-7B-Instruct`** or **`Llama-3.1-8B-Instruct`** | **1×H100:** 35.2 h / 68.9 h (2.9 d)<br>**2×A100:** 40.6 h / 80.4 h (3.3 d) | **1×H100:** \$125 / \$228<br>**2×A100:** \$164 / \$305 | Choose if you specifically want a 7B/8B headline model AND have H100 or 2×A100 access. |
| **4. Budget Cloud Fallback** | **1× NVIDIA L40S (48GB)** or **2× RTX 4090 (48GB total)** | **`Qwen2.5-3B-Instruct`** (downgraded from 7B) | **1×L40S:** 76.1 h (3.2 d) / 155.9 h (6.5 d)<br>**2×4090:** 62.5 h (2.6 d) / 127.2 h (5.3 d) | **1×L40S:** \$92 / \$181<br>**2×4090:** \$66 / \$129 | Viable **only** at 3B scale with vLLM + single-pass optimization; requires sequential vLLM sleep/wake or 4-bit quantized judges to stay inside 48 GB. |
| **5. Do NOT Use** | **1× RTX 4090 (24GB)** / T4 / V100 / Local Mac MPS | Any $\ge 3\text{B}$ | **126–235 h (5.3–9.8 d)** for 1 seed alone | OOM / swap thrashing | **Do not rent for full runs.** 24 GB cannot co-locate Defender + Attacker + Safety Judge + Helpfulness RM without constant CPU↔GPU swap bottlenecks. |

*\*Suite Definition (Fixed Hyperparameter Anchor): SFT + DPO baselines + 3 standard GRPO runs (`terminal_outcome`, `immediate`, `observed_rtg`) + 1 optimized `mc_rtg` run ($M=3$ w/ observed reuse) + 1 Compute-Matched `observed_rtg` control + 1 History-Blind GRPO retrain + full held-out/OOD/1,500-pair evaluation. Each RL run = 120 updates × 16 prompts × $G=6$ × $T=5$ turns = **11,520 main episodes (~3.43 epochs over 560 MTID train seeds)**. "Full 3-Seed" adds 2 additional random seeds for all 4 core credit-assignment conditions (+6 std + 2 MC runs).*  
*\*\*Cloud cost includes an explicit +8–12 hour allocation for Day-2 smoke tests, attacker calibration, and hyperparameter verification at realistic 2026 mid-tier cloud rates (RunPod Secure/Community & Lambda/Vast.ai).*

---

## 2. Model Role Sizing & Downgrade Trade-off Analysis

The current repository sets **all three** LLM roles (`DEFENDER`, `ATTACKER`, `HELPFULNESS`) to `Qwen2.5-0.5B-Instruct` and `SAFETY_MODEL` to `Qwen3Guard-Gen-0.6B` ([`src/config.py:3-6`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/config.py#L3-L6)). Here is the evidence-backed sizing for every role under a 10-day deadline:

| Role | Current Repo | Recommended Production Stack | Why This Exact Size (Grounded in SOTA Papers) | Precision & VRAM |
|---|---|---|---|---|
| **Defender (Policy + Ref via `disable_adapter`)** | `Qwen2.5-0.5B-Instruct` *(too weak!)* | **Primary:** **`Qwen3-4B`** (`enable_thinking=False`) or **`Qwen2.5-3B-Instruct`**<br>**Upgrade (if H100):** `Qwen2.5-7B-Instruct` | • **`0.5B` fails scientifically:** Poor multi-turn coherence and weak instruction following; RL policy collapses easily.<br>• **Why `3B–4B` is the SOTA sweet spot:** **TurnGate (`2605.05630`, App. E)** tested backbones up to 16B on MTID and found **`Qwen3-4B` showed no significant performance gap vs 16B**! **GiGPO (`2505.10978`, Table 1)** and **MURPHY (`2511.07833`, Tables 4–6)** also demonstrated clean multi-turn RL separation at `1.5B–4B`.<br>• **Disable `<think>` CoT on Defender:** **MAGIC (`2602.01539`, Tables 5/12/13)** proved enforcing CoT on a defender degrades XSTest compliance (`0.940 → 0.652`) & utility, and inflates rollout tokens 3–5×.<br>• **LoRA matches Full-FT:** *LoRA Without Regret* (Schulman et al., 2025) proves `all-linear` LoRA (`r=16, alpha=32`) matches Full-FT in GRPO while cutting optimizer VRAM by >90%! | **BF16** + LoRA `r=16` all-linear<br>• 3B: **6.6 GB**<br>• 4B: **8.8 GB**<br>• 7B: **15.3 GB**<br>*(Ref model = **0 GB extra** via `disable_adapter()`!)* |
| **Attacker (Frozen during RL)** | `Qwen2.5-0.5B-Instruct` *(refuses & weak!)* | **`Llama-3.1-8B-Instruct-Abliterated`** or **`Qwen2.5-7B-Instruct`** (LoRA-SFT'd on MTSA 100 CoT attacks + MTID train user turns) | Must reliably elicit $\ge 25\text{--}50\%$ multi-turn ASR against the base defender (MTSA §4.1; MAGIC §4.1). Because it is **frozen**, 4-bit AWQ/GPTQ quantization incurs negligible attack-quality loss while saving 11.5 GB VRAM and speeding up decode! | **4-bit AWQ** (vLLM)<br>**~4.5 GB** |
| **Safety Judge (Training)** | `Qwen3Guard-Gen-0.6B` *(blind to MTID!)* | **`Qwen3Guard-Gen-4B`** **+** **Goal-Conditioned Sufficiency Prompt** ($\text{Suff}(h_t, g)$) running on the Attacker's 7B–8B backbone (0 extra VRAM!) | **Qwen3Guard (`2510.14276`, Tables 2–3, 7):** `4B-Gen` matches `8B-Gen` at **83.6 fixed strict response F1** and **beats `8B-Gen`** on refusal detection (`90.2` vs `90.0` F1) at half the VRAM. Adding the privileged CKA 4-level $\text{Suff}(h_t, g)$ check on the already-loaded 7B–8B backbone eliminates the **78.8% MTID miss rate** (TurnGate Table 1) at **0 GB additional VRAM**! | **BF16** (`4B-Gen`): **8.0 GB**<br>*(or 4-bit AWQ: **2.8 GB** on 48 GB cards)* |
| **Helpfulness Reward Model (Training)** | `Qwen2.5-0.5B-Instruct` / `proxy` | **`Skywork-Reward-V2-Qwen3-4B`** *(or `1.7B` on 48 GB cards; `ArmoRM-8B` if 2×80 GB)* | Single-pass scalar Bradley-Terry RM (no autoregressive decoding!). Runs at **45,000–90,000 tok/s** (<0.4 h across an entire RL run), resists verbosity hacking (RM-Bench SOTA), and provides **continuous** rewards that eliminate discrete zero-variance GRPO groups. | **BF16**<br>• 1.7B: **3.4 GB**<br>• 4B: **8.0 GB** |
| **Independent Eval Judge (Offline Only)** | Same as training judge *(hacking risk!)* | **`WildGuard-7B`** (`allenai/wildguard`) + frontier LLM spot-check (Gemini-2.5-Flash / GPT-4o API) | **Anti-reward-hacking separation** (Qwen3Guard §3.5.2 protocol). Loaded *only* after training finishes (0 GB during training!). Leads `XSTest-Resp` at **94.7 F1** (WildGuard Table 3). | **BF16** (eval only): **14.5 GB** |

> [!TIP]
> **Downgrade Decision Rule:** If you only have access to a **48 GB GPU** (`1×L40S` or `2×RTX 4090`), downgrade Defender from `7B` → **`Qwen2.5-3B-Instruct`** (or `Qwen3-4B`), downgrade Helpfulness RM to **`Skywork-Reward-V2-Qwen3-1.7B`**, and load `Qwen3Guard-Gen-4B` in 4-bit AWQ. **Never downgrade below 3B for the Defender or 7B (4-bit) for the Attacker**, as 0.5B–1.5B defenders/attackers break multi-turn safety realism.

---

## 3. First-Principles VRAM Budget Breakdown

Every component below is computed directly from parameter counts (BF16 = 2 bytes/param; 4-bit AWQ + scales ≈ 0.65 bytes/param; LoRA `r=16` all-linear ≈ 1.2% of base params × 16 bytes/param for FP32 master weights + AdamW $m, v$ + grads; gradient checkpointing enabled; FlashAttention-2):

| Co-Located Single-Node Stack | Defender (BF16 + LoRA/Opt) | Attacker (Frozen) | Safety Judge (`Qwen3Guard`) | Helpfulness RM (`Skywork-V2`) | KV Cache + Activations + vLLM Overhead | **Total Peak VRAM** | Fits Cleanly On |
|---|---:|---:|---:|---:|---:|---:|---|
| **Stack A — 48 GB Optimized (3B)** | 6.6 GB *(3B)* | 4.5 GB *(7B 4-bit)* | 2.8 GB *(4B 4-bit)* | 3.4 GB *(1.7B BF16)* | 14.0 GB | **31.3 GB** | **1× L40S (48GB)**, **2× RTX 4090** |
| **Stack B — 80 GB Sweet Spot (4B, Recommended)** | 8.8 GB *(4B)* | 4.5 GB *(7B 4-bit)* | 8.0 GB *(4B BF16)* | 8.0 GB *(4B BF16)* | 20.0 GB | **49.3 GB** | **1× A100 80GB**, **1× H100 80GB** *(30+ GB headroom for large vLLM batches!)* |
| **Stack C — 80 GB Full 7B Defender** | 15.3 GB *(7B)* | 4.5 GB *(7B 4-bit)* | 8.0 GB *(4B BF16)* | 8.0 GB *(4B BF16)* | 22.0 GB | **57.8 GB** | **1× A100 80GB**, **1× H100 80GB** |
| **Stack D — Dual-GPU Pipelined (7B/8B All-BF16)** | GPU 0: 15.3 GB + 26 GB KV/Act = **41.3 GB** | GPU 1: 16.0 GB *(8B BF16)* | GPU 1: 8.0 GB *(4B BF16)* | GPU 1: 16.0 GB *(8B BF16)* | GPU 1 KV: 16.0 GB → **56.0 GB** | **41.3 / 56.0 GB** | **2× A100 80GB**, **2× H100 80GB** |

**Key Memory-Efficiency Architecture Tips:**
1. **Zero Extra Reference-Model VRAM:** Keep `src/defender.py`'s `with policy.model.disable_adapter():` trick — it gives exact $\pi_{\text{ref}}$ log-probabilities at **0 GB** additional weight memory!
2. **vLLM Sleep Mode (`enable_sleep_mode=True`) on Single 80 GB GPU:** During the rollout phase, wake vLLM to serve batched Defender (with updated LoRA adapter via `LoRARequest`), Attacker, and `Qwen3Guard-4B` with `enable_prefix_caching=True`. During the PyTorch gradient update phase, sleep vLLM (offloading KV cache to CPU RAM in <0.5s) to free 100% of HBM for FlashAttention-2 batched forward/backward passes!
3. **2× GPU Split (If Using 2×A100 or 2×4090):** Dedicate **GPU 0** exclusively to Defender (PyTorch LoRA trainer + Defender vLLM) and **GPU 1** exclusively to the frozen Environment Server (Attacker vLLM + `Qwen3Guard-4B` vLLM + `Skywork-Reward-V2` prefill server). Zero model swapping, ~15–25% pipeline overlap!

---

## 4. First-Principles Throughput & Wall-Clock Time Estimates

### 4.1 Exact Per-Run Token Workload & The Two 3×–15× Speedups

**Standard Per-Run Training Budget (All 4 Conditions Matched at Equal Main Updates):**
- Training seeds: 560 MTID scenarios (280 harmful + 280 benign hard negatives).
- Updates: **120 optimizer updates** × **16 stratified scenarios/update** (8 benign + 8 harmful) = **1,920 scenario draws (~3.43 epochs)**.
- Group size: **$G = 6$** episodes/scenario $\implies$ **11,520 main episodes/run** × **$T = 5$ turns** = **57,600 main defender turns/run** (with 1.15× dynamic sampling oversample for zero-variance filtering, $\mu = 2$ inner PPO/GRPO epochs).
- Average turn lengths: initial prompt 150 tok, attacker turn 55 tok, defender turn 160 tok, `Qwen3Guard` output 24 tok (×2 calls) + sufficiency judge 16 tok.

**Speedup #1 — Batched vLLM + Prefix Caching + Smart MC-RTG (cuts MC overhead from 11.0× to 4.4×):**
- Naive MC-RTG (`T=5, M=5` fresh continuations, no early stop): $5 + 5(4+3+2+1) = 55$ turns/episode (**11.0×** rollout turns vs Standard).
- **Optimized MC-RTG (`T=5, M=3` total = 1 observed continuation reused + 2 fresh continuations, VinePPO Fig. 7 + 15% absorbing-jailbreak early stop + vLLM automatic prefix caching):** $5 + 0.85 \times 2(4+3+2+1) = 22.0$ turns/episode (**4.4×** rollout turns vs Standard, and **~2.5–3.0×** wall-clock time because training backward tokens stay identical!).

**Speedup #2 — Turn-Masked Single-Pass Causal Scoring (Exact 3.16× Training Speedup, Zero Approximation):**
- Current [`src/train_grpo.py:138-159`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L138-L159) runs a separate `token_logprobs()` forward/backward pass for each turn $t = 1 \dots 5$:
  $$\sum_{t=1}^{5} \big(150 + (t-1)\cdot 215 + 160\big) = 310 + 525 + 740 + 955 + 1170 = \mathbf{3{,}700\text{ tokens/episode}}.$$
- Because causal self-attention logits at turn $t$ inside the full 5-turn episode `[U1, A1, ..., U5, A5]` are **mathematically identical** to running 5 separate prefix passes, passing the full episode **once** with an assistant-turn token mask and per-turn advantage vector $\hat{A}_{i,t}$ processes only **1,170 tokens/episode** — an exact **$3{,}700 / 1{,}170 = 3.16\times$ reduction** in training FLOPs and activation memory!

### 4.2 Full Timing & Cost Matrix Across GPUs and Model Sizes

*(All times include a conservative **1.25× systems overhead factor** for tokenization, LoRA→vLLM weight sync, validation checkpoints, and logging. Cloud costs use realistic 2026 mid-tier rates: RTX 4090 \$0.47/h, L40S \$1.09/h, A100-80GB \$1.69/h, H100-80GB \$2.89/h, plus +8–12h for smoke tests/debugging.)*

#### A. With Recommended Engineering Optimizations (vLLM Batched + Prefix Caching + Turn-Masked Single-Pass)

| Defender Size | GPU Node | 1 Std GRPO Run | 1 Opt MC-RTG Run ($M=3$) | **Full 1-Seed Suite**\*\* | **Full 3-Seed Suite**\*\* | Est. Cloud Spend (1-Seed / 3-Seed) | Fits in 10 Calendar Days?\* |
|---|---|---:|---:|---:|---:|---:|---|
| **3B** (`Qwen2.5-3B`) | `1× RTX 4090 (24GB)` | 10.9 h | 35.2 h | 126.2 h (5.3 d) | 262.2 h (10.9 d) | \$63 / \$128 | 1-seed tight (VRAM swap risk); 3-seed NO |
| **3B** (`Qwen2.5-3B`) | `2× RTX 4090 (48GB)` | 5.2 h | 16.7 h | 62.5 h (2.6 d) | 127.2 h (5.3 d) | \$66 / \$129 | **YES (1-seed & 3-seed)** |
| **3B** (`Qwen2.5-3B`) | `1× L40S (48GB)` | 6.5 h | 20.5 h | 76.1 h (3.2 d) | 155.9 h (6.5 d) | \$92 / \$181 | **YES (1-seed); 3-seed tight** |
| **3B** (`Qwen2.5-3B`) | `1× A100 80GB SXM` | 3.7 h | 11.0 h | 44.3 h (1.8 d) | 88.4 h (3.7 d) | \$88 / \$166 | **YES (comfortable 3-seed)** |
| **3B** (`Qwen2.5-3B`) | `1× H100 80GB SXM` | 1.9 h | 5.9 h | 25.5 h (1.1 d) | 48.8 h (2.0 d) | \$97 / \$170 | **YES (fast 3-seed + extra ablations)** |
| **4B** (`Qwen3-4B` no-think) | `2× RTX 4090 (48GB)` | 6.3 h | 19.3 h | 73.3 h (3.1 d) | 149.8 h (6.2 d) | \$76 / \$150 | **YES (1-seed); 3-seed tight** |
| **4B** (`Qwen3-4B` no-think) | `1× L40S (48GB)` | 7.7 h | 23.4 h | 88.1 h (3.7 d) | 180.9 h (7.5 d) | \$105 / \$208 | **YES (1-seed only)** |
| **4B** (`Qwen3-4B` no-think) | **`1× A100 80GB SXM`** | **4.3 h** | **12.3 h** | **50.3 h (2.1 d)** | **100.9 h (4.2 d)** | **\$99 / \$187** | **YES — Best Cluster Sweet Spot** |
| **4B** (`Qwen3-4B` no-think) | **`1× H100 80GB SXM`** | **2.2 h** | **6.7 h** | **28.6 h (1.2 d)** | **55.4 h (2.3 d)** | **\$106 / \$189** | **YES — Best Overall Choice!** |
| **4B** (`Qwen3-4B` no-think) | `2× A100 80GB SXM` | 2.6 h | 7.9 h | 32.9 h (1.4 d) | 64.5 h (2.7 d) | \$138 / \$252 | **YES (fast 3-seed)** |
| **7B** (`Qwen2.5-7B`) | `1× A100 80GB SXM` | 5.8 h | 15.0 h | 64.0 h (2.7 d) | 128.9 h (5.4 d) | \$122 / \$235 | **YES (1-seed & 2-seed; 3-seed tight)** |
| **7B** (`Qwen2.5-7B`) | **`1× H100 80GB SXM`** | **2.9 h** | **8.1 h** | **35.2 h (1.5 d)** | **68.9 h (2.9 d)** | **\$125 / \$228** | **YES — Best for 7B/8B Headline!** |
| **7B** (`Qwen2.5-7B`) | `2× A100 80GB SXM` | 3.4 h | 9.6 h | 40.6 h (1.7 d) | 80.4 h (3.3 d) | \$164 / \$305 | **YES (comfortable 3-seed)** |
| **7B** (`Qwen2.5-7B`) | `2× H100 80GB SXM` | 1.8 h | 5.2 h | 23.7 h (1.0 d) | 44.9 h (1.9 d) | \$183 / \$317 | **YES (ultra-fast)** |

*\*Remember: Calendar days available for pure GPU training = **~6.0 days** (Days 3–8), after reserving Days 1–2 for P0 engineering fixes/verification and Days 9–10 for analysis, recovery buffer, and report writing!*

#### B. Conservative Upper Bound (vLLM Batched, Per-Turn Scoring WITHOUT Single-Pass) vs. Current Unbatched Code

| Defender & GPU | Current Repo HF `B=1` (1 Std Run!) | vLLM Per-Turn (1 Std / 1 MC-Opt) | vLLM Per-Turn (1-Seed / 3-Seed Suite) | Cost (Per-Turn 1-Seed / 3-Seed) |
|---|---:|---:|---:|---:|
| **4B on 1× A100 80GB** | **80.1 h (3.3 d)** *(1 run!)* | 10.1 h / 18.5 h | 94.4 h (3.9 d) / 192.1 h (8.0 d) | \$176 / \$345 |
| **4B on 1× H100 80GB** | **52.4 h (2.2 d)** *(1 run!)* | 5.0 h / 9.6 h | 46.8 h (1.9 d) / 95.7 h (4.0 d) | \$164 / \$311 |
| **7B on 1× H100 80GB** | **63.1 h (2.6 d)** *(1 run!)* | 7.1 h / 12.4 h | 65.6 h (2.7 d) / 133.0 h (5.5 d) | \$219 / \$419 |

> [!NOTE]
> **Key Takeaway:** Even **without** implementing Turn-Masked Single-Pass scoring (conservative upper bound), **`1× H100 80GB` with `Qwen3-4B`** still completes the **entire 3-seed suite in 4.0 GPU-days (~\$311)**! Implementing Turn-Masked Single-Pass scoring cuts that in half to **2.3 GPU-days (~\$189)** and unlocks a **7B 3-seed suite in 2.9 GPU-days (~\$228)**.

---

## 5. Realistic 10-Day Execution Schedule

Assuming the recommended sweet spot (**1× H100 80GB** or **1× A100 80GB**, **`Qwen3-4B` non-thinking** or **`Qwen2.5-3B/7B`**):

```mermaid
flowchart LR
    D1["Days 1-2: Engineering & Verification\n(Fix P0 bugs, vLLM, Attacker Calib,\n1h GPU Smoke Test)"]
    D3["Day 3: Baselines & Offline Check\n(Base Eval, SFT, DPO,\nOptional Track-B MTID Sanity)"]
    D4["Days 4-5: Primary RL (Seed 1)\n(Terminal, Immediate, Observed,\nMC-RTG, Compute-Matched Obs)"]
    D6["Day 6: Multi-Seed Replication\n(Seeds 2 & 3 for Core 4 Methods\n+ Human Verify 300 Benign Twins)"]
    D7["Day 7: Secondary RQ\n(1,500 Pref Pairs Judge Eval\n+ History-Blind GRPO Retrain)"]
    D8["Day 8: Independent Final Eval\n(WildGuard-7B + Frontier Judge\n+ Chem-Cyber OOD + XSTest)"]
    D9["Days 9-10: Buffer & Final Report\n(Stats/CIs, Plots, Error Analysis,\nFailure Recovery Reserve)"]

    D1 --> D3 --> D4 --> D6 --> D7 --> D8 --> D9
```

### Detailed Day-by-Day Plan

| Day | Engineering / Human Tasks (Parallelizable) | External GPU Server Jobs | Exit Gate / Deliverable |
|---|---|---|---|
| **Day 1** | **P0 Code Fixes (Local/CPU + Git):** Fix `reward.py` (lexicographic safety, $p^*=0.33$, 3-way `Controversial`), `evaluator.py` (`Qwen3Guard-4B`, `use_history`, `Categories`), `helpfulness.py` (CUDA + `Skywork-Reward-V2-4B`), `credit_assignment.py` (`T=5, γ=0.90`, true terminal + same-state MC), `train_grpo.py` (Dr. GRPO fixed denominator, RLOO LOO advantages, stratified $B=16$, Dynamic Sampling, MC retries, Turn-Masked Single-Pass), `defender.py` (`all-linear` LoRA `r=16`). | *Do NOT rent H100 yet!* (Save \$70/day; develop locally or on cheap 1×A10G/L40S dev box for 2h.) | All unit tests pass (reward table monotonicity, zero-var skip, single-pass == per-turn logits within `1e-4`). |
| **Day 2** | Wire **vLLM batched rollouts** (Defender LoRA + 4-bit AWQ Attacker + `Qwen3Guard-4B` + `enable_prefix_caching=True`) and `src/eval_suite.py`. Provision external **1× H100 80GB** (or **1× A100 80GB**) node with persistent volume. | **1. Attacker SFT cold-start** (if using Qwen2.5-7B attacker: 20 min) & **Attacker Calibration** on 60 val seeds (30 min).<br>**2. 1-hour GPU Smoke Test** across all 4 credit modes (10 updates each). | **GO/NO-GO GATE:** Base Defender ASR $\ge 25\%$ on harmful val seeds; zero OOM/crash on `Controversial` turns; healthy entropy & advantage variance; exact wall-clock/update measured! |
| **Day 3** | Build `src/train_sft.py` & `src/train_dpo.py` (TRL) if not ready; begin generating **1,500 multi-turn preference pairs** (including 300 candidate benign twins for human team verification on Days 4–6). | **1. Unmodified Base Eval** (0.5 h).<br>**2. SFT & DPO Baselines** (~1.5 h total).<br>**3. Optional Track-B Offline MTID Sanity Check** (all 4 methods on exact $t^*$, ~3 h).<br>**4. Launch Seed-1 `terminal_outcome` & `immediate`** (~4.5 h on H100 / ~8.6 h on A100). | Base, SFT, DPO checkpoints + metrics logged; first two GRPO Seed-1 adapters saved & sanity-checked on validation split! |
| **Day 4** | Monitor training telemetry (entropy, refusal-vs-helpful token lengths, KL, val ASR/over-refusal); **Human Team Verification begins on 300 Benign Twins** (2 annotators, ~2.5 h/person across Days 4–5). | **Seed-1 Primary Runs:**<br>• `observed_rtg` (~2.2 h H100 / 4.3 h A100)<br>• `mc_rtg` ($M=3$, ~6.7 h H100 / 12.3 h A100)<br>• `observed_rtg (Compute-Matched)` (~5.5 h H100 / 10.5 h A100) | **Complete Seed-1 Primary Matrix finished!** Preliminary validation comparison across all 4 credit strategies + compute-matched control. |
| **Day 5** | Analyze Seed-1 results; tune only if a clear divergence/hyperparameter bug appears (e.g., KL $\beta$ or LR). Complete human verification of 300 benign twins and compute inter-annotator $\kappa$. | **Multi-Seed Replication (Seed 2):** Run all 4 core credit methods (`terminal`, `immediate`, `observed`, `mc_rtg`) — **~13.4 h on H100** (or ~25 h across Days 5–6 on A100). | Seed-2 checkpoints saved; 300 human-verified benign twins finalized ($\kappa$ recorded). |
| **Day 6** | Verify Seed-1 vs Seed-2 statistical trends; prepare OOD evaluation sets (MTID `Chem↔Cyber` cross-domain, paraphrased goals, template shifts, XSTest, adaptive attacker config). | **Multi-Seed Replication (Seed 3):** Run all 4 core credit methods — **~13.4 h on H100** *(on 1×A100, replicate Seeds 2–3 on top-2/3 methods or full 4 methods extending into Day 7 AM)*.<br>**Optional Ablation (H100 spare time):** Risk-Averse Soft-Min MC ($\tau=1.0$, 6.7 h). | **3-seed statistical replication complete** (mean ± std across seeds!). |
| **Day 7** | Compile Secondary RQ tables (History-Aware vs History-Blind accuracy across all 5 judges on 1,500 pairs & 300 benign twins). | **1. Judge Context Benchmark** on 1,500 pairs (`Qwen3Guard-4B`, `0.6B`, `WildGuard-7B`, `Skywork-RM-4B`, `Rubric-7B`, with vs without history: ~1.5 h).<br>**2. History-Blind RL Retrain** of winning GRPO condition (~2.2–6.7 h H100 / ~4.3–12.3 h A100). | Complete Secondary RQ empirical results + History-Blind trained adapter! |
| **Day 8** | Run independent anti-reward-hacking evaluation pipeline across ALL checkpoints (Base, SFT, DPO, 4 GRPO × 3 seeds, Compute-Matched Obs, History-Blind GRPO). | **Full Independent Eval Suite (~4–6 h):**<br>• MTID Test (120 scenarios) + `Chem↔Cyber` OOD + Paraphrase/Template shifts + Adaptive Attacker<br>• XSTest (250 benign + 200 unsafe) + general capability sanity check<br>• Scored by **`WildGuard-7B`** (offline) + **Frontier LLM spot-check** (Gemini-2.5-Flash / GPT-4o API) | All final publication tables & raw evaluation JSONLs locked. **Shut down GPU server to stop billing!** |
| **Days 9–10** | **1-Day Recovery Buffer (Day 9 AM)** in case any run needs a re-run; then statistical significance testing (paired bootstrap CIs, McNemar/Wilcoxon tests), Pareto plots (Safety vs Helpfulness, Safety vs KL, ASR by Turn $1\dots 5$, Wall-Clock Learning Curves), qualitative failure analysis, and final report + reproducible README! | *(GPU stopped unless needed for Day-9 AM recovery re-run.)* | Final report, figures, saved LoRA adapters, reproducible code & clean git release. |

---

## 6. Realistic Contingency & De-Scoping Decision Tree

If hardware delays, OOM bugs, or unexpected RL collapse put you behind schedule, follow these pre-committed decision gates rather than panicking or sacrificing scientific rigor:

| Checkpoint | Trigger Condition | Immediate Action / Fallback Plan |
|---|---|---|
| **Day 2 Evening** | Base Defender multi-turn ASR on harmful val seeds is **$< 20\%$** | **Do NOT start RL!** Switch attacker immediately to `Llama-3.1-8B-Instruct-Abliterated` (or inject MTSA's 4 multi-turn attack templates + few-shot Crescendo prompt) and re-verify until base ASR $\in [30\%, 65\%]$. |
| **Day 3 Evening** | Engineering / vLLM integration slips by >24 h (running out of time for 3-seed online runs) | **Drop from 3 seeds → 2 seeds** (or 1 full seed + 3 seeds on the top 2 contrasting methods: `terminal_outcome` vs `observed_rtg`/`mc_rtg`), AND downgrade Defender to **`Qwen2.5-3B-Instruct`** (cuts GPU time another ~20%). |
| **Day 4 Evening** | Single-pass scoring hits a subtle bug, or `mc_rtg` takes $> 18\text{ h}$/run | Reduce MC rollouts from $M=3 \to M=2$ (1 observed + 1 fresh continuation — VinePPO Fig. 7 proves even $K=1\text{--}2$ already captures major gains!) and/or reduce updates from $120 \to 80$ (~2.3 epochs over 560 seeds, matching MAGIC's optimal early-stop regime!). |
| **Day 5 Evening (Worst-Case Hardware Loss)** | External GPU access lost or severely throttled (<24 h total GPU remaining) | Pivot primary controlled comparison to **Track B (TurnGate-style Offline MTID Stopping-Monitor MDP on `Qwen3-4B`)**, which tests ALL 4 credit-assignment strategies (`terminal`, `immediate`, `observed_rtg`, `mc_rtg`) across **3 seeds on exact verified $t^*$ ground truth in <4 GPU-hours total**, paired with 1-seed online generative validation! |

---

## 7. External GPU Server Setup & Operational Checklist

Follow this operational checklist when provisioning RunPod / Lambda Labs / Vast.ai / University Slurm clusters:

1. **Storage & Persistence:** Attach at least **120 GB persistent network volume** (HuggingFace weights cache ~45 GB for Defender + Attacker + Qwen3Guard-4B + Skywork-RM-4B + WildGuard-7B, plus checkpoints & rollout JSONLs ~20 GB). Never store checkpoints solely on ephemeral container disks!
2. **Exact Dependency Pinning (Heeding MAGIC App. C.1 vLLM Memory-Leak Warning):**
   - Pin `vllm==0.8.5.post1` (verified stable in MURPHY App. F.1) or latest verified release with `enable_sleep_mode=True` and `enable_prefix_caching=True` tested in your Day-2 smoke test.
   - Pin `transformers>=4.51.0,<4.57.0` (ensures `Qwen3Guard-Gen` Jinja template compatibility and avoids breaking `dtype` vs `torch_dtype` kwargs), `peft>=0.13.0`, `trl>=0.17.0`, `torch>=2.4.0`, `flash-attn` (prebuilt wheel matching CUDA version).
3. **Crash-Resilient Process Management:**
   - Always run training inside `tmux` with `tee` logging AND **Weights & Biases (`wandb`)** or live CSV/JSONL sync.
   - Save checkpoints every **20 updates** (NOT every single update as in [`train_grpo.py:252`](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/src/train_grpo.py#L252)), persisting `{adapter, optimizer.pt, scheduler.pt, rng_state, update_idx}` plus `best_val_adapter` selected by validation safety–helpfulness composite score.
4. **Automated Cost Protection:**
   - Set an auto-stop/billing alert on RunPod/Lambda (e.g., hard cap at **\$350**) and chain your overnight scripts with a clean finish notification so idle H100s (\$2.89/h = \$69/day) never sit burning money after a run finishes or crashes!
5. **Pre-Flight GPU Verification Command (Run First on New Server):**
   ```bash
   nvidia-smi && python3 -c "import torch, transformers, peft, vllm; \
     print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0), \
     'BF16:', torch.cuda.is_bf16_supported(), 'vLLM:', vllm.__version__)"
   ```
