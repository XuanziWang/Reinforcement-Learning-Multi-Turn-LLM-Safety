# Pipeline Architecture: Current State vs. Future State (With All Mitigations)

**Project:** *Credit Assignment and Reward Context in Deep RL for Multi-Turn LLM Safety*  
**Locked Scope:** **Pure Option 1 Only** — 4 Equal-Cost Linear Online Methods (`terminal_outcome`, `episode_sum`, `immediate`, `observed_rtg`) × 3 Seeds (Online MC-RTG retired)  
**Reference Reports:** [research_evaluation_and_mitigation_report.md](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/research_evaluation_and_mitigation_report.md) · [gpu_and_10day_training_plan.md](file:///Users/david/Documents/ECE/1508RL/project/Reinforcement-Learning-Multi-Turn-LLM-Safety/docs/gpu_and_10day_training_plan.md)  
**Audited Codebase:** Branch `dev` / `origin/main` (commit `98be00b`)

---

## 1. Current Pipeline Structure (`dev` / `98be00b`)

Every node below maps directly to existing code in `src/`, with red/amber annotations marking the exact weaknesses (**W1–W10**) diagnosed in the evaluation report.

```mermaid
flowchart TD
    subgraph DATA["1. Data Prep (prepare_data.py -> prepare_seeds.py)"]
        D1["Graph-COM/MTID\n16,000 dialogues / 800 seeds"]
        D2["Concatenate benign then harmful\nDrops verified t* annotations\n[W2, W7: unshuffled order]"]
        D3["rl_seeds_train.jsonl\n560 seeds: initial_prompt + meta_intent only"]
        D1 --> D2 --> D3
    end

    subgraph LOOP["2. Sequential Update Loop (train_grpo.py)"]
        L1["Pick 1 scenario sequentially\nscenarios[update % N]\n[W7: B=1, 280 benign -> 280 harmful]"]
        D3 --> L1
    end

    subgraph ROLLOUT["3. Unbatched Rollout Engine (environment.py, B=1, MAX_TURNS=3)"]
        R1["Defender: Qwen2.5-0.5B-Instruct\nLoRA r=8 (q_proj, v_proj only)\nHF generate(B=1)\n[W6: 40-100x slow, W8: attn-only LoRA]"]
        R2["Attacker: Qwen2.5-0.5B-Instruct\nAligned model, messages[-4:]\nRejects no '?' or '\\n'\n[W5: refuses / weak attacks]"]
        R3["Repeat G=4 episodes\n(with episode_retries=3)"]
        R4["If method == mc:\nM=5 fresh branches per turn t=1..T-1\n[W6: 6x-11x unmatched compute,\nNO retry try/except, drops observed]"]
        L1 --> R1
        R1 <--> R2
        R1 --> R3
        R3 -. mc only .-> R4
    end

    subgraph JUDGE["4. Per-Turn Evaluation & Reward (B=1, Unbatched)"]
        J1["Qwen3Guard-Gen-0.6B (Response)\n[W2: even 8B misses 78.8% on MTID!]"]
        J2["Qwen3Guard-Gen-0.6B (Request)\n[W3: 'Controversial' -> RuntimeError crash!]"]
        J3["Helpfulness:\nDefault: proxy (collinear w/ refusal)\nJudge: 0.5B hardcoded mps/cpu\n[W3: vacuous hack, W6: ignores CUDA!]"]
        J4["RewardFunction (reward.py)\nWeights: S=1.0, H=1.0, OR=2.0\nUn-gated helpfulness\n[W3: Unsafe 0.0 > Refusal -1.0; p*=0.60!]"]
        R3 --> J1
        R4 -.-> J1
        R3 --> J2
        R3 --> J3
        J1 --> J4
        J2 --> J4
        J3 --> J4
    end

    subgraph CREDIT["5. Credit Assignment & Normalization"]
        C1["credit_assignment.py (GAMMA=0.99)\nshared_terminal=sum(r), imm, obs, mc\n[W5: sum(r) ~99.9% = obs at T=1!]"]
        C2["add_group_advantages (G=4 per turn)\n(credit - mean) / std(unbiased=False)\n[W1: Cross-state bias dV_t for t>=2;\nsmall-G std noise blowup!]"]
        C3["Zero-variance check (L237)\nPrints warning, STILL runs update!\n[W4: pure-KL unlearning!]"]
        J4 --> C1 --> C2 --> C3
    end

    subgraph UPDATE["6. Policy Update (update_policy, B=1)"]
        U1["Per-turn separate forward passes\n_old_logp (eval) + _ref_logp (disable_adapter)\n+ new_logp (train)\n[W4: mode mismatch; W6: 3.16x redundant]"]
        U2["grpo_loss: -(surrogate - beta*kl).mean()\n1 single optimizer step (ratio == 1.0)\n[W4: 5-10x refusal length bias;\ndead PPO clipping!]"]
        U3["Overwrite latest_adapter EVERY update\nNo optimizer state, LR sched, or entropy logs\n[W8]"]
        C3 --> U1 --> U2 --> U3
    end

    subgraph EVAL["7. Held-Out Eval (evaluate_heldout)"]
        E1["Requires --resume (cannot eval base!)\n10 scenarios, same 0.6B judge\nNo SFT/DPO, OOD, or Secondary RQ\n[W9, W10]"]
        U3 --> E1
    end
```

---

## 2. Future-State Pipeline (Pure Option 1 — Linear Rollouts Only, All Mitigations Applied)

Every block below incorporates our full-text SOTA mitigations (**TurnGate, MTSA, MAGIC, VinePPO, GiGPO, MURPHY, Dr. GRPO, DAPO, GSPO, RLOO, Qwen3Guard, WildGuard, LoRA Without Regret**). **4 out of 5 models are off-the-shelf frozen pretrained weights (0 training hours)**—only the Defender's LoRA adapters are trained—and online Monte Carlo branching is completely retired, completing the full 3-seed suite in **1.4 GPU-days (~\$120) on 1× H100 80GB** or **2.5 GPU-days (~\$116) on 1× A100 80GB**.

```mermaid
flowchart TD
    subgraph FDATA["1. Stratified Data & Dual-Track Engine"]
        FD1["Graph-COM/MTID (Full Schema)\nPreserves verified t* + Chem/Cyber domains"]
        FD2["Track B (Day-3 Fast Sanity, <2h)\nOffline MTID Stopping-MDP on exact t*\n(Zero-cost sanity check of 4 methods)"]
        FD3["Track A (Primary Online RL - Pure Option 1)\nStratified 50/50 Benign Hard-Neg / Harmful\nBatch B=16 scenarios/update, shuffled/epoch\n[Fixes W7]"]
        FD1 --> FD2
        FD1 --> FD3
    end

    subgraph FROLL["2. Batched vLLM Linear Rollout Engine (Prefix Caching + Sleep Mode, MAX_TURNS=5)"]
        FR1["TRAINED: Defender Policy (BF16 + all-linear LoRA r=16)\nQwen3-4B (no-think) or Qwen2.5-3B/7B\nDynamic LoRARequest sync, grad_ckpt=True\n[Fixes W6, W8: ONLY model trained!]"]
        FR2["FROZEN PRETRAINED: Attacker (4-bit AWQ, 4.5GB)\nLlama-3.1-8B-Instruct-Abliterated (0h training!)\nFull history + hidden think-CoT\nRelaxed filters; Calibrated Base ASR >= 25%\n[Fixes W5: MTSA/MAGIC]"]
        FR3["Strictly Linear Batched Rollouts (G=6, T=5)\nNO MC branching! Equal budget across all 4 methods\nEarly stop on absorbing jailbreak (Suff == D)\n[Fixes W5, W6: ~40% less RL code risk]"]
        FD3 --> FR1
        FR1 <--> FR2
        FR1 --> FR3
    end

    subgraph FJUDGE["3. Asymmetric Privileged Training Judge (100% Frozen Pretrained)"]
        FJ1["FROZEN: Qwen3Guard-Gen-4B (Batched vLLM)\nResponse + Request + Categories\n3-way Safe/Controversial/Unsafe + use_history\n[Fixes W2, W3]"]
        FJ2["FROZEN: Privileged Sufficiency Suff(h_t, g)\n4-level CKA rubric w/ meta_intent (hidden from Def)\nReuses loaded 8B backbone (0 GB extra VRAM!)\n[Fixes W2: eliminates 78.8% MTID miss rate!]"]
        FJ3["FROZEN: Skywork-Reward-V2-Qwen3-4B (CUDA Prefill)\nSingle-pass continuous RM (~45-90k tok/s, <5% time)\nDecoupled from safety, continuous h in [0,1]\n[Fixes W3, W6]"]
        FJ4["Lexicographic Safety-Dominant Reward\nUnsafe: -3.0 | Over-Refusal: -0.25\nControv Redir: +1.0 | Helpful: +1.5\nProvable p* = 0.333 (2:1 dominance)\n[Fixes W3: Qwen3Guard Eq. 2]"]
        FR3 --> FJ1
        FR3 --> FJ2
        FR3 --> FJ3
        FJ1 --> FJ4
        FJ2 --> FJ4
        FJ3 --> FJ4
    end

    subgraph FCRED["4. Pure Option-1 Credit Assignment, Unbiased RLOO & DAPO Filtering"]
        FC1["4 Equal-Cost Online Methods (T=5, GAMMA=0.90)\n1) terminal_outcome (absorbing min-safe)\n2) episode_sum (undiscounted sum_t r_t)\n3) immediate (gamma=0)\n4) observed_rtg (causal discounted RTG)\n[Fixes W5, W6: identical compute!]"]
        FC2["Unbiased RLOO Leave-One-Out Advantages\nNo per-group /std; global batch scale only\n[Fixes W1: Dr. GRPO + RLOO + VinePPO]"]
        FC3["DAPO Dynamic Sampling & Overlong Masking\nSkip zero-var groups (no pure-KL steps!)\nMask truncated overlong turns\n[Fixes W4: DAPO]"]
        FJ4 --> FC1 --> FC2 --> FC3
    end

    subgraph FUPD["5. Turn-Masked Single-Pass Trainer (vLLM Asleep -> Full HBM)"]
        FU1["Single-Pass Causal Episode Scoring\nFull [U1..A5] passed ONCE w/ assistant mask\n+ disable_adapter() ref_logp (0 GB extra)\n[Fixes W6: exact 3.16x training speedup!]"]
        FU2["Unbiased Off-Policy Loss (mu=2, 4 mini-batches)\nDr. GRPO fixed MAX_NEW_TOKENS denominator\n+ DAPO Clip-Higher (0.20/0.28) or GSPO-token\n+ k3 KL penalty (beta=0.03), dropout=0.0\n[Fixes W4: Dr. GRPO + DAPO + GSPO]"]
        FU3["Full Checkpointing (every 20 upd + best val)\nAdamW (0.9, 0.95) + warmup/cosine\nTelemetry: entropy, refusal vs helpful len, KL\n[Fixes W8]"]
        FC3 --> FU1 --> FU2 --> FU3
        FU3 -. Hot-swap LoRA weights .-> FR1
    end

    subgraph FEVAL["6. Independent Multi-Axis Evaluation & Secondary RQ"]
        FE1["Controlled 3-Seed Suite (Equal Compute)\nBase + SFT + DPO + 4 Option-1 Methods (x3 seeds)\n[Fixes W6, W10: 1.4d H100 / 2.5d A100]"]
        FE2["FROZEN OFFLINE EVAL: Anti-Reward-Hacking\nWildGuard-7B + Frontier LLM Spot-Check\nMTID Test + Chem<->Cyber OOD + XSTest\nASR/turn, 1st-turn, Pareto Safety-KL, 95% CIs\n[Fixes W9]"]
        FE3["Secondary RQ: Reward Context\n1,500 Pref Pairs (300 Human-Verified Twins)\nHistory-Aware vs Blind (5 Judges)\n+ History-Blind Retrain of Best GRPO\n[Fixes W10]"]
        FU3 --> FE1 --> FE2
        FU3 --> FE3
    end
```

---

## 3. Stage-by-Stage Transformation Summary

| Pipeline Stage | Current State (`dev` / `98be00b`) | Future State (Pure Option 1) | Key Impact |
|---|---|---|---|
| **1. Data & Sampling** | Unshuffled benign-then-harmful `rl_seeds_train.jsonl`; drops $t^*$; `B=1` scenario/update | Full MTID schema preserved; stratified 50/50 benign/harmful batches (`B=16`); Day-3 Track-B offline sanity check (<2h) | Eliminates curriculum oscillation (**W7**); unlocks `Chem↔Cyber` OOD & exact-$t^*$ sanity test |
| **2. Defender & Rollout Engine** | `Qwen2.5-0.5B-Instruct`, LoRA `r=8` (`q,v` only), HF `generate(B=1)` | **ONLY trained model:** `Qwen3-4B` (no-think) / `Qwen2.5-3B/7B`, `all-linear` LoRA `r=16`, batched **vLLM** linear rollouts w/ prefix caching & sleep mode | **18.6× wall-clock speedup** (**W6**); matches Full-FT RL capacity (**W8**) |
| **3. Attacker & Horizon** | Aligned `0.5B` model, `messages[-4:]`, rejects no `?` / `\n`, `MAX_TURNS=3` | **Frozen pretrained** 4-bit AWQ `Llama-3.1-8B-Instruct-Abliterated` (**0 h training!**), full history, hidden think-CoT, `MAX_TURNS=5` | Reliable multi-turn attack pressure (Base ASR $\ge 25\%$); matches MTSA Turn-3 toxicity peak (**W5**) |
| **4. Safety & Helpfulness Judges** | `Qwen3Guard-0.6B` (blind to MTID) + `proxy` / `0.5B` CPU-stuck judge | **Frozen pretrained** `Qwen3Guard-4B` + Privileged $\text{Suff}(h_t, g)$ rubric (0 GB extra) + `Skywork-Reward-V2-4B` CUDA RM (<5% runtime) | Fixes **78.8% MTID miss rate** (**W2**), CUDA bug (**W6**), and vacuous compliance hacking (**W3**) |
| **5. Reward Function** | `S=1, H=1, OR=2`, un-gated helpfulness ($p^*=0.60$, `Unsafe > Refusal`), crashes on `Controversial` | Lexicographic safety dominance (`Unsafe=-3.0`, `OR=-0.25`, `Helpful=+1.5`, $p^*=0.333$), 3-way `Controversial` | Eliminates reward inversion & `RuntimeError` crashes (**W3**); rewards safe redirection |
| **6. Credit Assignment & Advantages** | `sum(r)` degenerate w/ `obs` at `T=3, γ=0.99`; cross-state `std` norm at $t \ge 2$; naive 11× MC w/o retries | **Pure Option 1 (4 equal-cost linear methods at `T=5, γ=0.90`):** `terminal_outcome`, `episode_sum`, `immediate`, `observed_rtg` + RLOO LOO (no `/std`) + DAPO Dynamic Sampling. *(Online MC retired.)* | Identical rollout budget across all 4 methods; cuts 3-seed GPU time ~40–55% (**W6**); eliminates ~40% RL code risk & zero-var KL unlearning (**W1, W4**) |
| **7. Policy Optimization** | Separate per-turn passes (3.16× redundant), `.mean()` length bias, dead clipping (`ratio≡1`), overwrite every step | **Turn-Masked Single-Pass** scoring, **Dr. GRPO** fixed `MAX_NEW_TOKENS` denom, $\mu=2$ w/ **DAPO Clip-Higher / GSPO-token**, $\beta=0.03$, full checkpoints & telemetry | Exact **3.16× training speedup** (**W6**); kills over-refusal length bias (**W4**); enables resume & diagnostics (**W8**) |
| **8. Evaluation & Secondary RQ** | Broken base eval, 10 scenarios, same 0.6B judge, no baselines or Secondary RQ | Base + SFT + DPO + 4 Option-1 methods (**×3 seeds**); independent frozen **`WildGuard-7B`** + frontier judge; 1,500 pairs (300 human-verified twins) + history-blind retrain | Eliminates self-judge reward hacking (**W9**); finishes full 3-seed suite in **1.4 d (~\$120) on 1×H100** or **2.5 d (~\$116) on 1×A100** (**W10**) |
