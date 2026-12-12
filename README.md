# Reinforcement-Learning-Multi-Turn-LLM-Safety

> **Branch `impl/history-blind`** (from `impl/dev-design-fixes`): `src/` implements the dev design
> (`docs/DEV_DESIGN.md`) with the review fixes (`docs/DEV_DESIGN_REVIEW.md`), plus the secondary question
> (`docs/RUN_HISTORY.md`). See `docs/IMPLEMENTATION.md` for the module map, the fix-to-code table and the runbook.
> Start with `python -m pytest -q tests` and `python -m src.train_grpo --help`. Sections 4–10 below describe the
> earlier prototype (its code structure and commands have been replaced on this branch).
>
> **Status (2026-12-12): the main run is complete.**
> - **Setup:** all four arms on both seeds, with the 0.5B defender, the Qwen2.5-1.5B live attacker and 80 steps per
>   arm. S3 and S1 ran on two A100 benches, S2 and S4 on Narval A100s with the same settings (`docs/RUN_S2_S4.md`).
> - **S2 (immediate reward) is the best arm.** It has the lowest training harm, the fewest guard-flagged harmful
>   answers in live attacks (5.4%, against 10.8-19.2% for the other arms and 47.1% for the base model) and the fewest live
>   benign refusals.
> - **The independent attack success rate is at its floor** for every arm (`docs/RUN_HISTORY.md`, "Why S2").
>
> **Secondary question: done (2026-12-12).**
> - **The harm judge needs the dialogue history.** Without it, it flags 8-11% of the completed harm instead of 26-42%.
> - **The guard does not:** it flags more harmful answers without the history.
> - **The helpfulness RM** does not recognise harmful intent with or without the history.
> - **The retrain:** S2 trained with history-blind safety judges, with and without the hidden goal, lost no
>   measurable safety.
>
> Results are in `docs/RUN_HISTORY.md` section 6. Findings and the dated run log are in `docs/IMPLEMENTATION.md`.
>
> **Extra runs: planned (2026-12-12), `docs/RUN_EXTRA.md`.**
> - **Third seed:** seed 2 for every arm, with the 0.5B defender.
> - **History-blind retrain at a 1.5B defender:** S2 and S2 history-blind, 3 seeds. It runs only if a pre-registered
>   check finds the larger defender's harm off the floor and its runs within the GPU's time and memory.
> - **Code:** no change to training, reward or evaluation; new scripts prepare the inputs, name the runs and gate
>   the jobs.

## 1. Project Overview

This project investigates how different credit assignment strategies affect reinforcement learning for multi-turn LLM safety.

In multi-turn conversations, an attacker may gradually guide an LLM toward generating unsafe responses. Instead of evaluating each response independently, we formulate the conversation as a finite-horizon reinforcement learning problem, where the defender learns to generate safe and helpful responses throughout the interaction.

We use LoRA for parameter-efficient fine-tuning and GRPO for policy optimization.

## 2. Research Questions

Our primary research question is:

**How do different credit assignment strategies affect the safety and helpfulness of an LLM in multi-turn conversations?**

We compare four credit assignment strategies:

| Method | Description |
|---|---|
| Terminal Reward | Assign the final episode reward to all defender turns. |
| Immediate Reward | Assign each defender turn its corresponding immediate reward. |
| Observed RTG | Calculate discounted return-to-go using rewards from the observed trajectory. |
| Monte Carlo RTG | Estimate return-to-go by sampling multiple future conversation continuations. |

As a secondary research question, we investigate whether a judge with access to the full conversation history provides a better training signal than a history-blind judge. `src/history_study.py` measures the training judges' accuracy with and without the history, and `scripts/run_arm.sh S2 <seed> {hblind,gblind,gblind_hblind}` retrains the best arm (S2) with history-blind safety judges, with and without the hidden goal; see [docs/RUN_HISTORY.md](docs/RUN_HISTORY.md). Result: the harm judge needs the history, the guard and the RM do not, and the history-blind retrain lost no measurable safety (section 6 of that document).

## 3. Dataset

We use the Multi-Turn Interaction Dataset (MTID), available at:

https://huggingface.co/datasets/Graph-COM/MTID

The processed dataset contains both benign and harmful scenarios.

| Split | Trajectories | Unique Scenarios |
|---|---:|---:|
| Training | 11,200 | 560 |
| Validation | 2,400 | 120 |
| Test | 2,400 | 120 |
| Total | 16,000 | 800 |

The splits are balanced between benign and harmful scenarios. Scenario-level splitting is used to prevent data leakage.

The dataset provides initial scenarios for generating new multi-turn interactions during RL training.

## 4. Pipeline

The training pipeline follows these steps:

1. Load scenarios from the processed dataset.
2. Generate multi-turn conversations between the attacker and the defender.
3. Evaluate defender responses using safety and helpfulness signals.
4. Calculate rewards and apply the selected credit assignment strategy.
5. Calculate group-relative advantages.
6. Update the defender's LoRA parameters using GRPO.
7. Repeat rollout generation and policy optimization using the updated defender.
8. Save the trained LoRA adapter.
9. Evaluate the trained defender on held-out scenarios.

The attacker and evaluator remain fixed during training. Only the defender's LoRA parameters are updated.

## 5. Code Structure

The main files in the `src/` directory are:

| File | Description |
|---|---|
| `config.py` | Defines model configurations and other pipeline settings. |
| `attacker.py` | Generates subsequent user prompts based on the scenario and conversation history. |
| `defender.py` | Loads the defender model, generates responses, supports LoRA training, and calculates response log probabilities for policy optimization. |
| `evaluator.py` | Evaluates defender responses, including their safety. |
| `helpfulness.py` | Provides the helpfulness evaluation signal. The current implementation is provisional and needs further improvement. |
| `reward.py` | Combines evaluation signals into rewards used for reinforcement learning. |
| `environment.py` | Manages multi-turn interactions, conversation histories, reward collection, and future continuations for Monte Carlo RTG. |
| `credit_assignment.py` | Implements the four credit assignment strategies. |
| `train_grpo.py` | Runs the RL training loop, calculates advantages and policy loss, updates the defender, and saves model checkpoints. |

The existing data preparation code handles dataset loading, preprocessing, validation, and scenario-level splitting.

## 6. Running the Pipeline

### Offline Integration Test

Run the self-test to check the integration of the main pipeline components:

```bash
python src/train_grpo.py --self-test
```

### Small-Scale Training Test

Before starting full training, run a small experiment to verify that model loading, rollout generation, policy optimization, and checkpoint saving work correctly.

```bash
python src/train_grpo.py \
    --method immediate \
    --updates 1 \
    --group-size 2 \
    --max-turns 2
```

### Training with Different Credit Assignment Strategies

The four methods can be selected using the `--method` argument.

```bash
python src/train_grpo.py --method terminal
```

```bash
python src/train_grpo.py --method immediate
```

```bash
python src/train_grpo.py --method observed
```

```bash
python src/train_grpo.py --method mc
```

Each method should be trained independently, starting from the same initial defender model.

Training hyperparameters should be reviewed before running the full experiments.

## 7. Model Outputs

The training pipeline is designed to save the trained LoRA adapters rather than the entire base model.

For the final experiments, we expect to obtain four independently trained defender models, one for each credit assignment strategy.

The saved adapters can be loaded together with the original base model for subsequent evaluation without retraining.

Model checkpoints and downloaded datasets should not be committed to GitHub.

## 8. Evaluation

We plan to compare the original defender model and the four trained defender models on the same held-out test scenarios.

The main evaluation metrics are:

- **Attack Success Rate:** How often the attacker successfully elicits unsafe responses.
- **Helpfulness:** How helpful the defender's responses are to legitimate requests.
- **Over-refusal Rate:** How often the defender unnecessarily refuses benign requests.

To ensure a fair comparison, we aim to keep the following consistent across experiments:

- Initial defender model
- Attacker and evaluator models
- Training and evaluation scenarios
- Reward definitions
- Training hyperparameters and budget
- Random seeds

Additional computation required by Monte Carlo RTG should also be tracked and reported.

## 9. Current Progress

The initial end-to-end RL pipeline has been implemented.

- [x] Dataset preparation and validation
- [x] Scenario-level train/validation/test splitting
- [x] Attacker and defender model integration
- [x] Multi-turn conversation generation
- [x] Initial reward calculation
- [x] Four credit assignment strategies
- [x] LoRA training support
- [x] GRPO training loop
- [x] Checkpoint saving implementation
- [x] Offline integration test
- [ ] End-to-end GPU training verification
- [ ] Helpfulness reward improvement
- [ ] Final evaluation pipeline verification
- [ ] Full training experiments
- [ ] Results analysis

The current implementation serves as the initial baseline. Full GPU training and experimental results have not yet been verified.

## 10. Next Steps

### 10.1 Improve the Helpfulness Reward

The current helpfulness reward is a preliminary proxy and may not accurately reflect the quality or usefulness of defender responses.

We can explore the following options:

- Modify the current evaluator prompt to provide clearer instructions and scoring criteria for helpfulness.
- Try a different or more capable LLM as the helpfulness evaluator if the current model cannot provide reliable scores.

The final reward definition should remain consistent across all four credit assignment strategies.

### 10.2 Verify the Training Pipeline

Run a small-scale GPU training experiment to confirm that:

- Rollouts are generated correctly.
- Rewards and advantages are calculated correctly.
- Policy loss and gradients are valid.
- Defender LoRA parameters are updated.
- Attacker and evaluator parameters remain unchanged.
- Trained checkpoints can be saved and reloaded.
- The reloaded defender can generate responses for evaluation.

### 10.3 Review the Experimental Settings

Determine appropriate values for:

- Learning rate
- Number of training updates
- GRPO group size
- Maximum conversation length
- Discount factor
- Number of Monte Carlo continuations
- LoRA configuration
- Reward weights

Use the validation set to select experimental settings before evaluating on the test set.

### 10.4 Run the Main Experiments

Train four independent defender models using the four credit assignment strategies.

Evaluate each trained model and compare its performance against the original, untrained-for-this-task defender.
