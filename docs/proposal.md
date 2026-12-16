Credit Assignment and Reward Context in Deep RL for Multi-Turn LLM Safety

Multi-turn jailbreaks exploit a limitation of conventional language-model safety alignment: models are often trained one exchange at a time, even though harmful intent may emerge only after several individually benign turns. This project formulates multi-turn LLM safety as a finite-horizon deep reinforcement learning problem. The dialogue history is the state, the defender’s response is the action, the attacker generates subsequent turns, and a safety/helpfulness judge provides rewards. An open-weight language model with LoRA adapters will be fine-tuned using Group Relative Policy Optimization (GRPO).

The primary research question is how credit should be assigned when a harmful outcome occurs at a later turn. Under identical models, data, training budgets, attacker distributions, and reward definitions, we will compare four credit-assignment strategies: (1) a terminal episode reward shared across all turns, (2) immediate per-turn rewards, (3) discounted return-to-go computed from the observed trajectory, and (4) Monte Carlo return-to-go estimated using sampled future continuations. PPO with a learned critic will be considered as an extension if time and resources permit.

The central hypothesis is that episode-level credit may reduce attack success but cause excessive early refusals, whereas return-to-go methods may better identify earlier responses that enable later harmful behavior. We will evaluate this safety–helpfulness trade-off rather than optimizing safety alone. The reward will combine safety, helpfulness, and penalties for unnecessary refusal, with fixed weights across all primary experiments.

As a secondary analysis, we will examine whether reward models and safety judges require full dialogue history to identify harmful intent. We will measure their accuracy with and without historical context and retrain the best-performing GRPO condition using a history-blind reward.

Key Outputs

The project will produce:

An attacker–defender–judge environment for multi-turn RL fine-tuning using TRL and vLLM. A controlled comparison of four credit-assignment strategies under GRPO. Baselines including the unmodified model, supervised fine-tuning, and DPO. Evaluation of attack success rate by turn, first successful turn, benign-task completion, premature refusal, helpfulness, and over-refusal. Tests on held-out attack goals, conversation templates, paraphrases, and adaptive attacks. Approximately 1,500 multi-turn preference pairs for studying reward-model context, including about 300 human-verified benign twins. Trained LoRA adapters, reproducible code, statistical analyses across runs, and a final report.

Requirements and Preparation Plan The project requires existing multi-turn jailbreak datasets, open-weight language models, LoRA and GRPO training infrastructure, attacker and safety-judge models, and sufficient GPU resources. Existing datasets will provide attack goals and seed conversations. Training trajectories will be generated with an attacker model, while defender responses will be sampled and evaluated using fixed safety and helpfulness reward components.

For the credit-assignment experiments, all conditions will use matched prompts, compute budgets, reward scales, and evaluation sets. Multiple random seeds will be used where feasible. The diagnostic preference set will contain conversations in which harmfulness is either immediately visible or identifiable only from earlier turns. Approximately 300 benign examples will be manually verified to ensure that adversarial-looking conversations ending in legitimate requests are represented accurately.

