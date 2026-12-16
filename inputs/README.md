# Inputs of the main run

What the main run's training commands read besides the code and `data/raw/`. Each seed has its own folder because
the helpfulness calibration was fitted on each seed's own screen. Copied from the A100 benches on 2026-12-08.

| file in `main_run/seed<k>/` | what | made by |
|---|---|---|
| `help_map.json` | helpfulness calibration: maps the reward model's raw score to h in [0, 1] (`help_a`, `help_b`) | `src/help_calib.py` on the seed's base-model screen |
| `attacker_flags.txt` | the live attacker chosen for the main run (`--model.attacker Qwen/Qwen2.5-1.5B-Instruct --model.attacker_4bit false`) | the attacker comparison (`docs/IMPLEMENTATION.md`, "Attacker size") |
| `init_adapter.txt` | empty: the never-refuse gate passed, so training starts from the base model, without a warm start | `src/gate.py` |
| `reference_config.json` | `config.json` of the seed's S3 run (S1's is identical apart from `train.arm`), to check new runs against | `src/train_grpo.py` |

`scripts/run_arm.sh` reads these files; see `docs/RUN_S2_S4.md`.
