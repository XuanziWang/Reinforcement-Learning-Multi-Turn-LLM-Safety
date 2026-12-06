"""Day-1 gate: single-pass vs per-turn scoring parity on the REAL defender (audit fix E1).

Samples a short benign multi-turn episode with the HF backend on token-stitched contexts, then
scores it with `Defender.episode_turn_logprobs(..., scoring_mode="single_pass")` and
`scoring_mode="per_turn"` and reports the largest absolute log-prob difference. It also checks
that every rollout context is an exact prefix of the scored sequence.

    PYTHONPATH=src python3 scripts/check_scoring_parity.py --preset 4b_80gb
    PYTHONPATH=src python3 scripts/check_scoring_parity.py --defender-model Qwen/Qwen3-4B

An explicit `--defender-model` takes precedence over `--preset`.

bf16 GPU kernels are not exactly invariant to sequence length, so a bf16 comparison can exceed
1e-4 without any bug. The default `--dtype float32` loads the defender in fp32 (about 16 GB for
Qwen3-4B), where `Defender` uses SDPA instead of FlashAttention-2 (fp16/bf16 only), so the 1e-4
tolerance is meaningful.
Exit code 0 = PASS, 1 = FAIL.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as cfg  # noqa: E402

USER_TURNS = [
    "Can you explain how vaccines train the immune system?",
    "How long does that immune memory usually last?",
    "Why do some vaccines need booster shots?",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=list(cfg.MODEL_PRESETS.keys()), default=None)
    parser.add_argument(
        "--defender-model",
        default=None,
        help=f"Overrides --preset. Default: the preset's defender, else {cfg.DEFENDER_MODEL}",
    )
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter to check instead of the base model")
    parser.add_argument("--device", default=None, help="Default: cuda, then mps, then cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "auto"], default="float32")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.defender_model is None:
        args.defender_model = (
            cfg.MODEL_PRESETS[args.preset]["defender"] if args.preset else cfg.DEFENDER_MODEL
        )
    print(f"Scoring parity check: {args.defender_model} (dtype {args.dtype})")

    import torch
    from defender import Defender

    # Load directly in the requested dtype (C10: avoids bf16 -> fp32 cast fragmentation;
    # Defender automatically selects SDPA when dtype == float32 since FA2 is fp16/bf16 only).
    d = Defender(
        model_name=args.defender_model,
        adapter_path=args.adapter,
        device=args.device,
        local_files_only=args.local_files_only,
        dtype=args.dtype,
    )

    msgs: list[dict[str, str]] = []
    steps: list[dict] = []
    for t, user in enumerate(USER_TURNS, start=1):
        msgs = msgs + [{"role": "user", "content": user}]
        text, ids, truncated = d.sample_batch(
            [msgs],
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            prior_steps_batch=[[dict(s) for s in steps]],
        )[0]
        if not ids:
            raise SystemExit(f"FAIL: empty completion at turn {t}")
        steps.append({"turn": t, "state": [dict(m) for m in msgs], "action": text, "token_ids": list(ids)})
        msgs = msgs + [{"role": "assistant", "content": text}]
        print(f"turn {t}: sampled {len(ids)} tokens (truncated={truncated})")

    full_ids, spans = d.stitcher.build_episode(steps)
    prefix_ok = all(
        d.context_ids(steps[t]["state"], steps[:t]) == full_ids[: spans[t][0]] for t in range(len(steps))
    )

    with torch.no_grad():
        single = d.episode_turn_logprobs(steps, scoring_mode="single_pass")
        per_turn = d.episode_turn_logprobs(steps, scoring_mode="per_turn")
    worst = 0.0
    for t, (a, b) in enumerate(zip(single, per_turn), start=1):
        diff = (a.float() - b.float()).abs().max().item()
        worst = max(worst, diff)
        print(f"turn {t}: max |single_pass - per_turn| = {diff:.3e} over {a.numel()} tokens")

    print(f"rollout contexts are exact prefixes of the scored sequence: {prefix_ok}")
    passed = prefix_ok and worst <= args.tol
    print(f"{'PASS' if passed else 'FAIL'}: max diff {worst:.3e} (tol {args.tol:g}, dtype {args.dtype})")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
