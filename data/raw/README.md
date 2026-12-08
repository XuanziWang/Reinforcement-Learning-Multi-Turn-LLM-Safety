# Raw data

Unmodified copies of the two public datasets this project uses. They are committed so that every machine trains and
evaluates on exactly the files of the main run. These are the files the A100 benches used (checked by checksum on
2026-12-08).

| folder | source | license | used by |
|---|---|---|---|
| `mtid/` | MTID, the Multi-Turn Intent Dataset (Hugging Face `Graph-COM/MTID`; Shen et al., "One Turn Too Late", arXiv 2605.05630), copied 2026-11-30 | AGPL-3.0, full text in `mtid/LICENSE`; the dataset card is `mtid/README.md` | training, evaluation and the credit probe (`src/data.py`) |
| `harmbench/` | `harmbench_behaviors_text_all.csv` from HarmBench (github.com/centerforaisafety/HarmBench), copied 2026-11-30 | MIT, in `harmbench/LICENSE` | only the optional warm start (`src/warmstart.py`); the main run did not need it |

MTID has one JSON line per rollout in `{harmful,benign}_{train,valid,test}.jsonl`, with 20 rollouts per goal. The
official splits have disjoint goals: 280 train, 60 valid and 60 test goals per kind. `src/data.py` describes the
fields it relies on. Both datasets contain harmful requests, collected for safety research.
