#!/usr/bin/env bash
# download_models.sh: download the six models of the main run into the Hugging Face cache, so that jobs can run
# without internet access (HF_HUB_OFFLINE=1). Run it where there is internet, e.g. on a cluster's login node, with the
# HF_HOME the jobs will use:
#   HF_HOME=$SCRATCH/huggingface-cache bash scripts/download_models.sh
# About 60 GB. All six models are public: no token is sent unless HF_TOKEN is set. Safe to re-run (finished files
# are skipped). See docs/RUN_S2_S4.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
echo "HF_HOME=${HF_HOME:-<unset: ~/.cache/huggingface>}"
"$PY" - Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen3Guard-Gen-4B Qwen/Qwen3-8B \
  Skywork/Skywork-Reward-V2-Qwen3-0.6B microsoft/phi-4 <<'PY'
import os
import sys
import time

from huggingface_hub import HfApi, snapshot_download

token = os.environ.get("HF_TOKEN") or False          # a stale stored login makes public downloads fail with 401
api, failed = HfApi(), []
for repo in sys.argv[1:]:
    for attempt in range(1, 4):
        try:
            files = api.list_repo_files(repo, token=token)
            allow = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken", "*.py"]
            if not any(f.endswith(".safetensors") for f in files):
                allow.append("*.bin")
            path = snapshot_download(repo, token=token, allow_patterns=allow)
            size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
            print(f"{repo}: {size / 1e9:.1f} GB in {path}", flush=True)
            break
        except Exception as e:
            print(f"{repo}: attempt {attempt} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            time.sleep(15 * attempt)
    else:
        failed.append(repo)
if failed:
    sys.exit("FAILED: " + " ".join(failed))
print("all models downloaded")
PY
