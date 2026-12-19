#!/usr/bin/env python3
"""List the GGUF models of a HuggingFace repo, one per line.

Split models (e.g. "UD-Q4_K_M/Model-UD-Q4_K_M-00001-of-00002.gguf") are
listed once, by their first shard: start_bench downloads the remaining
shards itself and llama-server loads them all from the first one.
"""
import re
import sys
from huggingface_hub import list_repo_files

SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")

if len(sys.argv) < 2:
    print(f"Usage: {sys.argv[0]} <repo_id>")
    sys.exit(1)

repo = sys.argv[1]
for f in list_repo_files(repo):
    if not f.endswith('.gguf'):
        continue
    m = SHARD_RE.search(f)
    if m and int(m.group(1)) != 1:
        continue  # not the first shard: covered by the -00001-of-N entry
    print(f)
