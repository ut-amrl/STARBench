#!/usr/bin/env bash
# Run with OUTPUT [--bag NAME] [--memory-only]. Requires huggingface_hub and zstandard.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd -P)
if [[ -n "${SCRATCH:-}" && -z "${HF_HOME:-}" ]]; then
    export HF_HOME="$SCRATCH/.cache/huggingface"
fi
for checkout in "$project/../virtualhome" "$project/virtualhome"; do
    cli="$checkout/virtualhome/helper_scripts/starbench_hf.py"
    if [[ -f "$cli" ]]; then
        exec python3 "$cli" download "$@"
    fi
done
echo "Expected a STARBench v2 VirtualHome checkout in ../virtualhome or the virtualhome submodule." >&2
exit 1
