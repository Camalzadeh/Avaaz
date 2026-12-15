#!/bin/bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

shopt -s nullglob
for dir in runs/*_s[0-9]*; do
    [[ -d "$dir" && "$dir" != *_on_azsld ]] || continue
    name=$(basename "$dir")
    [[ "$name" =~ ^(.+)_s[0-9]+$ ]] || continue
    if [[ -f "configs/${BASH_REMATCH[1]}.yaml" ]]; then
        echo "$dir"
    fi
done
