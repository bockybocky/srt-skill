#!/usr/bin/env bash
# Shared VibeVoice prompt builder sourced by cloud_asr.sh and cloud_asr_colab.sh.

build_vv_prompt() {
    local terms_file="$1"
    local terms_max="$2"

    if [[ -z "$terms_file" ]]; then
        printf ''
        return 0
    fi

    python3 - "$terms_file" "$terms_max" <<'PY'
from __future__ import annotations

import pathlib
import sys

terms_path = pathlib.Path(sys.argv[1])
terms_max = int(sys.argv[2])
terms: list[str] = []
for line in terms_path.read_text(encoding='utf-8').splitlines():
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    terms.append(line)
print(', '.join(terms[:terms_max]))
PY
}
