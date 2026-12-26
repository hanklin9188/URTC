#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for fmt in svg pdf; do
    "${DRAWIO:-drawio}" --disable-gpu --theme light --export --format "$fmt" --crop --border 20 \
        --output "figures/architecture.$fmt" figures/architecture.drawio
done
