#!/bin/bash
# Launch from Terminal or Finder and retain the Modal build output locally.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="runs/isaac_aspiration"
mkdir -p "$out"
log=$(mktemp "$out/modal-session.XXXXXXXX")
echo "Live render log: $PWD/$log"
uvx_bin=$(command -v uvx || echo "$HOME/.local/bin/uvx")
if (( $# == 0 )); then
    set -- --variant all
fi
"$uvx_bin" --from modal modal run --profile "${MODAL_PROFILE:-obk9}" \
    scripts/isaac/modal_aspiration.py "$@" --reveal 2>&1 | tee "$log"
