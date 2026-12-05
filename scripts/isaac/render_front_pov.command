#!/bin/bash
# Film one scored episode through the operator's camera and reveal the MP4.
set -euo pipefail
exec "$(dirname "$0")/render_aspiration.command" --variant pass --seed 0 --view front
