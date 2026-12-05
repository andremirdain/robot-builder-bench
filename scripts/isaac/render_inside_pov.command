#!/bin/bash
# Film the passing trial from inside the cabinet and reveal the MP4 in Finder.
set -euo pipefail
exec "$(dirname "$0")/render_aspiration.command" --variant pass --seed 0 --view inside
