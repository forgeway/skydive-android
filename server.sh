#!/bin/bash
# Shortcut wrapper for `./services/vlm/serve.sh`.
exec "$(cd "$(dirname "$0")" && pwd)/services/vlm/serve.sh" "$@"
