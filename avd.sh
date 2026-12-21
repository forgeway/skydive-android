#!/bin/bash
# Shortcut wrapper for `./services/android/serve.sh`.
exec "$(cd "$(dirname "$0")" && pwd)/services/android/serve.sh" "$@"
