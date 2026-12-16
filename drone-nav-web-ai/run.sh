#!/usr/bin/env bash
# ./run.sh            -> demo mode on http://localhost:8000
# ./run.sh --https    -> HTTPS (needed for the phone camera page over Wi-Fi)
cd "$(dirname "$0")" && python3 -m backend.app "$@"
