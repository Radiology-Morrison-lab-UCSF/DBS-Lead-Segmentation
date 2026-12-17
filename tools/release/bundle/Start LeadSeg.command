#!/bin/bash
# Double-click to start LeadSeg (macOS). Uses Node if installed, otherwise Python 3.
cd "$(dirname "$0")"
if command -v node >/dev/null 2>&1; then
  exec node serve.mjs "$@"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import sys; sys.exit(sys.version_info < (3, 7))" 2>/dev/null; then
  exec python3 serve.py "$@"
else
  echo "LeadSeg needs Node.js (https://nodejs.org) or Python 3 to run its local server."
  echo "Install one of them, then double-click this file again."
  read -n 1 -s -r -p "Press any key to close."
fi
