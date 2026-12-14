#!/bin/bash
# Iris Xe (Tiger Lake) Metal driver installer: ./install.sh --help
# (the work is done by tools/installer/irisxe_install.py; macOS's own python3 is enough)
cd "$(dirname "$0")" || exit 1
exec /usr/bin/python3 -I tools/installer/irisxe_install.py "$@"
