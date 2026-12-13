#!/usr/bin/env python3
# Rebuild the Gen11 kernels the compiler plugin refused (its "HEX <tag> <offset> <hex>" os_log lines, see logHex in
# plugin.cpp) from a `log stream` capture into <outdir>/<tag>.krn, for offline work with build/xlat/gen11to12.
# Usage: hexlog2krn.py <log stream capture> <outdir>
import os, re, sys

parts = {}
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"irisxe-plugin HEX (\S+) (\d+) ([0-9a-f]+)", line)
    if m:
        parts.setdefault(m.group(1), {})[int(m.group(2))] = bytes.fromhex(m.group(3))
os.makedirs(sys.argv[2], exist_ok=True)
for tag, chunks in parts.items():
    data = b"".join(chunks[o] for o in sorted(chunks))
    want = int(tag.rsplit("-", 1)[1])
    path = os.path.join(sys.argv[2], tag + ".krn")
    open(path, "wb").write(data)
    print("%s %d bytes%s" % (path, len(data), "" if len(data) == want else " (INCOMPLETE, want %d)" % want))
