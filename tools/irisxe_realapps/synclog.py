# Copy stdin to a file line by line with fsync after each line (survives a hard freeze better than a buffered pipe).
import os, sys
fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
for line in sys.stdin:
    os.write(fd, line.encode()); os.fsync(fd)
