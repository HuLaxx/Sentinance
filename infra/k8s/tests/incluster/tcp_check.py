"""Runs in a client pod: which of these host:port targets accept a connection?"""

import json
import socket
import sys

result = {}
for target in sys.argv[1:]:
    host, port = target.split(":")
    try:
        with socket.create_connection((host, int(port)), timeout=4):
            result[target] = True
    except OSError:
        result[target] = False
print(json.dumps(result))
