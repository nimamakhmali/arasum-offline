import socket
import struct
import sys

HOST, PORT = "127.0.0.1", 7860
N = 15
path = sys.argv[1]
for _ in range(N):
    s = socket.socket()
    s.connect((HOST, PORT))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    s.sendall(("GET %s HTTP/1.1\r\nHost: x\r\n\r\n" % path).encode())
    s.close()
print("sent", N, "aborted requests to", path)
