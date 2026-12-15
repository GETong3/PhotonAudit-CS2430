"""Read-only worker counters for idle boundaries on a private, node-local socket."""
import atexit
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time


_active = False


def start_worker(out, counts):
    global _active
    if _active:
        return
    folder = tempfile.TemporaryDirectory(prefix="pa-snapshot-")
    address = str(Path(folder.name)/"worker.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(address)
    os.chmod(address, 0o600)
    listener.listen(2)
    def serve():
        while True:
            try:
                client, _ = listener.accept()
            except OSError:
                return
            with client:
                payload = dict(pid=os.getpid(), sampled_epoch=time.time(), counts=dict(counts))
                try:
                    client.sendall(json.dumps(payload).encode())
                except (ConnectionResetError, BrokenPipeError):
                    pass
    threading.Thread(target=serve, name="pa-readonly-snapshot", daemon=True).start()
    pointer = out/".worker-snapshot"
    tmp = pointer.with_suffix(".pending")
    tmp.write_text(address)
    tmp.replace(pointer)
    _active = True
    atexit.register(folder.cleanup)
    atexit.register(listener.close)


def read_worker(out):
    address=(out/".worker-snapshot").read_text().strip()
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(10)
        s.connect(address)
        with s.makefile("rb") as stream:
            row=json.load(stream)
    row["received_epoch"]=time.time()
    return row
