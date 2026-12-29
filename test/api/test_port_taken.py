"""`python -m backend.app` on a port that another program has: exit code 98, one line, nothing opened.

Real processes against real listeners in this process, because Windows lets two programs share a
port in some combinations of addresses and no fake shows that.
"""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LISTENERS = ["127.0.0.1", "0.0.0.0", "::"]  # "::" is what Node servers use: IPv6, and IPv4 with it
CASES = [(address, packaged) for address in LISTENERS for packaged in ("1", None)]


def _listen(address: str) -> socket.socket:
    listener = socket.socket(socket.AF_INET6 if ":" in address else socket.AF_INET)
    if ":" in address:
        listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    listener.bind((address, 0))
    listener.listen()
    return listener


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """All cases at once, each API on the port of a listener of its own."""
    started = {}
    for address, packaged in CASES:
        listener = _listen(address)
        data = tmp_path_factory.mktemp("orion-data")
        env = {name: value for name, value in os.environ.items() if not name.startswith("ORION_")}
        env |= {"ORION_DATA_DIR": str(data), "ORION_PORT": str(listener.getsockname()[1])}
        if packaged:
            env["ORION_PACKAGED"] = packaged
        process = subprocess.Popen(
            [sys.executable, "-m", "backend.app"],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
        )
        started[address, packaged] = (process, listener, data)
    yield started
    for process, listener, _ in started.values():
        if process.poll() is None:  # a failed test: without its whole tree, the reloader's worker stays
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        listener.close()


@pytest.mark.parametrize(("address", "packaged"), CASES)
def test_ends_with_98_and_opens_nothing(runs, address, packaged):
    process, listener, data = runs[address, packaged]

    output, _ = process.communicate(timeout=15)

    port = listener.getsockname()[1]
    assert process.returncode == 98, output
    assert f"Port {port} is used by another program" in output
    assert "Traceback" not in output
    assert not (data / "chat-data").exists()
    assert not (data / "chroma-data").exists()
    with socket.create_connection(("127.0.0.1", port), timeout=5):
        assert listener.accept()
