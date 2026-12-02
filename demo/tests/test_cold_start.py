"""Cold start: the server must come up from an unrelated working directory and serve the built UI."""
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, "demo", "frontend", "dist", "index.html")), reason="run `npm run build` in demo/frontend first")
def test_cold_start_from_other_cwd():
    port = 8765
    env = {**os.environ, "PYTHONPATH": REPO}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "demo.backend.app:default_app", "--factory", "--port", str(port)],
                         cwd=tempfile.gettempdir(), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                urllib.request.urlopen(base + "/shots", timeout=2)
                break
            except OSError:
                assert p.poll() is None, "server exited during startup"
                time.sleep(1)
        else:
            pytest.fail("server not ready in 120 s")
        assert '<div id="root">' in urllib.request.urlopen(base + "/").read().decode()
    finally:
        p.terminate()
        p.wait(10)
