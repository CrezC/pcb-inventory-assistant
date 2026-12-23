"""Start everything with one command: `python start.py`, or double-click "Start PCB Inventory.bat".

First run: installs the needed packages into .venv if they're missing, and
creates sample data if there is no database. Then it starts the API and the
app, opens the browser, and stops both when this window is closed.
"""
from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "inventory.db"
LOG = ROOT / "data" / "app.log"
VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
NEEDED = ("fastapi", "uvicorn", "sqlalchemy", "pandas", "xgboost", "sklearn", "prophet", "anthropic", "rapidfuzz",
          "yaml", "streamlit", "httpx")
API_PORT, UI_PORT = 8000, 8501


def fetch(url: str) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return None


def api_running(port: int) -> bool:
    """Our API, not some other program that happens to use the port."""
    try:
        return json.loads(fetch(f"http://127.0.0.1:{port}/openapi.json") or "{}")["info"]["title"] == \
            "PCB Inventory Assistant"
    except (ValueError, KeyError, TypeError):
        return False


def free_port(start: int) -> int:
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("No free network port found. Restart the computer and try again.")


def ensure_packages() -> None:
    """Use this Python if it has everything; otherwise set up .venv once and continue there."""
    if all(importlib.util.find_spec(m) for m in NEEDED):
        return
    in_venv = VENV_PY.exists() and Path(sys.executable).resolve() == VENV_PY.resolve()
    if not in_venv:
        if not VENV_PY.exists():
            print("First-time setup. This needs the internet and takes a few minutes, only once.", flush=True)
            subprocess.run([sys.executable, "-m", "venv", str(ROOT / ".venv")], check=True)
        raise SystemExit(subprocess.run([str(VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]).returncode)
    print("Installing what the program needs...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                    "-r", str(ROOT / "requirements.txt")], check=True)


def ensure_data() -> None:
    """Sample data, only when there is no database. Never touches an existing one."""
    if DB.exists() or os.getenv("DATABASE_URL"):
        return
    print("Creating sample data...", flush=True)
    subprocess.run([sys.executable, str(ROOT / "data" / "generate_synthetic.py")], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)


def wait_for(ready, proc: subprocess.Popen, seconds: int = 90) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if ready():
            return
        if proc.poll() is not None:
            break
        time.sleep(0.3)
    raise RuntimeError("it didn't start")


def main() -> int:
    os.chdir(ROOT)
    ensure_packages()
    ensure_data()
    open_browser = "--no-browser" not in sys.argv
    if api_running(API_PORT) and fetch(f"http://127.0.0.1:{UI_PORT}/_stcore/health"):
        print("PCB Inventory is already running. Opening it in your browser.", flush=True)
        if open_browser:
            webbrowser.open(f"http://127.0.0.1:{UI_PORT}")
        return 0
    print("Starting PCB Inventory...", flush=True)
    procs: list[subprocess.Popen] = []
    LOG.parent.mkdir(exist_ok=True)
    try:
        with open(LOG, "w", encoding="utf-8") as log:
            def run(*args: str, **env: str) -> subprocess.Popen:
                p = subprocess.Popen([sys.executable, "-m", *args], cwd=ROOT, stdout=log, stderr=log,
                                     env=os.environ | {"PYTHONUTF8": "1"} | env)
                procs.append(p)
                return p

            port = API_PORT
            if not api_running(port):
                port = free_port(API_PORT)
                api = run("uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port))
                wait_for(lambda: api_running(port), api)
            ui_port = free_port(UI_PORT)
            ui = run("streamlit", "run", "ui/streamlit_app.py", "--server.port", str(ui_port),
                     API_URL=f"http://127.0.0.1:{port}")
            wait_for(lambda: fetch(f"http://127.0.0.1:{ui_port}/_stcore/health"), ui)
            url = f"http://127.0.0.1:{ui_port}"
            if open_browser:
                webbrowser.open(url)
            print(f"\n  PCB Inventory is running.\n\n  It opens in your web browser. If it doesn't, go to {url}\n"
                  "  Keep this window open while you work. Close it when you're finished.\n", flush=True)
            while all(p.poll() is None for p in procs):
                time.sleep(1)
            raise RuntimeError("part of it stopped")
    except KeyboardInterrupt:
        return 0
    except RuntimeError as e:
        print(f"\n  Something went wrong: {e}. Your data is safe.\n"
              f"  Close this window and try again. Details for whoever helps you: {LOG}\n", flush=True)
        return 1
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError:
        print("\n  Setup didn't finish. Check the internet connection, then try again.\n")
        sys.exit(1)
