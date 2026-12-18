"""Start the API and the dashboard with one command. Ctrl+C stops both.

Run from any folder: python app/run_app.py [--api-port 8000] [--port 8501] [--no-browser]
"""
import argparse
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def wait_for(url, process, seconds=120):
    for _ in range(seconds * 2):
        if process.poll() is not None:
            sys.exit(f"ERROR: the program behind {url} stopped. Read the message above.")
        try:
            if httpx.get(url, timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    sys.exit(f"ERROR: no answer from {url} after {seconds} seconds.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    api_url, page = f"http://127.0.0.1:{args.api_port}", f"http://localhost:{args.port}"

    running = []
    try:
        print("Loading the data and the models ...")
        running.append(subprocess.Popen([sys.executable, "-m", "uvicorn", "app.api:app", "--port",
                                         str(args.api_port), "--log-level", "warning"], cwd=ROOT))
        wait_for(f"{api_url}/health", running[0])
        running.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/dashboard.py",
                                         "--server.port", str(args.port)],
                                        cwd=ROOT, env={**os.environ, "API_URL": api_url}))
        wait_for(f"{page}/_stcore/health", running[1])
        print(f"\nDashboard: {page}\nAPI docs:  {api_url}/docs\nCtrl+C to stop.")
        if not args.no_browser:
            webbrowser.open(page)
        while all(p.poll() is None for p in running):
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping ...")
    finally:
        for p in running:
            p.terminate()


if __name__ == "__main__":
    main()
