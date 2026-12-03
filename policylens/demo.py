"""Start both local services from the repository root."""

import subprocess
import sys
import time
import urllib.request
from contextlib import ExitStack


def stop(process):
    if process.poll() is None:
        process.terminate()
        process.wait()


def main():
    with ExitStack() as services:

        def start(args):
            p = subprocess.Popen([sys.executable, "-m", *args])
            services.callback(stop, p)
            return p

        api = start(
            ["uvicorn", "policylens.api:app", "--host", "127.0.0.1", "--port", "8104"]
        )
        for _ in range(60):
            if api.poll() is not None:
                raise SystemExit("API startup failed. Check port 8104.")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8104/health", timeout=1):
                    break
            except OSError:
                time.sleep(0.25)
        else:
            raise SystemExit("API health check failed. Ingest the corpus first.")
        ui = start(
            [
                "streamlit",
                "run",
                "app.py",
                "--server.address",
                "127.0.0.1",
                "--server.port",
                "8514",
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
            ]
        )
        print(
            "Open http://127.0.0.1:8514  |  Ctrl+C to stop both services.", flush=True
        )
        try:
            while ui.poll() is None and api.poll() is None:
                time.sleep(0.3)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
