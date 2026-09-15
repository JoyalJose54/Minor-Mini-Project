"""
Convenience Launcher for the Digital Stethoscope Application.

Starts both:
1. FastAPI Backend (http://127.0.0.1:8000)
2. React Vite Frontend Dev Server (http://localhost:5173)
"""

import subprocess
import sys
import os
import time


def launch_system():
    print("==================================================")
    print("  DIGITAL STETHOSCOPE AUSCULTATION SYSTEM")
    print("  Software-Based Heart and Lung Sound Analysis")
    print("==================================================")

    # 1. Start Backend
    print("[1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ...")
    backend_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload"]
    )

    # 2. Start Frontend
    print("[2/2] Starting React Vite Frontend on http://localhost:5173 ...")
    frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
    npm_cmd = "npm.cmd" if sys.platform == "win32" else "npm"
    frontend_proc = subprocess.Popen(
        [npm_cmd, "run", "dev"],
        cwd=frontend_dir
    )

    print("\n>>> System successfully initialized!")
    print(">>> Open frontend in your browser: http://localhost:5173")
    print(">>> API Swagger Documentation:    http://127.0.0.1:8000/docs")
    print("\nPress Ctrl+C to terminate both servers.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down servers...")
        backend_proc.terminate()
        frontend_proc.terminate()
        print("Done.")


if __name__ == "__main__":
    launch_system()
