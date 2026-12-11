"""Ejecuta FaceRecognition_AdaFace_completo.ipynb de principio a fin y guarda salidas."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import os
from pathlib import Path
import sys
import time

import nbformat
from nbclient import NotebookClient

WORK = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = WORK / "colab" / "FaceRecognition_AdaFace_completo.ipynb"


def execute_notebook(timeout: int = 1800) -> Path:
    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    # Garantizar que el kernel 'python3' (argv=['python', ...]) use exactamente este mismo intérprete (.venv)
    venv_scripts = str(Path(sys.executable).resolve().parent)
    os.environ["PATH"] = venv_scripts + os.pathsep + os.environ.get("PATH", "")

    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    log_dir = NOTEBOOK_PATH.parent / "salidas_cuaderno"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "ejecucion_cuaderno_utf8.log"

    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as handle, redirect_stdout(handle), redirect_stderr(handle):
        client = NotebookClient(
            notebook,
            timeout=timeout,
            kernel_name="python3",
            resources={"metadata": {"path": str(NOTEBOOK_PATH.parent)}},
        )
        client.execute()
        nbformat.write(notebook, NOTEBOOK_PATH)
        elapsed = time.perf_counter() - t0
        print(f"Cuaderno ejecutado sin errores: {len(notebook.cells)} celdas en {elapsed:.2f} s.")

    print(f"Cuaderno ejecutado y guardado en: {NOTEBOOK_PATH} ({time.perf_counter() - t0:.2f} s)")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    execute_notebook()
