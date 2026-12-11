"""Ejecuta todas las celdas y conserva salidas y log UTF-8 de Jupyter."""
import asyncio
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from preparar_datos import WORK


def execute_notebook():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    path = WORK / "colab/CNN_Bikes3_completo.ipynb"
    notebook = nbformat.read(path, as_version=4)
    log = WORK / "ejecucion_cuaderno_utf8.log"
    with log.open("w", encoding="utf-8") as handle, redirect_stdout(handle), redirect_stderr(handle):
        NotebookClient(notebook, timeout=600, kernel_name="python3",
                       resources={"metadata":{"path":str(path.parent)}}).execute()
        nbformat.write(notebook, path)
        print(f"Cuaderno ejecutado: {len(notebook.cells)} celdas, sin errores.")
    print("Cuaderno ejecutado y guardado:", path)


if __name__ == "__main__":
    execute_notebook()
