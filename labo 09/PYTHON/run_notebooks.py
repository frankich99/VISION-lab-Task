#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ejecuta un cuaderno de Colab/local y guarda las salidas embebidas."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

SCRIPT_DIR = Path(__file__).resolve().parent
COLAB_DIR = SCRIPT_DIR.parent / "COLAB"


def run(path: Path, timeout: int = 2400) -> None:
    print(f"[run] {path}")
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="cvai",
        resources={"metadata": {"path": str(COLAB_DIR)}},
        allow_errors=False,
    )
    client.execute()
    nbformat.write(nb, path)
    print(f"[ok]  {path}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "both"
    if target in ("901", "both"):
        run(COLAB_DIR / "P09_133962_9.01_PesosPreentrenados.ipynb")
    if target in ("902", "both"):
        run(COLAB_DIR / "P09_133962_9.02_MaskDetection.ipynb")
