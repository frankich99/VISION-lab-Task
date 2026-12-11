"""Comprueba copias publicadas y recompila el ZIP de Overleaf en una carpeta limpia."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import zipfile

import nbformat
from pypdf import PdfReader
from preparar_datos import ROOT, WORK
from auditar_cuaderno import audit_notebook


def verify_delivery():
    manifest = json.loads((WORK / "resultados/archivos_publicados.json").read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    notebook = nbformat.read(ROOT / "COLAB/CNN_Bikes3_completo.ipynb",as_version=4)
    nbformat.validate(notebook)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.execution_count is not None for cell in code)
    assert not any(out.output_type == "error" for cell in code for out in cell.outputs)
    notebook_layout = audit_notebook(ROOT / "COLAB/CNN_Bikes3_completo.ipynb")
    archive = WORK / "entrega_latex_overleaf.zip"
    tests = WORK / "pruebas"
    tests.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="overleaf_",dir=tests) as directory:
        directory = Path(directory)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                path = PurePosixPath(name)
                assert not path.is_absolute() and ".." not in path.parts
            z.extractall(directory)
        source = (directory / "main.tex").read_text(encoding="utf-8")
        figures = set(re.findall(r"\\panel\{([^}]+)\}",source))
        assert len(figures) == 13
        assert all((directory / "img" / name).is_file() for name in figures)
        assert "thebibliography" not in source and "\\bibitem" not in source
        for _ in range(2):
            process = subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error","main.tex"],
                                     cwd=directory,capture_output=True,timeout=90)
            if process.returncode:
                raise RuntimeError(process.stdout.decode("utf-8",errors="replace")[-5000:])
        pages = len(PdfReader(directory / "main.pdf").pages)
        assert pages == len(PdfReader(ROOT / "LATEX/main.pdf").pages)
        assert pages <= 15
        log = (directory / "main.log").read_text(encoding="utf-8",errors="replace")
        assert "Overfull" not in log and "undefined references" not in log
    result = {"published_files_verified":len(manifest),"notebook_code_cells_executed":len(code),
               "overleaf_clean_compile":True,"pdf_pages":pages,
               "report_figures":len(figures),
               "notebook_figure_outputs":notebook_layout["notebook_figure_outputs"],
               "notebook_sections":notebook_layout["sections"],
               "outputs_immediately_below_code":True,"final_gallery":False,
               "bibliography":False,"maximum_pages":15,
              "overleaf_zip_sha256":hashlib.sha256(archive.read_bytes()).hexdigest()}
    (WORK / "resultados/verificacion_entrega.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    verify_delivery()
