# -*- coding: utf-8 -*-
"""
revisar_pdf.py
--------------
Inspecciona técnica y visualmente el informe compilado `proceso/latex/main.pdf`
utilizando PyMuPDF (`import pymupdf`):
  1. Verifica número de páginas, ausencia de bloques desbordados fuera de página
     y ausencia de marcadores `??` en el texto renderizado de todas las páginas.
  2. Audita `proceso/latex/main.log` comprobando cero errores LaTeX, cero referencias
     o citas indefinidas y ausencia de desbordamientos (`Overfull \\hbox` / `\\vbox`) graves.
  3. Renderiza cada página del PDF como una imagen PNG individual (1 archivo = 1 página,
     sin mosaicos ni hojas de contacto) en `proceso/pruebas/paginas_pdf/pagina_XX.png`.
  4. Guarda el dictamen estructurado en `proceso/resultados/revision_pdf.json`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pymupdf


DEFAULT_WORK = Path(__file__).resolve().parents[1]


def analizar_log_latex(log_path: Path, umbral_overfull_pt: float = 5.0) -> Dict[str, Any]:
    """Inspecciona main.log buscando errores, referencias `??` y cajas Overfull."""
    if not log_path.exists():
        return {
            "log_presente": False,
            "errores": ["No se encontró main.log"],
            "referencias_indefinidas": [],
            "overfull_todos": [],
            "overfull_graves": [],
        }

    texto = log_path.read_text(encoding="utf-8", errors="replace")
    lineas = texto.splitlines()

    errores = [ln.strip() for ln in lineas if ln.startswith("!")]
    ref_indef = [
        ln.strip()
        for ln in lineas
        if (
            "Reference `" in ln and "undefined" in ln
        )
        or "There were undefined references" in ln
        or "There were multiply-defined labels" in ln
        or ("Citation `" in ln and "undefined" in ln)
    ]

    patron_overfull = re.compile(
        r"Overfull \\[hv]box \(([0-9]+(?:\.[0-9]+)?)pt too (?:wide|high)\)(.*)"
    )
    overfull_todos: List[Dict[str, Any]] = []
    overfull_graves: List[Dict[str, Any]] = []
    for ln in lineas:
        m = patron_overfull.search(ln)
        if m:
            pt = float(m.group(1))
            item = {"exceso_pt": pt, "detalle": ln.strip()}
            overfull_todos.append(item)
            if pt > umbral_overfull_pt:
                overfull_graves.append(item)

    return {
        "log_presente": True,
        "errores": errores,
        "referencias_indefinidas": ref_indef,
        "overfull_todos": overfull_todos,
        "overfull_graves": overfull_graves,
    }


def review(work_dir: Path = DEFAULT_WORK, zoom: float = 1.5) -> Dict[str, Any]:
    """Ejecuta la revisión integral de main.pdf y exporta las páginas PNG individuales."""
    latex_dir = work_dir / "latex"
    pdf_path = latex_dir / "main.pdf"
    log_path = latex_dir / "main.log"
    out_pages_dir = work_dir / "pruebas" / "paginas_pdf"
    results_dir = work_dir / "resultados"

    if not pdf_path.exists():
        raise FileNotFoundError(f"No existe el PDF compilado: {pdf_path}")

    out_pages_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Limpiar capturas antiguas si hubiera un número mayor de páginas previas
    for viejo in out_pages_dir.glob("pagina_*.png"):
        viejo.unlink(missing_ok=True)

    doc = pymupdf.open(pdf_path)
    n_pages = len(doc)
    bloques_fuera: List[Dict[str, Any]] = []
    paginas_con_interrogacion: List[int] = []
    paginas_info: List[Dict[str, Any]] = []
    matriz = pymupdf.Matrix(zoom, zoom)

    for idx, page in enumerate(doc):
        num_pag = idx + 1
        png_path = out_pages_dir / f"pagina_{num_pag:02d}.png"
        pix = page.get_pixmap(matrix=matriz, alpha=False)
        pix.save(png_path)

        texto_pag = page.get_text("text")
        if "??" in texto_pag:
            paginas_con_interrogacion.append(num_pag)

        margen_tol = page.rect + (-3, -3, 3, 3)
        for blk in page.get_text("blocks"):
            rect = pymupdf.Rect(blk[:4])
            if not margen_tol.contains(rect):
                bloques_fuera.append(
                    {
                        "pagina": num_pag,
                        "bbox": [round(float(c), 2) for c in rect],
                    }
                )

        paginas_info.append(
            {
                "pagina": num_pag,
                "archivo_png": str(png_path.relative_to(work_dir)).replace("\\", "/"),
                "ancho_px": pix.width,
                "alto_px": pix.height,
                "caracteres_texto": len(texto_pag.strip()),
                "imagenes_xobject": len(page.get_images(full=True)),
            }
        )

    doc.close()
    log_audit = analizar_log_latex(log_path)

    aprobado = (
        n_pages >= 10
        and len(bloques_fuera) == 0
        and len(paginas_con_interrogacion) == 0
        and len(log_audit["errores"]) == 0
        and len(log_audit["referencias_indefinidas"]) == 0
        and len(log_audit["overfull_graves"]) == 0
    )

    reporte: Dict[str, Any] = {
        "aprobado": aprobado,
        "pdf_ruta": str(pdf_path.relative_to(work_dir)).replace("\\", "/"),
        "pdf_bytes": pdf_path.stat().st_size,
        "n_paginas": n_pages,
        "directorio_miniaturas": str(out_pages_dir.relative_to(work_dir)).replace("\\", "/"),
        "paginas_con_doble_interrogacion": paginas_con_interrogacion,
        "bloques_fuera_de_pagina": bloques_fuera,
        "auditoria_log": log_audit,
        "paginas": paginas_info,
    }

    out_json = results_dir / "revision_pdf.json"
    out_json.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] PDF auditado: {n_pages} páginas ({pdf_path.stat().st_size:,} bytes)")
    print(f"  - Miniaturas individuales: {out_pages_dir} ({n_pages} archivos PNG)")
    print(f"  - Bloques fuera de página: {len(bloques_fuera)}")
    print(f"  - Páginas con '??': {len(paginas_con_interrogacion)}")
    print(f"  - Errores en main.log: {len(log_audit['errores'])}")
    print(f"  - Referencias indefinidas: {len(log_audit['referencias_indefinidas'])}")
    print(f"  - Overfull graves (>5 pt): {len(log_audit['overfull_graves'])}")
    print(f"  - Reporte JSON: {out_json}")

    if not aprobado:
        raise AssertionError(
            f"La auditoría del PDF detectó incidencias. Revise {out_json}."
        )
    return reporte


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita main.pdf y renderiza páginas PNG.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK,
        help="Directorio base `proceso/`.",
    )
    args = parser.parse_args()
    review(work_dir=args.work_dir.resolve())


if __name__ == "__main__":
    main()
