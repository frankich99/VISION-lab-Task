# -*- coding: utf-8 -*-
"""Auditoría programática de estructura, ejecución e imágenes individuales del cuaderno."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re

import nbformat

WORK = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = WORK / "colab" / "Practica_10_SearchFace_NoeChoquenaira_133962.ipynb"
REPORT_PATH = WORK / "resultados" / "estructura_cuaderno.json"

EXPECTED_FIGURES = [
    ("01_enrolamiento_original", 3),
    ("02_enrolamiento_crop_mtcnn", 3),
    ("03_galeria_ing01_deteccion", 8),
    ("04_galeria_ing02_deteccion", 8),
    ("05_galeria_ing03_deteccion", 8),
    ("06_galeria_ing04_deteccion", 8),
    ("07_galeria_ing05_deteccion", 8),
    ("08_tira_enrolada_y_hallazgos", 8),
    ("09_scores_por_rostro_galeria", 7),
    ("10_distribucion_scores_y_umbral", 7),
    ("11_sensibilidad_resolucion_gan", 9),
    ("12_comparativa_arquitecturas_gan", 9),
]

# Orden cronológico en el cuaderno (secciones 3 -> 7 -> 8 -> 9)
EXPECTED_FIGURES_ORDER = [
    ("01_enrolamiento_original", 3),
    ("02_enrolamiento_crop_mtcnn", 3),
    ("09_scores_por_rostro_galeria", 7),
    ("10_distribucion_scores_y_umbral", 7),
    ("03_galeria_ing01_deteccion", 8),
    ("04_galeria_ing02_deteccion", 8),
    ("05_galeria_ing03_deteccion", 8),
    ("06_galeria_ing04_deteccion", 8),
    ("07_galeria_ing05_deteccion", 8),
    ("08_tira_enrolada_y_hallazgos", 8),
    ("11_sensibilidad_resolucion_gan", 9),
    ("12_comparativa_arquitecturas_gan", 9),
]

FORBIDDEN_CODE_PATTERNS = [
    r"plt\.subplots\(\s*1\s*,\s*[2-9]",
    r"plt\.subplots\(\s*[2-9]\s*,",
    r"add_subplot\(\s*1[2-9]",
    r"add_subplot\(\s*[2-9]",
    r"GridSpec",
    r"cv2_imshow",
]


def audit_notebook(path: Path = NOTEBOOK_PATH, require_executed: bool = True) -> dict:
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)

    assert notebook.metadata.get("kernelspec", {}).get("name") == "python3", "kernelspec debe ser python3"
    assert notebook.metadata.get("colab", {}).get("gpuType") == "T4", "colab.gpuType debe ser T4"

    sections_found: list[int] = []
    declared_figures: list[tuple[str, int]] = []
    image_outputs_per_cell: dict[int, int] = {}
    code_cells_total = 0
    code_cells_executed = 0
    markdown_cells_total = 0
    total_png_outputs = 0
    current_section = 0

    for idx, cell in enumerate(notebook.cells):
        src = cell.source if isinstance(cell.source, str) else "".join(cell.source)

        if cell.cell_type == "markdown":
            markdown_cells_total += 1
            assert "data:image/" not in src, f"Imagen base64 prohibida en celda Markdown {idx}"
            match = re.match(r"^##\s+(\d+)\)", src)
            if match:
                current_section = int(match.group(1))
                sections_found.append(current_section)
            continue

        if cell.cell_type != "code":
            continue

        code_cells_total += 1
        ast.parse(src, filename=f"celda_{idx}")

        for pattern in FORBIDDEN_CODE_PATTERNS:
            assert re.search(pattern, src) is None, (
                f"Patrón multi-panel o no permitido '{pattern}' detectado en celda {idx}"
            )

        assert current_section in range(1, 10), f"Celda de código {idx} fuera de las secciones 1..9"
        assert cell.metadata.get("searchface_section") == current_section, (
            f"Metadato searchface_section inconsistente en celda {idx}"
        )

        stems = cell.metadata.get("figure_stems", [])
        assert len(stems) <= 1, f"La celda {idx} declara más de 1 figura: {stems}"
        if stems:
            declared_figures.append((stems[0], current_section))

        errors = [out for out in cell.get("outputs", []) if out.get("output_type") == "error"]
        assert not errors, f"Salida de error detectada en celda {idx}: {errors[0].get('evalue')}"

        png_outputs = [
            out for out in cell.get("outputs", [])
            if "image/png" in out.get("data", {})
        ]

        if require_executed:
            assert isinstance(cell.execution_count, int) and cell.execution_count > 0, (
                f"Celda de código {idx} sin execution_count entero válido: {cell.execution_count}"
            )
            code_cells_executed += 1
            assert len(png_outputs) <= 1, (
                f"Violación de imagen individual en celda {idx}: produjo {len(png_outputs)} imágenes"
            )
            assert len(png_outputs) == len(stems), (
                f"Celda {idx}: se esperaban {len(stems)} salidas PNG ({stems}), encontradas {len(png_outputs)}"
            )
            if png_outputs:
                image_outputs_per_cell[idx] = len(png_outputs)
                total_png_outputs += len(png_outputs)
        else:
            if isinstance(cell.execution_count, int) and cell.execution_count > 0:
                code_cells_executed += 1

    assert sections_found == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], f"Secciones inesperadas: {sections_found}"
    assert declared_figures == EXPECTED_FIGURES_ORDER, (
        f"Índice de figuras individuales no coincide:\n{declared_figures}\n!=\n{EXPECTED_FIGURES_ORDER}"
    )
    if require_executed:
        assert code_cells_executed == code_cells_total, "No todas las celdas de código fueron ejecutadas"
        assert total_png_outputs == len(EXPECTED_FIGURES_ORDER) == 12, (
            f"Se esperaban exactamente 12 figuras individuales, obtenidas: {total_png_outputs}"
        )

    figures_by_section = {
        str(sec): [stem for stem, s in declared_figures if s == sec]
        for sec in range(0, 10)
    }

    return {
        "notebook_path": str(path),
        "require_executed": require_executed,
        "sections": sections_found,
        "total_cells": len(notebook.cells),
        "markdown_cells": markdown_cells_total,
        "code_cells_total": code_cells_total,
        "code_cells_executed": code_cells_executed,
        "markdown_base64_images": 0,
        "multi_panel_figures": 0,
        "single_image_per_visual_cell": True,
        "expected_individual_figures": len(EXPECTED_FIGURES_ORDER),
        "rendered_png_outputs": total_png_outputs if require_executed else None,
        "visual_cell_image_counts": image_outputs_per_cell,
        "figures_by_section": figures_by_section,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita Practica_10_SearchFace_NoeChoquenaira_133962.ipynb")
    parser.add_argument("--pre-exec", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    report = audit_notebook(NOTEBOOK_PATH, require_executed=not args.pre_exec)
    if not args.no_write and not args.pre_exec:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
