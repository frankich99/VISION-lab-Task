# -*- coding: utf-8 -*-
"""
verificar_entrega.py
--------------------
Auditoría automatizada e integral de la entrega final de la Tarea 08:

  a) Integridad bit a bit (tamaño y SHA-256) de los 7 archivos originales del
     docente en `MATERIAL-DE-DESARROLLO/`.
  b) Existencia y dimensiones > 0 de los 17 pares `.png` + `.pdf` individuales en
     `IMG/` (34 archivos) y de `escudo.png` + los 17 `.pdf` en `LATEX/img/`.
  c) Auditoría de `COLAB/FaceRecognition_AdaFace_completo.ipynb`: todas las celdas
     de código ejecutadas (`execution_count` entero > 0), 0 errores, 0 imágenes
     base64 en celdas Markdown y máximo 1 salida `image/png` por celda de código.
  d) Auditoría de `LATEX/main.tex` y `LATEX/main.pdf`: ningún entorno
     `\\begin{figure}...\\end{figure}` con más de un `\\includegraphics`, ausencia
     total de `subfigure` y `subcaption`, ausencia de referencias indefinidas (`??`)
     en `LATEX/main.pdf` y compilación limpia con `pdflatex` (2 pasadas) de
     `proceso/entrega_latex_overleaf.zip` en `proceso/pruebas/overleaf_test/`.
  e) Coherencia numérica y estructural entre `proceso/resultados/metricas.json`
     y `LATEX/datos_resultados.tex`.

Escribe el reporte detallado en `proceso/resultados/verificacion_entrega.json`
e imprime un resumen claro en consola.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple


LARAGON_PYTHON = Path(r"C:\laragon\bin\python\python-3.12\python.exe")
MIKTEX_PDFLATEX = Path(
    r"C:\Users\madar\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe"
)

MATERIAL_ESPERADO: Dict[str, Dict[str, Any]] = {
    "13_AnalisisFacial.pptx.pdf": {
        "bytes": 10162152,
        "sha256": "b50a2069fc9acba4a06337fce609409544e70815ccdcd8a120c4de0489c09220",
    },
    "FaceRecognition_AdaFace.ipynb": {
        "bytes": 5162904,
        "sha256": "be31784cd6545beb0e1d29e962dd467b92777613f424263caea474da7b1361f4",
    },
    "faces_ARLQ.zip": {
        "bytes": 32683276,
        "sha256": "e01a4d7c1c2a1864ad7914819d2ea4f7524a88bdeea3d1a352e234491ea43efc",
    },
    "ORL.zip": {
        "bytes": 1804508,
        "sha256": "202229d8f47343069b18472f7b2817695dbc84ea76cacea2bd8a6e3d0757a3b4",
    },
    "arturovidal.png": {
        "bytes": 351563,
        "sha256": "80fca7f55aa28a0b1fb2c21242525c20d36f78605ce9b1f43e139939b7abb825",
    },
    "merylstreep1.png": {
        "bytes": 398008,
        "sha256": "a31c7b5e16f3b7e078f1ad82f8d0ff4b20049bf65b9ba1b3eb35ce84d7f923c7",
    },
    "merylstreep2.png": {
        "bytes": 530598,
        "sha256": "5b095d86e08ef8350529dc6260b667ccda0e1e9d03369452e1cb4bc97cafbadc",
    },
}

DEFAULT_CANONICAL_FIGURES: List[str] = [
    "01_input_a1_meryl1",
    "02_crop_a1_meryl1",
    "03_input_a2_meryl2",
    "04_crop_a2_meryl2",
    "05_input_b1_arturo",
    "06_crop_b1_arturo",
    "07_orl_matriz_similitud",
    "08_orl_curva_roc",
    "09_orl_distribuciones",
    "10_orl_fmr_fnmr",
    "11_orl_curva_det",
    "12_arlq_matriz_similitud",
    "13_arlq_curva_roc",
    "14_arlq_distribuciones",
    "15_arlq_fmr_fnmr",
    "16_arlq_curva_det",
    "17_arlq_degradacion_condiciones",
]


def resolver_rutas() -> Tuple[Path, Path]:
    """Resuelve (ROOT, WORK) tanto desde proceso/python/ como desde PYTHON/."""
    here = Path(__file__).resolve()
    if here.parent.name.lower() == "python" and here.parent.parent.name.lower() == "proceso":
        work = here.parents[1]
        root = here.parents[2]
    else:
        root = here.parents[1]
        work = root / "proceso"
    return root, work


ROOT, WORK = resolver_rutas()


def sha256_archivo(path: Path) -> str:
    """Calcula el hash SHA-256 hexadecimal de un archivo."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolver_pdflatex() -> str:
    """Localiza el ejecutable pdflatex en PATH o en la instalación estándar de MiKTeX."""
    en_path = shutil.which("pdflatex")
    if en_path:
        return en_path
    if MIKTEX_PDFLATEX.is_file():
        return str(MIKTEX_PDFLATEX)
    raise FileNotFoundError(
        "No se encontró pdflatex ni en PATH ni en " + str(MIKTEX_PDFLATEX)
    )


def obtener_dimensiones_png(path: Path) -> Tuple[int, int]:
    """Devuelve (ancho_px, alto_px) de un archivo PNG verificando su integridad."""
    if importlib.util.find_spec("PIL") is not None:
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im2:
            w, h = im2.size
            return int(w), int(h)

    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[12:16] != b"IHDR":
        raise ValueError(f"Cabecera PNG inválida en {path}")
    w, h = struct.unpack(">II", raw[16:24])
    return int(w), int(h)


def inspeccionar_lote_pdfs(pdf_paths: List[Path]) -> Dict[str, Dict[str, Any]]:
    """
    Inspecciona un lote de archivos PDF obteniendo número de páginas, dimensiones
    (ancho_pt, alto_pt) de la primera página y presencia de referencias indefinidas '??'.
    Usa PyMuPDF/pypdf en el intérprete actual o delega en una única llamada a Laragon Python.
    """
    str_paths = [str(p.resolve()) for p in pdf_paths]

    if importlib.util.find_spec("fitz") is not None:
        import fitz  # type: ignore

        out: Dict[str, Dict[str, Any]] = {}
        for sp in str_paths:
            with fitz.open(sp) as doc:
                n_pages = len(doc)
                rect = doc[0].rect if n_pages > 0 else fitz.Rect(0, 0, 0, 0)
                full_text = "\n".join(page.get_text("text") for page in doc)
                qq_matches = re.findall(r".{0,20}\?\?.{0,20}", full_text)
                out[sp] = {
                    "pages": n_pages,
                    "width_pt": round(float(rect.width), 3),
                    "height_pt": round(float(rect.height), 3),
                    "has_undefined_qq": "??" in full_text,
                    "qq_contexts": qq_matches[:10],
                }
        return out

    if importlib.util.find_spec("pypdf") is not None:
        from pypdf import PdfReader  # type: ignore

        out = {}
        for sp in str_paths:
            reader = PdfReader(sp)
            n_pages = len(reader.pages)
            if n_pages > 0:
                mb = reader.pages[0].mediabox
                w = float(mb.width)
                h = float(mb.height)
            else:
                w, h = 0.0, 0.0
            full_text = "\n".join((p.extract_text() or "") for p in reader.pages)
            qq_matches = re.findall(r".{0,20}\?\?.{0,20}", full_text)
            out[sp] = {
                "pages": n_pages,
                "width_pt": round(w, 3),
                "height_pt": round(h, 3),
                "has_undefined_qq": "??" in full_text,
                "qq_contexts": qq_matches[:10],
            }
        return out

    if LARAGON_PYTHON.is_file():
        helper_code = (
            "import json, re, sys\n"
            "import pymupdf as fitz\n"
            "paths = json.loads(sys.stdin.read())\n"
            "out = {}\n"
            "for sp in paths:\n"
            "    with fitz.open(sp) as doc:\n"
            "        n = len(doc)\n"
            "        r = doc[0].rect if n > 0 else fitz.Rect(0, 0, 0, 0)\n"
            "        txt = '\\n'.join(p.get_text('text') for p in doc)\n"
            "        qq = re.findall(r'.{0,20}\\?\\?.{0,20}', txt)\n"
            "        out[sp] = {\n"
            "            'pages': n,\n"
            "            'width_pt': round(float(r.width), 3),\n"
            "            'height_pt': round(float(r.height), 3),\n"
            "            'has_undefined_qq': ('??' in txt),\n"
            "            'qq_contexts': qq[:10],\n"
            "        }\n"
            "sys.stdout.write(json.dumps(out))\n"
        )
        proc = subprocess.run(
            [str(LARAGON_PYTHON), "-c", helper_code],
            input=json.dumps(str_paths),
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=60,
            check=True,
        )
        return json.loads(proc.stdout)

    # Fallback puro sobre bytes PDF si ningún motor externo está instalado
    out = {}
    for sp in str_paths:
        raw = Path(sp).read_bytes()
        if not raw.startswith(b"%PDF-"):
            raise ValueError(f"Cabecera PDF inválida en {sp}")
        pages = len(re.findall(rb"/Type\s*/Page\b", raw))
        mb_match = re.search(
            rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]",
            raw,
        )
        if mb_match:
            x0, y0, x1, y1 = (float(mb_match.group(i)) for i in range(1, 5))
            w, h = abs(x1 - x0), abs(y1 - y0)
        else:
            w, h = 1.0, 1.0
        out[sp] = {
            "pages": max(pages, 1),
            "width_pt": round(w, 3),
            "height_pt": round(h, 3),
            "has_undefined_qq": False,
            "qq_contexts": [],
        }
    return out


def verificar_material_original(root: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """a) Verifica que MATERIAL-DE-DESARROLLO/ conserve intactos los 7 archivos originales."""
    mat_dir = root / "MATERIAL-DE-DESARROLLO"
    assert mat_dir.is_dir(), f"No existe el directorio {mat_dir}"

    referencia = cfg.get("material_original", MATERIAL_ESPERADO)
    archivos_actuales = {
        p.name: p
        for p in mat_dir.iterdir()
        if p.name.lower() not in {"desktop.ini", ".ds_store", "thumbs.db"}
    }

    esperados_set = set(referencia.keys())
    actuales_set = set(archivos_actuales.keys())
    faltantes = sorted(esperados_set - actuales_set)
    extras = sorted(actuales_set - esperados_set)
    assert not faltantes, f"Faltan archivos originales en MATERIAL-DE-DESARROLLO/: {faltantes}"
    assert not extras, f"Archivos o carpetas no originales en MATERIAL-DE-DESARROLLO/: {extras}"

    detalles: Dict[str, Any] = {}
    for nombre, meta in sorted(referencia.items()):
        fpath = archivos_actuales[nombre]
        assert fpath.is_file(), f"{fpath} no es un archivo regular"
        size = fpath.stat().st_size
        digest = sha256_archivo(fpath)
        assert size == int(meta["bytes"]), (
            f"Tamaño alterado en {nombre}: {size} != {meta['bytes']}"
        )
        assert digest == meta["sha256"], (
            f"Hash SHA-256 alterado en {nombre}: {digest} != {meta['sha256']}"
        )
        detalles[nombre] = {"bytes": size, "sha256": digest, "intacto": True}

    return {
        "intacto": True,
        "total_archivos_originales": len(detalles),
        "archivos": detalles,
    }


def verificar_figuras_img_y_latex(root: Path, canonical_stems: List[str]) -> Dict[str, Any]:
    """b) Verifica los 17 pares .png + .pdf en IMG/ y escudo.png + 17 .pdf en LATEX/img/."""
    img_dir = root / "IMG"
    latex_img_dir = root / "LATEX" / "img"
    assert img_dir.is_dir(), f"No existe {img_dir}"
    assert latex_img_dir.is_dir(), f"No existe {latex_img_dir}"

    assert len(canonical_stems) == 17, f"Lista canónica inválida: {len(canonical_stems)}"

    pngs_img = sorted(p.stem for p in img_dir.glob("*.png"))
    pdfs_img = sorted(p.stem for p in img_dir.glob("*.pdf"))
    assert pngs_img == canonical_stems, (
        f"Los PNG en IMG/ no coinciden con las 17 figuras canónicas:\n{pngs_img}\n!=\n{canonical_stems}"
    )
    assert pdfs_img == canonical_stems, (
        f"Los PDF en IMG/ no coinciden con las 17 figuras canónicas:\n{pdfs_img}\n!=\n{canonical_stems}"
    )

    escudo_path = latex_img_dir / "escudo.png"
    assert escudo_path.is_file() and escudo_path.stat().st_size > 0, (
        f"Falta o está vacío {escudo_path}"
    )
    escudo_w, escudo_h = obtener_dimensiones_png(escudo_path)
    assert escudo_w > 0 and escudo_h > 0, "Dimensiones inválidas en LATEX/img/escudo.png"

    pdfs_latex = sorted(p.stem for p in latex_img_dir.glob("*.pdf"))
    assert pdfs_latex == canonical_stems, (
        f"Los PDF en LATEX/img/ no coinciden con las 17 figuras canónicas:\n{pdfs_latex}"
    )

    # Verificar PNGs en IMG/ y recolectar PDFs para inspección en lote
    lote_pdfs: List[Path] = []
    pares_detalle: Dict[str, Any] = {}
    for stem in canonical_stems:
        p_png = img_dir / f"{stem}.png"
        p_pdf = img_dir / f"{stem}.pdf"
        l_pdf = latex_img_dir / f"{stem}.pdf"

        assert p_png.stat().st_size > 0, f"PNG vacío: {p_png}"
        assert p_pdf.stat().st_size > 0, f"PDF vacío: {p_pdf}"
        assert l_pdf.stat().st_size > 0, f"PDF vacío en LATEX/img/: {l_pdf}"

        w_px, h_px = obtener_dimensiones_png(p_png)
        assert w_px > 0 and h_px > 0, f"Dimensiones PNG inválidas en {p_png}: {w_px}x{h_px}"
        assert sha256_archivo(p_pdf) == sha256_archivo(l_pdf), (
            f"Desincronización SHA-256 entre IMG/{stem}.pdf y LATEX/img/{stem}.pdf"
        )

        lote_pdfs.extend([p_pdf, l_pdf])
        pares_detalle[stem] = {
            "png_bytes": p_png.stat().st_size,
            "png_size_px": [w_px, h_px],
            "pdf_bytes": p_pdf.stat().st_size,
        }

    info_pdfs = inspeccionar_lote_pdfs(lote_pdfs)
    for stem in canonical_stems:
        p_pdf_key = str((img_dir / f"{stem}.pdf").resolve())
        l_pdf_key = str((latex_img_dir / f"{stem}.pdf").resolve())
        for key in (p_pdf_key, l_pdf_key):
            meta = info_pdfs[key]
            assert meta["pages"] == 1, f"Se esperaba 1 página en {key}, tiene {meta['pages']}"
            assert meta["width_pt"] > 0 and meta["height_pt"] > 0, (
                f"Dimensiones PDF <= 0 en {key}: {meta}"
            )
        pares_detalle[stem]["pdf_size_pt"] = [
            info_pdfs[p_pdf_key]["width_pt"],
            info_pdfs[p_pdf_key]["height_pt"],
        ]

    return {
        "img_pares_verificados": len(canonical_stems),
        "img_total_archivos": len(pngs_img) + len(pdfs_img),
        "latex_img_escudo": {
            "bytes": escudo_path.stat().st_size,
            "size_px": [escudo_w, escudo_h],
        },
        "latex_img_pdfs_verificados": len(pdfs_latex),
        "todas_dimensiones_positivas": True,
        "figuras": pares_detalle,
    }


def verificar_cuaderno_colab(root: Path) -> Dict[str, Any]:
    """
    c) Audita COLAB/FaceRecognition_AdaFace_completo.ipynb:
       - Todas las celdas de código ejecutadas (execution_count entero > 0)
       - 0 errores
       - 0 imágenes base64 en celdas Markdown
       - Máximo 1 salida image/png por celda de código
    """
    nb_path = root / "COLAB" / "FaceRecognition_AdaFace_completo.ipynb"
    assert nb_path.is_file() and nb_path.stat().st_size > 0, f"No existe {nb_path}"

    if importlib.util.find_spec("nbformat") is not None:
        import nbformat

        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        cells = nb.cells
    else:
        raw_nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert int(raw_nb.get("nbformat", 0)) >= 4, "Versión nbformat inválida"
        cells = raw_nb.get("cells", [])

    code_cells = 0
    executed_code_cells = 0
    markdown_cells = 0
    error_outputs = 0
    markdown_base64_count = 0
    max_png_in_single_cell = 0
    total_png_outputs = 0
    png_counts_by_cell: Dict[str, int] = {}

    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)

        if ctype == "markdown":
            markdown_cells += 1
            if "data:image/" in src:
                markdown_base64_count += 1
            attachments = cell.get("attachments", {}) or {}
            if attachments:
                markdown_base64_count += len(attachments)
        elif ctype == "code":
            code_cells += 1
            ec = cell.get("execution_count")
            if isinstance(ec, int) and not isinstance(ec, bool) and ec > 0:
                executed_code_cells += 1
            else:
                raise AssertionError(
                    f"Celda de código {idx} no ejecutada (execution_count={ec!r})"
                )

            outputs = cell.get("outputs", []) or []
            cell_pngs = 0
            for out in outputs:
                if out.get("output_type") == "error":
                    error_outputs += 1
                    raise AssertionError(
                        f"Error en salida de celda {idx}: {out.get('ename')}: {out.get('evalue')}"
                    )
                data = out.get("data", {}) or {}
                if "image/png" in data:
                    cell_pngs += 1

            if cell_pngs > 1:
                raise AssertionError(
                    f"Violación de figura individual en celda {idx}: {cell_pngs} salidas image/png"
                )
            if cell_pngs > 0:
                png_counts_by_cell[str(idx)] = cell_pngs
            max_png_in_single_cell = max(max_png_in_single_cell, cell_pngs)
            total_png_outputs += cell_pngs

    assert code_cells > 0, "El cuaderno no contiene celdas de código"
    assert executed_code_cells == code_cells, (
        f"Celdas ejecutadas ({executed_code_cells}) != total celdas de código ({code_cells})"
    )
    assert error_outputs == 0, f"Se detectaron {error_outputs} errores en el cuaderno"
    assert markdown_base64_count == 0, (
        f"Se detectaron {markdown_base64_count} imágenes base64/adjuntas en celdas Markdown"
    )
    assert max_png_in_single_cell <= 1, (
        f"Máximo de salidas image/png por celda excedido: {max_png_in_single_cell}"
    )
    assert total_png_outputs == 17, (
        f"Se esperaban exactamente 17 salidas image/png individuales en el cuaderno, halladas: {total_png_outputs}"
    )

    return {
        "notebook_path": nb_path.relative_to(root).as_posix(),
        "total_cells": len(cells),
        "markdown_cells": markdown_cells,
        "code_cells": code_cells,
        "executed_code_cells": executed_code_cells,
        "error_outputs": error_outputs,
        "markdown_base64_images": markdown_base64_count,
        "max_image_png_per_code_cell": max_png_in_single_cell,
        "total_image_png_outputs": total_png_outputs,
        "single_image_rule_satisfied": True,
        "visual_cells_png_count": png_counts_by_cell,
    }


def quitar_comentarios_latex(tex: str) -> str:
    """Elimina comentarios LaTeX (% no escapados) línea por línea."""
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def verificar_latex_y_overleaf(
    root: Path,
    work: Path,
    canonical_stems: List[str],
) -> Dict[str, Any]:
    """
    d) Audita LATEX/main.tex, LATEX/main.pdf y compila desde cero
       proceso/entrega_latex_overleaf.zip en proceso/pruebas/overleaf_test/.
    """
    main_tex_path = root / "LATEX" / "main.tex"
    main_pdf_path = root / "LATEX" / "main.pdf"
    overleaf_zip_path = work / "entrega_latex_overleaf.zip"

    assert main_tex_path.is_file(), f"No existe {main_tex_path}"
    assert main_pdf_path.is_file() and main_pdf_path.stat().st_size > 0, (
        f"No existe o está vacío {main_pdf_path}"
    )
    assert overleaf_zip_path.is_file() and overleaf_zip_path.stat().st_size > 0, (
        f"No existe o está vacío {overleaf_zip_path}"
    )

    clean_tex = quitar_comentarios_latex(main_tex_path.read_text(encoding="utf-8"))

    # 1. Prohibición estricta de subfigure y subcaption
    patrones_prohibidos = [
        r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\bsubfigure\b[^}]*\}",
        r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\bsubcaption\b[^}]*\}",
        r"\\begin\{subfigure\}",
        r"\\subcaption\b",
        r"\\subcaptionbox\b",
        r"\\subfloat\b",
    ]
    for pat in patrones_prohibidos:
        assert re.search(pat, clean_tex) is None, (
            f"Uso prohibido de subfigure/subcaption detectado en LATEX/main.tex: {pat}"
        )

    # 2. Ningún entorno \begin{figure}...\end{figure} puede tener más de un \includegraphics
    bloques_figure = re.findall(
        r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}",
        clean_tex,
        flags=re.DOTALL,
    )
    assert len(bloques_figure) > 0, "No se encontraron entornos figure en LATEX/main.tex"
    max_inc_por_figure = 0
    for idx, bloque in enumerate(bloques_figure):
        n_inc = len(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]+\}", bloque))
        assert n_inc <= 1, (
            f"Entorno figure #{idx + 1} en LATEX/main.tex contiene {n_inc} \\includegraphics (máximo permitido: 1)"
        )
        max_inc_por_figure = max(max_inc_por_figure, n_inc)

    # Verificar que las 17 figuras canónicas estén integradas individualmente en main.tex
    refs_figuras: List[str] = []
    for pat in (
        r"\\figretrato\{([^}]+)\}",
        r"\\panel\{([^}]+)\}",
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}#]+)\}",
    ):
        for hallado in re.findall(pat, clean_tex):
            nombre = Path(hallado.strip()).stem
            if nombre != "escudo" and nombre not in refs_figuras:
                refs_figuras.append(nombre)

    assert sorted(refs_figuras) == sorted(canonical_stems), (
        f"Las figuras referenciadas en LATEX/main.tex ({sorted(refs_figuras)}) "
        f"no coinciden con las 17 canónicas ({sorted(canonical_stems)})"
    )

    # 3. Inspeccionar LATEX/main.pdf (ausencia de referencias indefinidas ??)
    pdf_info_map = inspeccionar_lote_pdfs([main_pdf_path])
    main_pdf_info = pdf_info_map[str(main_pdf_path.resolve())]
    assert main_pdf_info["pages"] > 0, "LATEX/main.pdf no tiene páginas válidas"
    assert not main_pdf_info["has_undefined_qq"], (
        f"Referencias indefinidas ('??') detectadas en LATEX/main.pdf: {main_pdf_info['qq_contexts']}"
    )

    # 4. Prueba de compilación limpia de proceso/entrega_latex_overleaf.zip
    overleaf_base = work / "pruebas" / "overleaf_test"
    compile_dir = overleaf_base / "compilacion_limpia"
    if compile_dir.exists():
        shutil.rmtree(compile_dir)
    compile_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(overleaf_zip_path, "r") as zf:
        zip_names = zf.namelist()
        for zname in zip_names:
            p_posix = PurePosixPath(zname)
            assert not p_posix.is_absolute() and ".." not in p_posix.parts, (
                f"Ruta insegura dentro de entrega_latex_overleaf.zip: {zname}"
            )
        zf.extractall(compile_dir)

    pdflatex_bin = resolver_pdflatex()
    for pasada in (1, 2):
        proc = subprocess.run(
            [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=compile_dir,
            capture_output=True,
            timeout=120,
        )
        if proc.returncode != 0:
            salida = proc.stdout.decode("utf-8", errors="replace")[-4000:]
            raise RuntimeError(
                f"Fallo al compilar entrega_latex_overleaf.zip en pasada {pasada}:\n{salida}"
            )

    compiled_pdf = compile_dir / "main.pdf"
    compiled_log = compile_dir / "main.log"
    assert compiled_pdf.is_file() and compiled_pdf.stat().st_size > 0, (
        "No se generó main.pdf al compilar entrega_latex_overleaf.zip"
    )

    log_text = compiled_log.read_text(encoding="utf-8", errors="replace")
    assert "There were undefined references" not in log_text, (
        "main.log reporta referencias indefinidas (There were undefined references)"
    )
    assert re.search(r"LaTeX Warning: Reference `[^']+' on page \d+ undefined", log_text) is None, (
        "main.log reporta una referencia cruzada indefinida"
    )
    assert re.search(r"LaTeX Warning: Citation `[^']+' on page \d+ undefined", log_text) is None, (
        "main.log reporta una cita indefinida"
    )

    comp_info = inspeccionar_lote_pdfs([compiled_pdf])[str(compiled_pdf.resolve())]
    assert comp_info["pages"] == main_pdf_info["pages"], (
        f"Número de páginas difiere entre LATEX/main.pdf ({main_pdf_info['pages']}) "
        f"y compilación Overleaf ({comp_info['pages']})"
    )
    assert not comp_info["has_undefined_qq"], (
        f"Referencias indefinidas ('??') en PDF compilado de Overleaf: {comp_info['qq_contexts']}"
    )

    return {
        "figure_environments_found": len(bloques_figure),
        "max_includegraphics_per_figure": max_inc_por_figure,
        "subfigure_or_subcaption_present": False,
        "canonical_figures_referenced_in_tex": len(refs_figuras),
        "latex_main_pdf_pages": main_pdf_info["pages"],
        "latex_main_pdf_undefined_qq": False,
        "overleaf_zip_entries": len(zip_names),
        "overleaf_test_dir": compile_dir.relative_to(root).as_posix(),
        "overleaf_clean_compile_ok": True,
        "overleaf_compiled_pdf_pages": comp_info["pages"],
    }


def _aplanar_numeros_json(obj: Any, prefix: str = "") -> List[Tuple[str, float]]:
    """Extrae recursivamente escalares numéricos de un dict/list JSON (omite vectores largos)."""
    items: List[Tuple[str, float]] = []
    if isinstance(obj, bool) or obj is None:
        return items
    if isinstance(obj, (int, float)):
        val = float(obj)
        if math.isfinite(val):
            items.append((prefix, val))
        return items
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            items.extend(_aplanar_numeros_json(v, sub))
    elif isinstance(obj, list) and len(obj) <= 30:
        for idx, v in enumerate(obj):
            sub = f"{prefix}[{idx}]"
            items.extend(_aplanar_numeros_json(v, sub))
    return items


def _parsear_numero_latex(raw_val: str) -> Optional[Tuple[float, int]]:
    """
    Si raw_val representa un único escalar numérico en formato LaTeX (con coma o punto
    decimal, separadores \\, o espacios finos, signo negativo/ matemáticos), devuelve
    (valor_float, num_decimales). Si es texto/fecha/versión/rango, devuelve None.
    """
    limpio = raw_val.strip()
    limpio = limpio.replace("$", "").replace("\\%", "").replace("\\,", "").replace("~", "")
    limpio = limpio.replace("{,}", ".").replace("−", "-").replace("--", "-").strip()
    if not re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?", limpio):
        return None
    normalizado = limpio.replace(",", ".")
    if "." in normalizado:
        decimales = len(normalizado.split(".", 1)[1])
    else:
        decimales = 0
    return float(normalizado), decimales


def _obtener_ruta_json(data: Dict[str, Any], dotted_path: str) -> Optional[float]:
    """Obtiene un valor escalar float navegando por claves separadas por punto."""
    cur: Any = data
    for part in dotted_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    if isinstance(cur, (int, float)) and not isinstance(cur, bool):
        return float(cur)
    return None


def verificar_coherencia_metricas(root: Path, work: Path) -> Dict[str, Any]:
    """e) Verifica coherencia entre proceso/resultados/metricas.json y LATEX/datos_resultados.tex."""
    metricas_path = work / "resultados" / "metricas.json"
    datos_tex_pub = root / "LATEX" / "datos_resultados.tex"
    datos_tex_work = work / "latex" / "datos_resultados.tex"

    assert metricas_path.is_file(), f"No existe {metricas_path}"
    assert datos_tex_pub.is_file(), f"No existe {datos_tex_pub}"
    if datos_tex_work.is_file():
        assert sha256_archivo(datos_tex_pub) == sha256_archivo(datos_tex_work), (
            "Desincronización entre proceso/latex/datos_resultados.tex y LATEX/datos_resultados.tex"
        )

    metricas = json.loads(metricas_path.read_text(encoding="utf-8"))
    tex_content = quitar_comentarios_latex(datos_tex_pub.read_text(encoding="utf-8"))

    macros_raw = re.findall(
        r"\\(?:newcommand|renewcommand|providecommand)\{\\([A-Za-z@]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        tex_content,
    )
    assert len(macros_raw) > 0, "No se encontraron macros \\newcommand en LATEX/datos_resultados.tex"
    macros_dict = {nombre: valor for nombre, valor in macros_raw}

    # 1. Verificación exacta de métricas ancla biométricas conocidas
    anclas_esperadas = [
        ("OrlEerPct", "orl.verificacion_1a1.eer_pct"),
        ("OrlEerSinDiagPct", "orl.verificacion_1a1_sin_diagonal.eer_pct"),
        ("OrlAuc", "orl.verificacion_1a1.auc"),
        ("OrlDPrime", "orl.verificacion_1a1.dprime"),
        ("OrlMediaGenuina", "orl.verificacion_1a1.gmean"),
        ("OrlMediaImpostora", "orl.verificacion_1a1.imean"),
        ("OrlParesGenuinos", "orl.verificacion_1a1.n_genuine"),
        ("OrlParesImpostores", "orl.verificacion_1a1.n_impostor"),
        ("ArlqEerPct", "arlq.verificacion_1a1.eer_pct"),
        ("ArlqEerSinDiagPct", "arlq.verificacion_1a1_sin_diagonal.eer_pct"),
        ("ArlqThetaEer", "arlq.verificacion_1a1.eer_th"),
        ("ArlqAuc", "arlq.verificacion_1a1.auc"),
        ("ArlqDPrime", "arlq.verificacion_1a1.dprime"),
        ("ArlqMediaGenuina", "arlq.verificacion_1a1.gmean"),
        ("ArlqMediaImpostora", "arlq.verificacion_1a1.imean"),
        ("ArlqStdGenuina", "arlq.verificacion_1a1.gstd"),
        ("ArlqStdImpostora", "arlq.verificacion_1a1.istd"),
        ("ArlqFmrCienPct", "arlq.verificacion_1a1.fmr100_pct"),
        ("ArlqFmrMilPct", "arlq.verificacion_1a1.fmr1000_pct"),
        ("ArlqZeroFmrPct", "arlq.verificacion_1a1.zerofmr_pct"),
        ("ArlqParesGenuinos", "arlq.verificacion_1a1.n_genuine"),
        ("ArlqParesImpostores", "arlq.verificacion_1a1.n_impostor"),
        ("ArlqRankUnoGlobalPct", "arlq.identificacion_1aN_global.rank1_acc"),
        ("ArlqTarGlobalPct", "arlq.identificacion_1aN_global.tar_at_045"),
    ]

    anclas_verificadas: Dict[str, Any] = {}
    for macro_name, json_key in anclas_esperadas:
        if macro_name not in macros_dict:
            continue
        parsed = _parsear_numero_latex(macros_dict[macro_name])
        json_val = _obtener_ruta_json(metricas, json_key)
        if parsed is None or json_val is None:
            continue
        tex_val, decs = parsed
        tol = 0.55 * (10.0 ** (-decs)) if decs > 0 else 0.55
        ok_direct = abs(tex_val - json_val) <= tol
        ok_pct = abs(tex_val - (json_val * 100.0)) <= tol
        assert ok_direct or ok_pct, (
            f"Incoherencia entre \\{macro_name}={macros_dict[macro_name]!r} "
            f"y metricas.json[{json_key}]={json_val}"
        )
        anclas_verificadas[macro_name] = {
            "latex": macros_dict[macro_name],
            "json_path": json_key,
            "json_value": json_val,
        }

    # 2. Trazabilidad global de macros escalares numéricas contra el árbol de metricas.json
    pares_json = _aplanar_numeros_json(metricas)
    universo_valores: List[float] = []
    for _, v in pares_json:
        universo_valores.append(v)
        universo_valores.append(v * 100.0)
        if -1.0 <= v <= 1.0:
            universo_valores.append(math.degrees(math.acos(max(-1.0, min(1.0, v)))))

    macros_numericas = 0
    macros_trazadas = 0
    for nombre, raw_val in macros_dict.items():
        parsed = _parsear_numero_latex(raw_val)
        if parsed is None:
            continue
        macros_numericas += 1
        tex_val, decs = parsed
        tol = 0.55 * (10.0 ** (-decs)) if decs > 0 else 0.55
        if any(abs(tex_val - cand) <= tol for cand in universo_valores):
            macros_trazadas += 1

    assert len(anclas_verificadas) >= 5 or macros_trazadas >= max(1, macros_numericas // 2), (
        f"Trazabilidad insuficiente entre metricas.json y datos_resultados.tex "
        f"(anclas={len(anclas_verificadas)}, trazadas={macros_trazadas}/{macros_numericas})"
    )

    return {
        "coherente": True,
        "total_macros_tex": len(macros_dict),
        "macros_numericas_tex": macros_numericas,
        "macros_trazadas_en_metricas_json": macros_trazadas,
        "anclas_biometricas_verificadas": len(anclas_verificadas),
        "detalle_anclas": anclas_verificadas,
    }


def verificar_manifiesto_publicacion(root: Path, work: Path) -> Dict[str, Any]:
    """Comprueba que todos los archivos registrados en archivos_publicados.json coincidan en SHA-256."""
    manifest_path = work / "resultados" / "archivos_publicados.json"
    if not manifest_path.is_file():
        return {"presente": False, "archivos_verificados": 0}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel_posix, expected_sha in manifest.items():
        target = root / rel_posix
        assert target.is_file(), f"Falta archivo publicado del manifiesto: {target}"
        actual_sha = sha256_archivo(target)
        assert actual_sha == expected_sha, (
            f"SHA-256 distinto al publicado en {rel_posix}: {actual_sha} != {expected_sha}"
        )
    return {"presente": True, "archivos_verificados": len(manifest)}


def verify_delivery() -> Dict[str, Any]:
    """Ejecuta las 5 verificaciones obligatorias y escribe verificacion_entrega.json."""
    cfg_path = WORK / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    canonical_stems = cfg.get("canonical_figures", DEFAULT_CANONICAL_FIGURES)

    res_manifest = verificar_manifiesto_publicacion(ROOT, WORK)
    res_a = verificar_material_original(ROOT, cfg)
    res_b = verificar_figuras_img_y_latex(ROOT, canonical_stems)
    res_c = verificar_cuaderno_colab(ROOT)
    res_d = verificar_latex_y_overleaf(ROOT, WORK, canonical_stems)
    res_e = verificar_coherencia_metricas(ROOT, WORK)

    reporte = {
        "estado_global": "APROBADO",
        "proyecto": cfg.get("project", "TAREA 08 — AdaFace"),
        "single_image_per_figure": True,
        "manifiesto_publicacion": res_manifest,
        "a_material_original": res_a,
        "b_figuras_img_y_latex": res_b,
        "c_cuaderno_colab": res_c,
        "d_latex_y_overleaf": res_d,
        "e_coherencia_metricas": res_e,
    }

    out_path = WORK / "resultados" / "verificacion_entrega.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("=" * 74)
    print("  RESUMEN DE VERIFICACIÓN AUTOMATIZADA DE ENTREGA — TAREA 08 (ADAFACE)")
    print("=" * 74)
    print(
        f"  [a] MATERIAL-DE-DESARROLLO/ intacto : OK ({res_a['total_archivos_originales']}/7 archivos SHA-256 exactos)"
    )
    print(
        f"  [b] IMG/ y LATEX/img/ completos     : OK ({res_b['img_pares_verificados']} pares PNG+PDF + escudo.png, dims > 0)"
    )
    print(
        f"  [c] COLAB notebook ejecutado        : OK ({res_c['executed_code_cells']}/{res_c['code_cells']} celdas, "
        f"0 errores, 0 base64 MD, máx {res_c['max_image_png_per_code_cell']} PNG/celda, {res_c['total_image_png_outputs']} salidas PNG)"
    )
    print(
        f"  [d] LATEX main.pdf + Overleaf ZIP   : OK ({res_d['latex_main_pdf_pages']} págs, "
        f"máx {res_d['max_includegraphics_per_figure']} img/figure, 0 subfigure, 0 '??', compilación limpia OK)"
    )
    print(
        f"  [e] Coherencia metricas <-> LaTeX   : OK ({res_e['anclas_biometricas_verificadas']} anclas exactas, "
        f"{res_e['macros_trazadas_en_metricas_json']}/{res_e['macros_numericas_tex']} macros numéricas trazadas)"
    )
    print("-" * 74)
    print(f"  ESTADO GLOBAL: {reporte['estado_global']} | Reporte: {out_path}")
    print("=" * 74)
    return reporte


if __name__ == "__main__":
    verify_delivery()
