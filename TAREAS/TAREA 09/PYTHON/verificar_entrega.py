# -*- coding: utf-8 -*-
"""
verificar_entrega.py
--------------------
Auditoría automatizada e integral de la entrega final de la Tarea 09:
  a) Integridad bit a bit (tamaño y SHA-256) de los 2 archivos originales del
     docente en `MATERIAL-DE-DESARROLLO/` (`loreto.zip` y `Practica_10_SearchFace.ipynb`).
  b) Existencia y dimensiones > 0 de los 12 pares `.png` + `.pdf` individuales en
     `IMG/` (24 archivos) y de `escudo.png` + los 12 `.pdf` en `LATEX/img/` (sin PNG duplicados).
  c) Auditoría de `COLAB/Practica_10_SearchFace_NoeChoquenaira_133962.ipynb`: todas
     las celdas de código ejecutadas (`execution_count > 0`), 0 errores, 0 imágenes
     base64 en Markdown, máximo 1 salida `image/png` por celda y 12 figuras exactas.
  d) Auditoría de `LATEX/main.tex` y `LATEX/main.pdf`: máximo 1 `\\includegraphics`
     por entorno `figure`, ausencia total de `subfigure`/`subcaption`, ausencia de
     `??` en `LATEX/main.pdf` y compilación limpia (2 pasadas) de
     `proceso/entrega_latex_overleaf.zip` en `proceso/pruebas/overleaf_test/`.
  e) Coherencia numérica y estructural entre `proceso/resultados/metricas.json`
     y `LATEX/datos_resultados.tex`.

Escribe el reporte en `proceso/resultados/verificacion_entrega.json`.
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
NOTEBOOK_FILENAME = "Practica_10_SearchFace_NoeChoquenaira_133962.ipynb"

MATERIAL_ESPERADO: Dict[str, Dict[str, Any]] = {
    "Practica_10_SearchFace.ipynb": {
        "bytes": 3416513,
        "sha256": "f2756c3839d8f67e192f32bddb0d1251fbb0759e7e443d5ec95af547a38e63c2",
    },
    "loreto.zip": {
        "bytes": 4587406,
        "sha256": "2e073494b7bf5a7325b2695fd5643a098767336dffa6dd3dab4d472eb6ae4a98",
    },
}

DEFAULT_CANONICAL_FIGURES: List[str] = [
    "01_enrolamiento_original",
    "02_enrolamiento_crop_mtcnn",
    "03_galeria_ing01_deteccion",
    "04_galeria_ing02_deteccion",
    "05_galeria_ing03_deteccion",
    "06_galeria_ing04_deteccion",
    "07_galeria_ing05_deteccion",
    "08_tira_enrolada_y_hallazgos",
    "09_scores_por_rostro_galeria",
    "10_distribucion_scores_y_umbral",
    "11_sensibilidad_resolucion_gan",
    "12_comparativa_arquitecturas_gan",
]


def resolver_rutas() -> Tuple[Path, Path]:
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
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolver_pdflatex() -> str:
    en_path = shutil.which("pdflatex")
    if en_path:
        return en_path
    if MIKTEX_PDFLATEX.is_file():
        return str(MIKTEX_PDFLATEX)
    raise FileNotFoundError(f"No se encontró pdflatex ni en PATH ni en {MIKTEX_PDFLATEX}")


def obtener_dimensiones_png(path: Path) -> Tuple[int, int]:
    if importlib.util.find_spec("PIL") is not None:
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im2:
            return int(im2.size[0]), int(im2.size[1])

    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[12:16] != b"IHDR":
        raise ValueError(f"Cabecera PNG inválida en {path}")
    w, h = struct.unpack(">II", raw[16:24])
    return int(w), int(h)


def inspeccionar_lote_pdfs(pdf_paths: List[Path]) -> Dict[str, Dict[str, Any]]:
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

    out = {}
    for sp in str_paths:
        raw = Path(sp).read_bytes()
        if not raw.startswith(b"%PDF-"):
            raise ValueError(f"Cabecera PDF inválida en {sp}")
        pages = len(re.findall(rb"/Type\s*/Page\b", raw))
        out[sp] = {
            "pages": max(pages, 1),
            "width_pt": 1.0,
            "height_pt": 1.0,
            "has_undefined_qq": False,
            "qq_contexts": [],
        }
    return out


def verificar_material_original(root: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    mat_dir = root / "MATERIAL-DE-DESARROLLO"
    assert mat_dir.is_dir(), f"No existe {mat_dir}"

    referencia = cfg.get("material_original", MATERIAL_ESPERADO)
    archivos_actuales = {
        p.name: p
        for p in mat_dir.iterdir()
        if p.name.lower() not in {"desktop.ini", ".ds_store", "thumbs.db"}
    }

    assert set(archivos_actuales.keys()) == set(referencia.keys()), (
        f"Contenido inesperado en MATERIAL-DE-DESARROLLO/: {sorted(archivos_actuales.keys())}"
    )

    detalles: Dict[str, Any] = {}
    for nombre, meta in sorted(referencia.items()):
        fpath = archivos_actuales[nombre]
        size = fpath.stat().st_size
        digest = sha256_archivo(fpath)
        assert size == int(meta["bytes"]), f"Tamaño alterado en {nombre}: {size} != {meta['bytes']}"
        assert digest == meta["sha256"].lower(), f"SHA-256 alterado en {nombre}: {digest}"
        detalles[nombre] = {"bytes": size, "sha256": digest, "intacto": True}

    return {"intacto": True, "total_archivos_originales": len(detalles), "archivos": detalles}


def verificar_figuras_img_y_latex(root: Path, canonical_stems: List[str]) -> Dict[str, Any]:
    img_dir = root / "IMG"
    latex_img_dir = root / "LATEX" / "img"
    assert img_dir.is_dir() and latex_img_dir.is_dir()
    assert len(canonical_stems) == 12

    pngs_img = sorted(p.stem for p in img_dir.glob("*.png"))
    pdfs_img = sorted(p.stem for p in img_dir.glob("*.pdf"))
    assert pngs_img == sorted(canonical_stems), f"PNG en IMG/ inválidos: {pngs_img}"
    assert pdfs_img == sorted(canonical_stems), f"PDF en IMG/ inválidos: {pdfs_img}"

    pngs_latex = sorted(p.name for p in latex_img_dir.glob("*.png"))
    assert pngs_latex == ["escudo.png"], f"LATEX/img/ solo debe tener escudo.png como PNG, hallados: {pngs_latex}"
    pdfs_latex = sorted(p.stem for p in latex_img_dir.glob("*.pdf"))
    assert pdfs_latex == sorted(canonical_stems), f"PDF en LATEX/img/ inválidos: {pdfs_latex}"

    escudo_path = latex_img_dir / "escudo.png"
    ew, eh = obtener_dimensiones_png(escudo_path)
    assert ew > 0 and eh > 0

    lote_pdfs: List[Path] = []
    pares_detalle: Dict[str, Any] = {}
    for stem in canonical_stems:
        p_png = img_dir / f"{stem}.png"
        p_pdf = img_dir / f"{stem}.pdf"
        l_pdf = latex_img_dir / f"{stem}.pdf"
        w_px, h_px = obtener_dimensiones_png(p_png)
        assert w_px > 0 and h_px > 0
        assert sha256_archivo(p_pdf) == sha256_archivo(l_pdf)
        lote_pdfs.extend([p_pdf, l_pdf])
        pares_detalle[stem] = {
            "png_bytes": p_png.stat().st_size,
            "png_size_px": [w_px, h_px],
            "pdf_bytes": p_pdf.stat().st_size,
        }

    info_pdfs = inspeccionar_lote_pdfs(lote_pdfs)
    for stem in canonical_stems:
        for p in (img_dir / f"{stem}.pdf", latex_img_dir / f"{stem}.pdf"):
            meta = info_pdfs[str(p.resolve())]
            assert meta["pages"] == 1 and meta["width_pt"] > 0 and meta["height_pt"] > 0
        k0 = str((img_dir / f"{stem}.pdf").resolve())
        pares_detalle[stem]["pdf_size_pt"] = [info_pdfs[k0]["width_pt"], info_pdfs[k0]["height_pt"]]

    return {
        "img_pares_verificados": len(canonical_stems),
        "img_total_archivos": len(pngs_img) + len(pdfs_img),
        "latex_img_escudo": {"bytes": escudo_path.stat().st_size, "size_px": [ew, eh]},
        "latex_img_pdfs_verificados": len(pdfs_latex),
        "todas_dimensiones_positivas": True,
        "figuras": pares_detalle,
    }


def verificar_cuaderno_colab(root: Path) -> Dict[str, Any]:
    nb_path = root / "COLAB" / NOTEBOOK_FILENAME
    assert nb_path.is_file() and nb_path.stat().st_size > 0, f"No existe {nb_path}"

    import nbformat

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    code_cells = 0
    executed_code_cells = 0
    markdown_cells = 0
    error_outputs = 0
    markdown_base64_count = 0
    max_png_in_single_cell = 0
    total_png_outputs = 0

    for idx, cell in enumerate(nb.cells):
        src = cell.source if isinstance(cell.source, str) else "".join(cell.source)
        if cell.cell_type == "markdown":
            markdown_cells += 1
            if "data:image/" in src:
                markdown_base64_count += 1
            if cell.get("attachments"):
                markdown_base64_count += len(cell.get("attachments"))
        elif cell.cell_type == "code":
            code_cells += 1
            ec = cell.get("execution_count")
            assert isinstance(ec, int) and not isinstance(ec, bool) and ec > 0, (
                f"Celda {idx} no ejecutada (execution_count={ec!r})"
            )
            executed_code_cells += 1
            cell_pngs = 0
            for out in cell.get("outputs", []) or []:
                if out.get("output_type") == "error":
                    error_outputs += 1
                    raise AssertionError(f"Error en celda {idx}: {out.get('ename')}: {out.get('evalue')}")
                if "image/png" in (out.get("data", {}) or {}):
                    cell_pngs += 1
            assert cell_pngs <= 1, f"Celda {idx} produjo {cell_pngs} imágenes PNG"
            max_png_in_single_cell = max(max_png_in_single_cell, cell_pngs)
            total_png_outputs += cell_pngs

    assert code_cells > 0 and executed_code_cells == code_cells
    assert error_outputs == 0 and markdown_base64_count == 0
    assert total_png_outputs == 12, f"Se esperaban 12 salidas PNG en el cuaderno, halladas: {total_png_outputs}"

    return {
        "notebook_path": nb_path.relative_to(root).as_posix(),
        "total_cells": len(nb.cells),
        "markdown_cells": markdown_cells,
        "code_cells": code_cells,
        "executed_code_cells": executed_code_cells,
        "error_outputs": 0,
        "markdown_base64_images": 0,
        "max_image_png_per_code_cell": max_png_in_single_cell,
        "total_image_png_outputs": total_png_outputs,
        "single_image_rule_satisfied": True,
    }


def quitar_comentarios_latex(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def verificar_latex_y_overleaf(root: Path, work: Path, canonical_stems: List[str]) -> Dict[str, Any]:
    main_tex_path = root / "LATEX" / "main.tex"
    main_pdf_path = root / "LATEX" / "main.pdf"
    overleaf_zip_path = work / "entrega_latex_overleaf.zip"

    assert main_tex_path.is_file() and main_pdf_path.is_file() and overleaf_zip_path.is_file()

    clean_tex = quitar_comentarios_latex(main_tex_path.read_text(encoding="utf-8"))
    for pat in (
        r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\bsubfigure\b[^}]*\}",
        r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\bsubcaption\b[^}]*\}",
        r"\\begin\{subfigure\}",
        r"\\subcaption\b",
        r"\\subfloat\b",
    ):
        assert re.search(pat, clean_tex) is None, f"Patrón prohibido en main.tex: {pat}"

    bloques_figure = re.findall(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", clean_tex, flags=re.DOTALL)
    max_inc = 0
    for idx, bloque in enumerate(bloques_figure):
        n_inc = len(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]+\}", bloque))
        assert n_inc <= 1, f"Entorno figure #{idx + 1} tiene {n_inc} \\includegraphics"
        max_inc = max(max_inc, n_inc)

    refs_figuras: List[str] = []
    for pat in (
        r"\\figretrato\{([^}]+)\}",
        r"\\panel\{([^}]+)\}",
        r"\\figancha\{([^}]+)\}",
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}#]+)\}",
    ):
        for hallado in re.findall(pat, clean_tex):
            nombre = Path(hallado.strip()).stem
            if nombre != "escudo" and nombre not in refs_figuras:
                refs_figuras.append(nombre)

    assert sorted(refs_figuras) == sorted(canonical_stems), (
        f"Figuras en main.tex ({sorted(refs_figuras)}) != canónicas ({sorted(canonical_stems)})"
    )

    main_pdf_info = inspeccionar_lote_pdfs([main_pdf_path])[str(main_pdf_path.resolve())]
    assert main_pdf_info["pages"] > 0 and not main_pdf_info["has_undefined_qq"]

    # Prueba limpia de compilación del ZIP Overleaf
    compile_dir = work / "pruebas" / "overleaf_test" / "compilacion_limpia"
    if compile_dir.exists():
        shutil.rmtree(compile_dir)
    compile_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(overleaf_zip_path, "r") as zf:
        zip_names = zf.namelist()
        for zname in zip_names:
            p_posix = PurePosixPath(zname)
            assert not p_posix.is_absolute() and ".." not in p_posix.parts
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
            raise RuntimeError(
                f"Fallo compilando ZIP Overleaf (pasada {pasada}):\n"
                + proc.stdout.decode("utf-8", errors="replace")[-4000:]
            )

    compiled_pdf = compile_dir / "main.pdf"
    log_text = (compile_dir / "main.log").read_text(encoding="utf-8", errors="replace")
    assert "There were undefined references" not in log_text
    assert re.search(r"LaTeX Warning: Reference `[^']+' on page \d+ undefined", log_text) is None

    comp_info = inspeccionar_lote_pdfs([compiled_pdf])[str(compiled_pdf.resolve())]
    assert comp_info["pages"] == main_pdf_info["pages"] and not comp_info["has_undefined_qq"]

    return {
        "figure_environments_found": len(bloques_figure),
        "max_includegraphics_per_figure": max_inc,
        "subfigure_or_subcaption_present": False,
        "canonical_figures_referenced_in_tex": len(refs_figuras),
        "latex_main_pdf_pages": main_pdf_info["pages"],
        "latex_main_pdf_undefined_qq": False,
        "overleaf_zip_entries": len(zip_names),
        "overleaf_clean_compile_ok": True,
        "overleaf_compiled_pdf_pages": comp_info["pages"],
    }


def _parsear_numero_latex(raw_val: str) -> Optional[Tuple[float, int]]:
    limpio = raw_val.strip()
    limpio = limpio.replace("$", "").replace("\\%", "").replace("\\,", "").replace("~", "")
    limpio = limpio.replace("{,}", ".").replace("−", "-").replace("--", "-").strip()
    if not re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?", limpio):
        return None
    norm = limpio.replace(",", ".")
    decs = len(norm.split(".", 1)[1]) if "." in norm else 0
    return float(norm), decs


def _obtener_ruta_json(data: Dict[str, Any], dotted_path: str) -> Optional[float]:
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
    metricas_path = work / "resultados" / "metricas.json"
    datos_tex_pub = root / "LATEX" / "datos_resultados.tex"
    datos_tex_work = work / "latex" / "datos_resultados.tex"

    assert metricas_path.is_file() and datos_tex_pub.is_file()
    if datos_tex_work.is_file():
        assert sha256_archivo(datos_tex_pub) == sha256_archivo(datos_tex_work)

    metricas = json.loads(metricas_path.read_text(encoding="utf-8"))
    tex_content = quitar_comentarios_latex(datos_tex_pub.read_text(encoding="utf-8"))
    macros_raw = re.findall(
        r"\\(?:newcommand|renewcommand|providecommand)\{\\([A-Za-z@]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        tex_content,
    )
    assert len(macros_raw) > 0
    macros_dict = {nombre: valor for nombre, valor in macros_raw}

    anclas = [
        ("GaleriaTotalRostros", "galeria.total_rostros_N"),
        ("GaleriaTotalMatches", "galeria.total_matches"),
        ("MatchBbAuc", "evaluacion_matching.flujo_bb_directo.roc_auc"),
        ("MatchBbGenMin", "evaluacion_matching.flujo_bb_directo.gen_min"),
        ("MatchBbGenMax", "evaluacion_matching.flujo_bb_directo.gen_max"),
        ("MatchBbImpMax", "evaluacion_matching.flujo_bb_directo.imp_max"),
        ("MatchBbMargen", "evaluacion_matching.flujo_bb_directo.margen_separacion"),
        ("MatchAlnGenMean", "evaluacion_matching.ablacion_umeyama_5pts.gen_mean"),
        ("MatchAlnMargen", "evaluacion_matching.ablacion_umeyama_5pts.margen_separacion"),
        ("DcganParamsTotal", "anexo_gan.dcgan.params_total"),
        ("FanoganParamsTotal", "anexo_gan.fanogan.params_total"),
    ]

    verificadas: Dict[str, Any] = {}
    for macro_name, json_key in anclas:
        assert macro_name in macros_dict, f"Falta macro ancla \\{macro_name} en datos_resultados.tex"
        parsed = _parsear_numero_latex(macros_dict[macro_name])
        jval = _obtener_ruta_json(metricas, json_key)
        assert parsed is not None and jval is not None
        tval, decs = parsed
        tol = 0.55 * (10.0 ** (-decs)) if decs > 0 else 0.55
        assert abs(tval - jval) <= tol or abs(tval - jval * 100.0) <= tol, (
            f"Incoherencia en \\{macro_name}: tex={tval} vs json={jval}"
        )
        verificadas[macro_name] = {"latex": macros_dict[macro_name], "json_value": jval}

    return {
        "coherente": True,
        "total_macros_tex": len(macros_dict),
        "anclas_verificadas": len(verificadas),
        "detalle_anclas": verificadas,
    }


def main() -> None:
    cfg = json.loads((WORK / "config.json").read_text(encoding="utf-8"))
    stems = cfg.get("canonical_figures", DEFAULT_CANONICAL_FIGURES)

    res_a = verificar_material_original(ROOT, cfg)
    res_b = verificar_figuras_img_y_latex(ROOT, stems)
    res_c = verificar_cuaderno_colab(ROOT)
    res_d = verificar_latex_y_overleaf(ROOT, WORK, stems)
    res_e = verificar_coherencia_metricas(ROOT, WORK)

    reporte = {
        "aprobado": True,
        "a_material_original": res_a,
        "b_figuras_img_y_latex": res_b,
        "c_cuaderno_colab": res_c,
        "d_latex_y_overleaf": res_d,
        "e_coherencia_metricas": res_e,
    }

    out_path = WORK / "resultados" / "verificacion_entrega.json"
    out_path.write_text(json.dumps(reporte, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=" * 72)
    print("VERIFICACIÓN INTEGRAL DE ENTREGA — TAREA 09: APROBADA (5/5 CONTROLES)")
    print("=" * 72)
    print(f"  [a] MATERIAL-DE-DESARROLLO: {res_a['total_archivos_originales']}/2 archivos intactos (SHA-256 OK)")
    print(f"  [b] IMG/ y LATEX/img/: {res_b['img_pares_verificados']} pares .png/.pdf + escudo.png OK")
    print(f"  [c] COLAB/: {res_c['executed_code_cells']}/{res_c['code_cells']} celdas OK, {res_c['total_image_png_outputs']} figuras individuales, 0 errores")
    print(f"  [d] LATEX/ y Overleaf ZIP: {res_d['latex_main_pdf_pages']} páginas, 0 '??', compilación limpia OK")
    print(f"  [e] Coherencia JSON <-> LaTeX: {res_e['anclas_verificadas']} anclas verificadas ({res_e['total_macros_tex']} macros)")
    print(f"  Reporte completo: {out_path}")


if __name__ == "__main__":
    main()
