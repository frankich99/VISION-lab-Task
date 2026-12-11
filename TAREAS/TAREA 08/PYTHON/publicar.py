# -*- coding: utf-8 -*-
"""
publicar.py
-----------
Sincroniza de forma limpia y determinista todos los entregables generados en
`proceso/` hacia las carpetas superiores de entrega final (`COLAB/`, `IMG/`,
`LATEX/`, `PYTHON/`), siguiendo la arquitectura de TAREA 05:

  - proceso/colab/FaceRecognition_AdaFace_completo.ipynb -> COLAB/FaceRecognition_AdaFace_completo.ipynb
  - proceso/img/*.png y *.pdf (17 figuras individuales = 34 archivos) -> IMG/
  - proceso/latex/main.tex, autor.tex, datos_resultados.tex, tabla_*.tex, main.pdf -> LATEX/
  - escudo.png + los 17 .pdf de figuras -> LATEX/img/
  - proceso/python/*.py y proceso/requirements*.txt -> PYTHON/

Genera además `proceso/entrega_latex_overleaf.zip` listo para subir directamente
a Overleaf (`main.tex`, `autor.tex`, `datos_resultados.tex`, `tabla_*.tex`,
`img/escudo.png`, `img/*.pdf`) y registra el manifiesto SHA-256 en
`proceso/resultados/archivos_publicados.json`.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple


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


def cargar_figuras_canonicas(work: Path) -> List[str]:
    """Obtiene la lista canónica de las 17 figuras individuales desde config.json."""
    cfg_path = work / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        stems = cfg.get("canonical_figures", [])
        if stems:
            return list(stems)
    # Respaldo: descubrir desde proceso/img/*.pdf
    return sorted(p.stem for p in (work / "img").glob("*.pdf"))


def descubrir_inputs_tex(main_tex_source: str) -> List[str]:
    """Descubre archivos .tex referenciados mediante \\input{...} en main.tex."""
    sin_comentarios = "\n".join(
        re.sub(r"(?<!\\)%.*$", "", linea) for linea in main_tex_source.splitlines()
    )
    encontrados: List[str] = []
    for raw in re.findall(r"\\input\{([^}]+)\}", sin_comentarios):
        limpio = raw.strip()
        if not limpio:
            continue
        nombre = limpio if limpio.endswith(".tex") else f"{limpio}.tex"
        if nombre not in encontrados:
            encontrados.append(nombre)
    return encontrados


def publish() -> Dict[str, str]:
    """Ejecuta la publicación completa y empaqueta el proyecto Overleaf."""
    resultados_dir = WORK / "resultados"
    resultados_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = resultados_dir / "archivos_publicados.json"
    previous: Dict[str, str] = (
        json.loads(manifest_file.read_text(encoding="utf-8"))
        if manifest_file.is_file()
        else {}
    )

    canonical_stems = cargar_figuras_canonicas(WORK)
    if len(canonical_stems) != 17:
        raise RuntimeError(
            f"Se esperaban 17 figuras canónicas individuales, encontradas: {len(canonical_stems)}"
        )

    copies: List[Tuple[Path, Path]] = []

    # 1. Cuaderno de Google Colab ejecutado
    nb_src = WORK / "colab" / "FaceRecognition_AdaFace_completo.ipynb"
    nb_dst = ROOT / "COLAB" / "FaceRecognition_AdaFace_completo.ipynb"
    copies.append((nb_src, nb_dst))

    # 2. Las 17 figuras individuales en PNG y PDF (34 archivos) -> IMG/
    img_work_dir = WORK / "img"
    for stem in canonical_stems:
        for ext in (".png", ".pdf"):
            src = img_work_dir / f"{stem}{ext}"
            dst = ROOT / "IMG" / f"{stem}{ext}"
            copies.append((src, dst))

    # 3. Fuentes y PDF compilado del informe -> LATEX/
    latex_work_dir = WORK / "latex"
    main_tex_path = latex_work_dir / "main.tex"
    if not main_tex_path.is_file():
        raise FileNotFoundError(f"No existe la fuente principal LaTeX: {main_tex_path}")

    main_source = main_tex_path.read_text(encoding="utf-8")
    latex_root_names = ["main.tex", "autor.tex", "datos_resultados.tex"]
    for tabla_path in sorted(latex_work_dir.glob("tabla_*.tex")):
        if tabla_path.name not in latex_root_names:
            latex_root_names.append(tabla_path.name)
    for extra_tex in descubrir_inputs_tex(main_source):
        if extra_tex not in latex_root_names and (latex_work_dir / extra_tex).is_file():
            latex_root_names.append(extra_tex)
    latex_root_names.append("main.pdf")

    for name in latex_root_names:
        copies.append((latex_work_dir / name, ROOT / "LATEX" / name))

    # 4. escudo.png + los 17 .pdf de figuras -> LATEX/img/
    escudo_src = latex_work_dir / "img" / "escudo.png"
    if not escudo_src.is_file() and (ROOT / "LATEX" / "img" / "escudo.png").is_file():
        escudo_src = ROOT / "LATEX" / "img" / "escudo.png"
    copies.append((escudo_src, ROOT / "LATEX" / "img" / "escudo.png"))

    for stem in canonical_stems:
        pdf_name = f"{stem}.pdf"
        cand_latex = latex_work_dir / "img" / pdf_name
        cand_img = img_work_dir / pdf_name
        src_pdf = cand_latex if cand_latex.is_file() else cand_img
        copies.append((src_pdf, ROOT / "LATEX" / "img" / pdf_name))

    # 5. Scripts Python y archivos requirements*.txt -> PYTHON/
    for py_src in sorted((WORK / "python").glob("*.py")):
        copies.append((py_src, ROOT / "PYTHON" / py_src.name))
    for req_src in sorted(WORK.glob("requirements*.txt")):
        copies.append((req_src, ROOT / "PYTHON" / req_src.name))

    # Verificar existencia de todas las fuentes antes de modificar carpetas superiores
    faltantes = [str(src) for src, _ in copies if not src.is_file()]
    if faltantes:
        raise FileNotFoundError(
            "Faltan artefactos requeridos en proceso/ antes de publicar:\n  - "
            + "\n  - ".join(faltantes)
        )

    # Limpiar posibles archivos obsoletos previamente publicados y .png duplicados en LATEX/img/
    wanted_keys = {dst.relative_to(ROOT).as_posix() for _, dst in copies}
    for old_key in list(previous.keys()):
        old_path = ROOT / old_key
        if old_key not in wanted_keys and old_path.is_file():
            old_path.unlink()

    latex_img_dst = ROOT / "LATEX" / "img"
    if latex_img_dst.is_dir():
        for extra_file in latex_img_dst.iterdir():
            if extra_file.is_file():
                rel_key = extra_file.relative_to(ROOT).as_posix()
                if rel_key not in wanted_keys:
                    extra_file.unlink()

    img_dst_dir = ROOT / "IMG"
    if img_dst_dir.is_dir():
        for extra_file in img_dst_dir.iterdir():
            if extra_file.is_file():
                rel_key = extra_file.relative_to(ROOT).as_posix()
                if rel_key not in wanted_keys:
                    extra_file.unlink()

    # Copiar todos los entregables y construir el manifiesto SHA-256
    manifest: Dict[str, str] = {}
    for src, dst in sorted(copies, key=lambda pair: pair[1].relative_to(ROOT).as_posix()):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        rel_key = dst.relative_to(ROOT).as_posix()
        manifest[rel_key] = sha256_archivo(dst)

    manifest_file.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Generar paquete autocontenido para Overleaf (sin main.pdf ni auxiliares)
    overleaf_zip = WORK / "entrega_latex_overleaf.zip"
    overleaf_entries: List[Tuple[Path, str]] = []
    for name in latex_root_names:
        if name == "main.pdf":
            continue
        overleaf_entries.append((ROOT / "LATEX" / name, name))
    overleaf_entries.append((ROOT / "LATEX" / "img" / "escudo.png", "img/escudo.png"))
    for stem in canonical_stems:
        pdf_name = f"{stem}.pdf"
        overleaf_entries.append((ROOT / "LATEX" / "img" / pdf_name, f"img/{pdf_name}"))

    with zipfile.ZipFile(overleaf_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path, arcname in sorted(overleaf_entries, key=lambda item: item[1]):
            zf.write(file_path, arcname=arcname)

    # Registrar trazabilidad final SHA-256
    material_dir = ROOT / "MATERIAL-DE-DESARROLLO"
    trazabilidad = {
        "total_archivos_publicados": len(manifest),
        "overleaf_zip": overleaf_zip.relative_to(ROOT).as_posix(),
        "overleaf_zip_bytes": overleaf_zip.stat().st_size,
        "overleaf_zip_sha256": sha256_archivo(overleaf_zip),
        "overleaf_zip_archivos": [arc for _, arc in sorted(overleaf_entries, key=lambda x: x[1])],
        "material_original_sha256": {
            p.name: sha256_archivo(p)
            for p in sorted(material_dir.iterdir())
            if p.is_file()
        },
        "scripts_python_sha256": {
            p.name: sha256_archivo(p)
            for p in sorted((WORK / "python").glob("*.py"))
        },
    }
    (resultados_dir / "trazabilidad_final.json").write_text(
        json.dumps(trazabilidad, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[OK] Entrega publicada y sincronizada ({len(manifest)} archivos) en COLAB, IMG, LATEX y PYTHON.")
    print(f"[OK] Manifiesto SHA-256: {manifest_file}")
    print(f"[OK] Paquete Overleaf ({len(overleaf_entries)} entradas): {overleaf_zip}")
    return manifest


if __name__ == "__main__":
    publish()
