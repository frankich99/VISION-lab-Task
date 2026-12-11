# -*- coding: utf-8 -*-
"""
preparar_datos.py
-----------------
Extracción limpia, organización determinista y auditoría integral del dataset
`loreto.zip` utilizado en la Tarea 09 (Práctica 10: Búsqueda de una cara con
MTCNN + AdaFace):
  - Foto de enrolamiento: `proceso/datos/loreto/loreto.jpg`
  - Galería de búsqueda: `proceso/datos/loreto/fotos/ing01.jpg` .. `ing05.jpg`

Excluye estrictamente metadatos de macOS (`__MACOSX`, `._*` y `.DS_Store`) y
genera el reporte estructurado `proceso/resultados/auditoria_datasets.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image, ImageOps


BASE_DIR = Path(__file__).resolve().parents[2]
MATERIAL_DIR = BASE_DIR / "MATERIAL-DE-DESARROLLO"
DATOS_DIR = BASE_DIR / "proceso" / "datos" / "loreto"
RESULTADOS_DIR = BASE_DIR / "proceso" / "resultados"


def es_metadato_basura(entry_name: str) -> bool:
    """Determina si una entrada dentro de un ZIP corresponde a basura de macOS/Windows."""
    norm = entry_name.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return True
    if "__MACOSX" in parts:
        return True
    basename = parts[-1]
    if basename.startswith("._") or basename == ".DS_Store" or basename.lower() == "thumbs.db":
        return True
    return False


def limpiar_basura_directorio(folder: Path) -> int:
    """Elimina cualquier rastro de __MACOSX, ._* o .DS_Store."""
    eliminados = 0
    if not folder.exists():
        return eliminados
    for root, dirs, files in os.walk(folder, topdown=False):
        root_path = Path(root)
        for f in files:
            if f.startswith("._") or f == ".DS_Store" or f.lower() == "thumbs.db":
                (root_path / f).unlink(missing_ok=True)
                eliminados += 1
        for d in dirs:
            if d == "__MACOSX":
                shutil.rmtree(root_path / d, ignore_errors=True)
                eliminados += 1
    return eliminados


def extraer_zip_limpio(zip_path: Path, destino_base: Path) -> Dict[str, Any]:
    """Extrae un archivo ZIP ignorando directorios y archivos basura de macOS."""
    if not zip_path.exists():
        raise FileNotFoundError(f"No existe el archivo ZIP requerido: {zip_path}")

    if destino_base.exists():
        shutil.rmtree(destino_base)
    destino_base.mkdir(parents=True, exist_ok=True)

    total_entries = 0
    ignored_entries = 0
    extracted_files = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            total_entries += 1
            if info.is_dir():
                continue
            if es_metadato_basura(info.filename):
                ignored_entries += 1
                continue

            rel_path = Path(*[p for p in info.filename.replace("\\", "/").split("/") if p])
            out_path = destino_base / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted_files += 1

    limpiar_basura_directorio(destino_base)

    return {
        "zip_origen": str(zip_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "zip_bytes": int(zip_path.stat().st_size),
        "total_entradas_zip": int(total_entries),
        "entradas_basura_excluidas": int(ignored_entries),
        "archivos_extraidos": int(extracted_files),
    }


def auditar_imagen(img_path: Path, rol: str, indice_k: int | None = None) -> Dict[str, Any]:
    """Verifica integridad, resolución, modo de color y tamaño de una imagen."""
    if not img_path.is_file():
        raise FileNotFoundError(f"Imagen no encontrada: {img_path}")

    with Image.open(img_path) as im_check:
        im_check.verify()

    with Image.open(img_path) as im:
        modo_pil = im.mode
        im_rgb = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im_rgb.size
        arr_rgb = np.asarray(im_rgb, dtype=np.uint8)

    arr_bgr = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if arr_bgr is None or arr_bgr.size == 0 or arr_rgb.shape[:2] != (h, w):
        raise ValueError(f"Archivo de imagen corrupto: {img_path}")

    canales = 1 if arr_bgr.ndim == 2 else int(arr_bgr.shape[2])
    registro: Dict[str, Any] = {
        "rol": rol,
        "archivo": img_path.name,
        "ruta": str(img_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "bytes": int(img_path.stat().st_size),
        "ancho_px": int(w),
        "alto_px": int(h),
        "resolucion": f"{w}x{h}",
        "megapixeles": round((w * h) / 1e6, 3),
        "modo_pil": modo_pil,
        "canales_raw": canales,
        "corrupto": False,
    }
    if indice_k is not None:
        registro["k"] = int(indice_k)
    return registro


def main() -> None:
    t0 = time.perf_counter()
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/2] Extrayendo MATERIAL-DE-DESARROLLO/loreto.zip de forma limpia...")
    info_zip = extraer_zip_limpio(MATERIAL_DIR / "loreto.zip", DATOS_DIR)

    print("[2/2] Auditando foto de enrolamiento y las 5 imágenes de galería...")
    enrolamiento = auditar_imagen(DATOS_DIR / "loreto.jpg", rol="enrolamiento")

    fotos_dir = DATOS_DIR / "fotos"
    nombres_galeria = sorted(
        f for f in os.listdir(fotos_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("._")
    )
    assert nombres_galeria == [f"ing0{i}.jpg" for i in range(1, 6)], (
        f"Galería inesperada: {nombres_galeria}"
    )

    galeria: List[Dict[str, Any]] = [
        auditar_imagen(fotos_dir / nombre, rol="galeria", indice_k=idx)
        for idx, nombre in enumerate(nombres_galeria, start=1)
    ]

    elapsed = round(time.perf_counter() - t0, 3)
    reporte = {
        "fecha_auditoria": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tiempo_ejecucion_seg": elapsed,
        "extraccion_zip": info_zip,
        "total_imagenes_validas": 1 + len(galeria),
        "archivos_corruptos": 0,
        "enrolamiento": enrolamiento,
        "galeria": galeria,
    }

    out_json = RESULTADOS_DIR / "auditoria_datasets.json"
    out_json.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] Auditoría completada en {elapsed:.2f} s -> {out_json}")
    print(
        f"  - Enrolamiento: {enrolamiento['archivo']} ({enrolamiento['resolucion']}) | "
        f"Galería: {len(galeria)} JPG | Basura ZIP excluida: {info_zip['entradas_basura_excluidas']}"
    )


if __name__ == "__main__":
    main()
