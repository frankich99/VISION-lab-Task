# -*- coding: utf-8 -*-
"""
preparar_datos.py
-----------------
Extracción limpia, organización determinista y auditoría integral de los datasets
utilizados en la Tarea 08 (Reconocimiento Facial 1:1 y 1:N con MTCNN + AdaFace):
  1. Caso Básico: merylstreep1.png, merylstreep2.png, arturovidal.png -> proceso/datos/basico/
  2. Dataset ORL: 400 imágenes PNG (40 sujetos x 10 imágenes) -> proceso/datos/ORL/
  3. Dataset AR-LQ: 3,600 imágenes PNG (100 sujetos x 36 condiciones) + readme.txt -> proceso/datos/faces_ARLQ/

Excluye estrictamente metadatos de macOS (__MACOSX, ._* y .DS_Store) y genera el
reporte estructurado en proceso/resultados/auditoria_datasets.json.
"""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image


BASE_DIR = Path(__file__).resolve().parents[2]
MATERIAL_DIR = BASE_DIR / "MATERIAL-DE-DESARROLLO"
DATOS_DIR = BASE_DIR / "proceso" / "datos"
RESULTADOS_DIR = BASE_DIR / "proceso" / "resultados"


def es_metadato_basura(entry_name: str) -> bool:
    """Determina si una entrada dentro de un archivo ZIP corresponde a basura de macOS."""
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
    """Elimina cualquier rastro de __MACOSX, ._* o .DS_Store si existiera previamente."""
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

    return {
        "zip_origen": str(zip_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "zip_bytes": zip_path.stat().st_size,
        "total_entradas_zip": total_entries,
        "entradas_basura_excluidas": ignored_entries,
        "archivos_extraidos": extracted_files,
    }


def copiar_caso_basico() -> List[Dict[str, Any]]:
    """Copia las tres imágenes del caso básico hacia proceso/datos/basico/ y las audita."""
    basico_dir = DATOS_DIR / "basico"
    basico_dir.mkdir(parents=True, exist_ok=True)
    nombres = ["merylstreep1.png", "merylstreep2.png", "arturovidal.png"]
    registros: List[Dict[str, Any]] = []

    for nombre in nombres:
        origen = MATERIAL_DIR / nombre
        if not origen.exists():
            raise FileNotFoundError(f"Imagen básica no encontrada: {origen}")
        destino = basico_dir / nombre
        shutil.copy2(origen, destino)

        with Image.open(destino) as im:
            im.verify()
        arr_bgr = cv2.imread(str(destino), cv2.IMREAD_UNCHANGED)
        if arr_bgr is None or arr_bgr.size == 0:
            raise ValueError(f"Archivo corrupto en caso básico: {destino}")

        h, w = arr_bgr.shape[:2]
        canales = 1 if arr_bgr.ndim == 2 else int(arr_bgr.shape[2])
        es_gris = False
        if canales >= 3:
            es_gris = bool(
                np.array_equal(arr_bgr[:, :, 0], arr_bgr[:, :, 1])
                and np.array_equal(arr_bgr[:, :, 1], arr_bgr[:, :, 2])
            )
        else:
            es_gris = True

        registros.append(
            {
                "archivo": nombre,
                "ruta": str(destino.relative_to(BASE_DIR)).replace("\\", "/"),
                "bytes": destino.stat().st_size,
                "ancho_px": int(w),
                "alto_px": int(h),
                "resolucion": f"{w}x{h}",
                "canales_raw": canales,
                "es_escala_grises": es_gris,
                "corrupto": False,
            }
        )
    return registros


def auditar_carpeta_rostros(
    folder: Path,
    patron: str,
    esperado_total: int,
    esperado_sujetos: int,
    esperado_por_sujeto: int,
    analizar_condiciones_arlq: bool = False,
) -> Dict[str, Any]:
    """Audita exhaustivamente conteos, resoluciones, canales e integridad de un dataset facial."""
    if not folder.exists():
        raise FileNotFoundError(f"Carpeta de dataset no encontrada: {folder}")

    todos_archivos = sorted(os.listdir(folder))
    archivos_png = fnmatch.filter(todos_archivos, patron)
    otros_archivos = [f for f in todos_archivos if f not in archivos_png]

    corruptos: List[str] = []
    resoluciones_counter: Counter[str] = Counter()
    canales_counter: Counter[int] = Counter()
    modos_pil_counter: Counter[str] = Counter()
    sujetos_counter: Counter[str] = Counter()
    condiciones_res: Dict[str, Counter[str]] = {}
    grises_equivalentes = 0

    for fname in archivos_png:
        fpath = folder / fname
        # Parseo de face_<sujeto>_<indice>.png
        stem = Path(fname).stem  # face_xx_yy o face_xxx_yy
        partes = stem.split("_")
        if len(partes) >= 3:
            sujeto_id = partes[1]
            cond_id = partes[2]
            sujetos_counter[sujeto_id] += 1
        else:
            sujeto_id = "desconocido"
            cond_id = "00"

        try:
            with Image.open(fpath) as im:
                modo_pil = im.mode
                w_pil, h_pil = im.size
                arr_rgb = np.asarray(im.convert("RGB"))
            if arr_rgb.size == 0 or arr_rgb.shape[:2] != (h_pil, w_pil):
                corruptos.append(fname)
                continue

            modos_pil_counter[modo_pil] += 1
            res_str = f"{w_pil}x{h_pil}"
            resoluciones_counter[res_str] += 1

            arr_raw = cv2.imread(str(fpath), cv2.IMREAD_UNCHANGED)
            if arr_raw is None:
                corruptos.append(fname)
                continue
            ch = 1 if arr_raw.ndim == 2 else int(arr_raw.shape[2])
            canales_counter[ch] += 1

            if np.array_equal(arr_rgb[:, :, 0], arr_rgb[:, :, 1]) and np.array_equal(
                arr_rgb[:, :, 1], arr_rgb[:, :, 2]
            ):
                grises_equivalentes += 1

            if analizar_condiciones_arlq:
                condiciones_res.setdefault(cond_id, Counter())[res_str] += 1

        except Exception:
            corruptos.append(fname)

    conteos_por_sujeto = set(sujetos_counter.values())
    assert len(archivos_png) == esperado_total, (
        f"Conteo inesperado en {folder.name}: {len(archivos_png)} != {esperado_total}"
    )
    assert len(sujetos_counter) == esperado_sujetos, (
        f"Sujetos inesperados en {folder.name}: {len(sujetos_counter)} != {esperado_sujetos}"
    )
    assert conteos_por_sujeto == {esperado_por_sujeto}, (
        f"Imágenes por sujeto irregulares en {folder.name}: {conteos_por_sujeto}"
    )
    assert len(corruptos) == 0, f"Archivos corruptos detectados en {folder.name}: {corruptos}"

    resultado: Dict[str, Any] = {
        "directorio": str(folder.relative_to(BASE_DIR)).replace("\\", "/"),
        "patron_filtro": patron,
        "total_imagenes_png": len(archivos_png),
        "otros_archivos": otros_archivos,
        "primer_archivo": archivos_png[0] if archivos_png else None,
        "ultimo_archivo": archivos_png[-1] if archivos_png else None,
        "num_sujetos": len(sujetos_counter),
        "imagenes_por_sujeto": esperado_por_sujeto,
        "primer_sujeto_id": sorted(sujetos_counter.keys())[0],
        "ultimo_sujeto_id": sorted(sujetos_counter.keys())[-1],
        "sujetos_ids_muestra": sorted(sujetos_counter.keys())[:5]
        + ["..."]
        + sorted(sujetos_counter.keys())[-5:],
        "modos_pil": dict(modos_pil_counter),
        "canales_raw": {str(k): int(v) for k, v in canales_counter.items()},
        "imagenes_escala_grises_rgb_identico": grises_equivalentes,
        "es_100_por_ciento_grises": grises_equivalentes == len(archivos_png),
        "resoluciones_ancho_x_alto": dict(resoluciones_counter),
        "archivos_corruptos": len(corruptos),
        "lista_corruptos": corruptos,
    }

    if analizar_condiciones_arlq:
        resultado["resolucion_por_indice_yy"] = {
            yy: dict(cnt) for yy, cnt in sorted(condiciones_res.items())
        }

    return resultado


def main() -> None:
    t0 = time.perf_counter()
    DATOS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    limpiar_basura_directorio(DATOS_DIR)

    print("[1/4] Extrayendo ORL.zip de forma limpia...")
    info_zip_orl = extraer_zip_limpio(MATERIAL_DIR / "ORL.zip", DATOS_DIR)
    limpiar_basura_directorio(DATOS_DIR / "ORL")

    print("[2/4] Extrayendo faces_ARLQ.zip de forma limpia...")
    info_zip_arlq = extraer_zip_limpio(MATERIAL_DIR / "faces_ARLQ.zip", DATOS_DIR)
    limpiar_basura_directorio(DATOS_DIR / "faces_ARLQ")

    print("[3/4] Copiando y auditando imágenes del Caso Básico...")
    auditoria_basico = copiar_caso_basico()

    print("[4/4] Auditando integridad de ORL (400 PNG) y faces_ARLQ (3,600 PNG)...")
    auditoria_orl = auditar_carpeta_rostros(
        folder=DATOS_DIR / "ORL",
        patron="face*.png",
        esperado_total=400,
        esperado_sujetos=40,
        esperado_por_sujeto=10,
        analizar_condiciones_arlq=False,
    )
    auditoria_arlq = auditar_carpeta_rostros(
        folder=DATOS_DIR / "faces_ARLQ",
        patron="face*.png",
        esperado_total=3600,
        esperado_sujetos=100,
        esperado_por_sujeto=36,
        analizar_condiciones_arlq=True,
    )

    readme_arlq = DATOS_DIR / "faces_ARLQ" / "readme.txt"
    readme_texto = readme_arlq.read_text(encoding="utf-8", errors="replace").strip() if readme_arlq.exists() else ""

    elapsed = round(time.perf_counter() - t0, 3)
    reporte = {
        "fecha_auditoria": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tiempo_ejecucion_seg": elapsed,
        "extraccion_zip": {
            "ORL": info_zip_orl,
            "faces_ARLQ": info_zip_arlq,
        },
        "basico": {
            "directorio": "proceso/datos/basico",
            "total_imagenes": len(auditoria_basico),
            "archivos_corruptos": 0,
            "imagenes": auditoria_basico,
        },
        "orl": auditoria_orl,
        "arlq": {
            **auditoria_arlq,
            "readme_presente": readme_arlq.exists(),
            "readme_resumen": readme_texto,
        },
    }

    out_json = RESULTADOS_DIR / "auditoria_datasets.json"
    out_json.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Auditoría completada exitosamente en {elapsed:.2f} s -> {out_json}")
    print(
        f"  - Caso Básico: {len(auditoria_basico)} PNG | "
        f"ORL: {auditoria_orl['total_imagenes_png']} PNG (corruptos={auditoria_orl['archivos_corruptos']}) | "
        f"AR-LQ: {auditoria_arlq['total_imagenes_png']} PNG (corruptos={auditoria_arlq['archivos_corruptos']})"
    )


if __name__ == "__main__":
    main()
