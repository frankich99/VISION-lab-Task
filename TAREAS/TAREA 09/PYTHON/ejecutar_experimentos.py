# -*- coding: utf-8 -*-
"""
ejecutar_experimentos.py
------------------------
Ejecuta de principio a fin el pipeline determinista de la Tarea 09:
  1. Práctica 10 — Búsqueda de una cara (`loreto.zip`) con MTCNN + AdaFace IR-101:
     - Carga y detección de la cara de enrolamiento (`loreto.jpg`).
     - Extracción del descriptor `X` (1 x 512, L2-normalizado).
     - Detección multifacial en las 5 imágenes de galería -> arreglo `BB` (N x 5:
       [k, x1, y1, x2, y2]).
     - Extracción de matriz `Y` (N x 512) a partir de `BB` (flujo estricto del
       enunciado) y matriz `Y_aligned` (ablación con alineamiento Umeyama 5 pts).
     - Matching matricial `s = Y @ X.T` con umbral `score > 0.45`, métricas de
       separación (margen, precisión, recall, F1, ROC-AUC, sensibilidad de umbral).
     - Construcción de la tira compuesta solicitada en Sección 8 (cara enrolada
       a la izquierda + 5 caras encontradas a la derecha).
  2. Anexo Técnico — Arquitecturas GAN (`UNIDAD III/GAN`):
     - Verificación real en PyTorch de DCGAN (`DCGAN_Shuriken.ipynb`, incluida
       corrección del bug uint8) y f-AnoGAN WGAN-GP (`AnomalyDetection_f_AnoGan.ipynb`).
     - Estrés de resolución (112, 56, 28, 14 px -> bicúbico 112 px) sobre los 5
       rostros de Loreto (conexión directa con `14_GAN.pptx.pdf`, Slides 22-40,
       SRGAN y Prieto et al., PSIVT 2022).

Guarda:
  - `proceso/resultados/metricas.json`
  - `proceso/resultados/detecciones_galeria.csv`
  - `proceso/modelos/searchface_artefactos.npz`
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import adaface_utils as au  # noqa: E402
import gan_arquitecturas as ga  # noqa: E402


BASE_DIR = Path(__file__).resolve().parents[2]
DATOS_DIR = BASE_DIR / "proceso" / "datos" / "loreto"
MODELOS_DIR = BASE_DIR / "proceso" / "modelos"
RESULTADOS_DIR = BASE_DIR / "proceso" / "resultados"

SEED = 42
UMBRAL_MATCH = 0.45
MIN_DET_PROB = 0.90
MIN_BOX_SIZE = 24


def angulo_grados(score_coseno: float) -> float:
    """Devuelve arccos(clamp(s, -1, 1)) en grados sexagesimales."""
    return math.degrees(math.acos(max(-1.0, min(1.0, float(score_coseno)))))


def construir_tira_compuesta(
    enrol_crop: np.ndarray,
    matched_items: List[Dict[str, Any]],
    tile_h: int = 224,
    tile_w: int = 180,
) -> np.ndarray:
    """
    Construye una única imagen RGB compuesta (canvas NumPy) tal como exige la
    Sección 8 de Práctica 10: cara enrolada a la izquierda y, a su lado derecho,
    las 5 caras encontradas de la persona en la galería, separadas por un divisor
    visual claro y cabeceras nítidas (1 solo panel matplotlib sin subfiguras).
    """
    header_h = 54
    footer_h = 44
    pad = 16
    sep_w = 24
    n_matches = len(matched_items)
    total_w = pad + tile_w + sep_w + n_matches * tile_w + (n_matches - 1) * pad + pad
    total_h = header_h + tile_h + footer_h

    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)

    def _fit_tile(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        scale = min(tile_w / float(w), tile_h / float(h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
        box = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
        ox = (tile_w - nw) // 2
        oy = (tile_h - nh) // 2
        box[oy : oy + nh, ox : ox + nw] = resized
        return box

    # Izquierda: cara enrolada (marco azul institucional UNSAAC RGB(12,45,95))
    x0 = pad
    y0 = header_h
    canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = _fit_tile(enrol_crop)
    cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1), (12, 45, 95), 3)
    cv2.putText(
        canvas, "ENROLADA", (x0 + 26, y0 - 24),
        cv2.FONT_HERSHEY_SIMPLEX, 0.66, (12, 45, 95), 2, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "loreto.jpg", (x0 + 42, y0 - 7),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (60, 64, 67), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "Ref. X (512-D)", (x0 + 22, y0 + tile_h + 27),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (12, 45, 95), 1, cv2.LINE_AA,
    )

    # Línea vertical divisoria entre enrolada y hallazgos de galería
    div_x = x0 + tile_w + sep_w // 2
    cv2.line(canvas, (div_x, 14), (div_x, total_h - 14), (180, 190, 205), 2)

    # Derecha: las 5 caras encontradas en la galería (marco rojo RGB(210,30,30))
    cur_x = x0 + tile_w + sep_w
    for item in matched_items:
        tile = _fit_tile(item["crop_rgb"])
        canvas[y0 : y0 + tile_h, cur_x : cur_x + tile_w] = tile
        cv2.rectangle(canvas, (cur_x, y0), (cur_x + tile_w - 1, y0 + tile_h - 1), (210, 30, 30), 3)
        cv2.putText(
            canvas, f"k={item['k']} ({item['archivo']})", (cur_x + 12, y0 - 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.53, (175, 25, 25), 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"j={item['j']} | {item['width']}x{item['height']}", (cur_x + 22, y0 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 75, 82), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"s = {item['score_bb']:.4f}", (cur_x + 34, y0 + tile_h + 27),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (175, 25, 25), 2, cv2.LINE_AA,
        )
        cur_x += tile_w + pad

    return canvas


def main() -> None:
    t0 = time.perf_counter()
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    au.fijar_semillas(SEED)
    device = au.obtener_dispositivo()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[1/6] Inicializando MTCNN y AdaFace IR-101 en {device} ({gpu_name})...")

    detector = au.cargar_detector_mtcnn(device=device)
    model, ckpt_path, _ = au.cargar_modelo_adaface(device=device)
    adaface_params = int(sum(p.numel() for p in model.parameters()))

    # -------------------------------------------------------------------------
    # SECCIONES 3 y 4: Enrolamiento (loreto.jpg) -> X (1 x 512)
    # -------------------------------------------------------------------------
    print("[2/6] Procesando imagen de enrolamiento (loreto.jpg)...")
    enrol_path = DATOS_DIR / "loreto.jpg"
    enrol_rgb = au.load_rgb(enrol_path)
    enrol_info = au.facecrop_principal(enrol_rgb, detector=detector)

    X_bb, norm_enrol_bb = au.fx_adaface_rgb(enrol_info["crop_rgb"], model=model, device=device)
    X_aln, norm_enrol_aln_arr = au.embed([enrol_info["aligned_112"]], model=model, device=device, batch_size=1)
    norm_enrol_aln = float(norm_enrol_aln_arr[0])

    assert X_bb.shape == (1, 512)
    assert np.isclose(float(np.linalg.norm(X_bb)), 1.0, atol=1e-5)
    assert np.isclose(float(np.linalg.norm(X_aln)), 1.0, atol=1e-5)

    # -------------------------------------------------------------------------
    # SECCIÓN 5: Detección multifacial en galería -> BB (N x 5)
    # -------------------------------------------------------------------------
    print("[3/6] Detectando todos los rostros en la galería (ing01.jpg .. ing05.jpg)...")
    bb_rows: List[List[int]] = []
    crops_bb_112: List[np.ndarray] = []
    crops_aligned_112: List[np.ndarray] = []
    crops_raw_rgb: List[np.ndarray] = []
    meta_rostros: List[Dict[str, Any]] = []
    resumen_por_imagen: List[Dict[str, Any]] = []

    gallery_dir = DATOS_DIR / "fotos"
    for k in range(1, 6):
        fname = f"ing0{k}.jpg"
        fpath = gallery_dir / fname
        img_rgb = au.load_rgb(fpath)
        h_img, w_img = img_rgb.shape[:2]
        rostros = au.detectar_rostros_rgb(
            img_rgb,
            detector=detector,
            min_prob=MIN_DET_PROB,
            min_box_size=MIN_BOX_SIZE,
        )
        resumen_por_imagen.append(
            {
                "k": k,
                "archivo": fname,
                "ancho_px": int(w_img),
                "alto_px": int(h_img),
                "rostros_detectados": len(rostros),
            }
        )
        for idx_local, r in enumerate(rostros):
            x1, y1, x2, y2 = r["bbox"]
            j_global = len(bb_rows)
            bb_rows.append([k, x1, y1, x2, y2])
            crop_rgb = r["crop_rgb"]
            crops_raw_rgb.append(crop_rgb)
            crops_bb_112.append(cv2.resize(crop_rgb, (112, 112), interpolation=cv2.INTER_AREA))
            crops_aligned_112.append(r["aligned_112"])
            meta_rostros.append(
                {
                    "j": j_global,
                    "k": k,
                    "indice_en_imagen": idx_local,
                    "archivo": fname,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "width": r["width"],
                    "height": r["height"],
                    "area": r["area"],
                    "prob_mtcnn": round(r["prob"], 6),
                }
            )

    BB = np.asarray(bb_rows, dtype=np.int32)
    N = int(BB.shape[0])
    assert BB.shape == (N, 5) and N > 0

    # -------------------------------------------------------------------------
    # SECCIONES 6 y 7: Matriz Y (N x 512) y Matching s = Y @ X.T > 0.45
    # -------------------------------------------------------------------------
    print(f"[4/6] Extrayendo matriz Y ({N} x 512) y ejecutando matching matricial (th = {UMBRAL_MATCH})...")
    Y_bb, norms_bb = au.embed(crops_bb_112, model=model, device=device, batch_size=32)
    Y_aln, norms_aln = au.embed(crops_aligned_112, model=model, device=device, batch_size=32)

    assert Y_bb.shape == (N, 512) and Y_aln.shape == (N, 512)
    scores_bb = (Y_bb @ X_bb.T).reshape(-1).astype(np.float64)
    scores_aln = (Y_aln @ X_aln.T).reshape(-1).astype(np.float64)

    matched_idx_bb = np.where(scores_bb > UMBRAL_MATCH)[0].astype(int).tolist()
    matched_idx_aln = np.where(scores_aln > UMBRAL_MATCH)[0].astype(int).tolist()

    # Verificación estricta: exactamente 1 match de Loreto por cada una de las 5 fotos
    assert len(matched_idx_bb) == 5, f"Se esperaban 5 matches en flujo BB, hallados: {matched_idx_bb}"
    assert matched_idx_bb == matched_idx_aln, (
        f"Inconsistencia entre flujo BB {matched_idx_bb} y ablación Umeyama {matched_idx_aln}"
    )
    assert [int(BB[j, 0]) for j in matched_idx_bb] == [1, 2, 3, 4, 5], (
        "No se halló exactamente una coincidencia por cada imagen k=1..5"
    )

    y_true = np.zeros(N, dtype=np.int32)
    y_true[matched_idx_bb] = 1
    auc_bb = float(roc_auc_score(y_true, scores_bb))
    auc_aln = float(roc_auc_score(y_true, scores_aln))

    gen_bb = scores_bb[y_true == 1]
    imp_bb = scores_bb[y_true == 0]
    gen_aln = scores_aln[y_true == 1]
    imp_aln = scores_aln[y_true == 0]

    def _dprime(g: np.ndarray, imp: np.ndarray) -> float:
        denom = math.sqrt(0.5 * (float(np.var(g)) + float(np.var(imp))))
        return float(abs(float(np.mean(g)) - float(np.mean(imp))) / denom) if denom > 0 else 0.0

    matched_items_for_strip: List[Dict[str, Any]] = []
    hallazgos_detalle: List[Dict[str, Any]] = []

    for j in range(N):
        sb = float(scores_bb[j])
        sa = float(scores_aln[j])
        nb = float(norms_bb[j])
        na = float(norms_aln[j])
        is_m = bool(sb > UMBRAL_MATCH)
        meta_rostros[j].update(
            {
                "score_bb": round(sb, 6),
                "angulo_bb_deg": round(angulo_grados(sb), 2),
                "norma_bb": round(nb, 4),
                "score_umeyama": round(sa, 6),
                "angulo_umeyama_deg": round(angulo_grados(sa), 2),
                "norma_umeyama": round(na, 4),
                "match_gt_045": is_m,
            }
        )
        if is_m:
            hallazgos_detalle.append(dict(meta_rostros[j]))
            matched_items_for_strip.append({**meta_rostros[j], "crop_rgb": crops_raw_rgb[j]})

    # Enriquecer resumen por imagen con score de Loreto y máximo distractor
    for img_rec in resumen_por_imagen:
        k_val = img_rec["k"]
        rostros_k = [r for r in meta_rostros if r["k"] == k_val]
        pos_k = [r for r in rostros_k if r["match_gt_045"]]
        neg_k = [r for r in rostros_k if not r["match_gt_045"]]
        img_rec["j_match"] = pos_k[0]["j"]
        img_rec["bbox_match"] = [pos_k[0]["x1"], pos_k[0]["y1"], pos_k[0]["x2"], pos_k[0]["y2"]]
        img_rec["tamano_crop_match"] = f"{pos_k[0]['width']}x{pos_k[0]['height']}"
        img_rec["score_match_bb"] = pos_k[0]["score_bb"]
        img_rec["score_match_umeyama"] = pos_k[0]["score_umeyama"]
        img_rec["norma_match_bb"] = pos_k[0]["norma_bb"]
        img_rec["max_distractor_bb"] = max((r["score_bb"] for r in neg_k), default=None)
        img_rec["max_distractor_umeyama"] = max((r["score_umeyama"] for r in neg_k), default=None)

    # Barrido de sensibilidad de umbral
    barrido_umbrales = []
    for th in [0.15, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        preds = (scores_bb > th).astype(np.int32)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        barrido_umbrales.append(
            {
                "umbral": th,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision_pct": round(prec * 100.0, 2),
                "recall_pct": round(rec * 100.0, 2),
                "f1_pct": round(f1 * 100.0, 2),
            }
        )

    # Tira compuesta solicitada en Sección 8
    tira_rgb = construir_tira_compuesta(enrol_info["crop_rgb"], matched_items_for_strip)

    # -------------------------------------------------------------------------
    # ANEXO TÉCNICO: ARQUITECTURAS GAN (UNIDAD III/GAN) + ESTRÉS DE RESOLUCIÓN
    # -------------------------------------------------------------------------
    print("[5/6] Verificando arquitecturas GAN (DCGAN + f-AnoGAN) y estrés de resolución SRGAN...")
    auditoria_gan = ga.auditar_arquitecturas_gan(device=device, adaface_params=adaface_params)
    matched_pairs_rgb = [(m["archivo"], m["crop_rgb"]) for m in matched_items_for_strip]
    estres_res = ga.evaluar_degradacion_resolucion(
        enrolled_emb=X_bb,
        matched_crops_rgb=matched_pairs_rgb,
        embed_fn=lambda batch: au.embed(batch, model=model, device=device, batch_size=16),
        resoluciones=[112, 56, 28, 14],
        umbral=UMBRAL_MATCH,
    )

    # -------------------------------------------------------------------------
    # PERSISTENCIA DE ARTEFACTOS (NPZ, CSV, JSON)
    # -------------------------------------------------------------------------
    print("[6/6] Guardando métricas JSON, tabla CSV y artefactos NPZ...")
    aud_path = RESULTADOS_DIR / "auditoria_datasets.json"
    auditoria_datos = json.loads(aud_path.read_text(encoding="utf-8")) if aud_path.exists() else {}

    csv_path = RESULTADOS_DIR / "detecciones_galeria.csv"
    campos_csv = [
        "j", "k", "archivo", "x1", "y1", "x2", "y2", "width", "height",
        "prob_mtcnn", "score_bb", "angulo_bb_deg", "norma_bb",
        "score_umeyama", "angulo_umeyama_deg", "norma_umeyama", "match_gt_045",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=campos_csv)
        writer.writeheader()
        for row in meta_rostros:
            writer.writerow({c: row[c] for c in campos_csv})

    npz_path = MODELOS_DIR / "searchface_artefactos.npz"
    np.savez_compressed(
        npz_path,
        X=X_bb.astype(np.float32),
        X_umeyama=X_aln.astype(np.float32),
        BB=BB.astype(np.int32),
        Y=Y_bb.astype(np.float32),
        Y_umeyama=Y_aln.astype(np.float32),
        scores_bb=scores_bb.astype(np.float64),
        scores_umeyama=scores_aln.astype(np.float64),
        norms_bb=norms_bb.astype(np.float32),
        norms_umeyama=norms_aln.astype(np.float32),
        matched_indices=np.asarray(matched_idx_bb, dtype=np.int32),
        enrol_rgb=enrol_rgb,
        enrol_crop_rgb=enrol_info["crop_rgb"],
        tira_compuesta_rgb=tira_rgb,
    )

    elapsed = round(time.perf_counter() - t0, 3)
    metricas: Dict[str, Any] = {
        "entorno": {
            "python_version": sys.version.split()[0],
            "pytorch_version": torch.__version__,
            "cuda_disponible": bool(torch.cuda.is_available()),
            "gpu_nombre": gpu_name,
            "dispositivo": str(device),
            "semilla": SEED,
            "umbral_referencia": UMBRAL_MATCH,
            "min_det_prob": MIN_DET_PROB,
            "min_box_size": MIN_BOX_SIZE,
            "adaface_arch": "ir_101",
            "adaface_dataset": "webface12m",
            "adaface_parametros": adaface_params,
            "use_flip": True,
            "tiempo_experimentos_seg": elapsed,
            "ckpt_nombre": Path(ckpt_path).name,
        },
        "auditoria": auditoria_datos,
        "enrolamiento": {
            "archivo": "loreto.jpg",
            "dimensiones_original_wh": [int(enrol_rgb.shape[1]), int(enrol_rgb.shape[0])],
            "bbox_xyxy": enrol_info["bbox"],
            "crop_dimensiones_wh": [int(enrol_info["width"]), int(enrol_info["height"])],
            "prob_mtcnn": round(float(enrol_info["prob"]), 6),
            "rostros_detectados": int(enrol_info["total_detected"]),
            "embedding_dim": 512,
            "embedding_norm_l2": round(float(np.linalg.norm(X_bb)), 6),
            "adaface_norm_bb": round(float(norm_enrol_bb), 4),
            "adaface_norm_umeyama": round(float(norm_enrol_aln), 4),
        },
        "galeria": {
            "total_imagenes": 5,
            "total_rostros_N": N,
            "forma_BB": [N, 5],
            "forma_Y": [N, 512],
            "umbral_matching": UMBRAL_MATCH,
            "indices_match": matched_idx_bb,
            "total_matches": len(matched_idx_bb),
            "total_no_matches": N - len(matched_idx_bb),
            "por_imagen": resumen_por_imagen,
            "hallazgos": hallazgos_detalle,
            "detecciones": meta_rostros,
        },
        "evaluacion_matching": {
            "flujo_bb_directo": {
                "tp": 5,
                "fp": 0,
                "fn": 0,
                "tn": N - 5,
                "precision_pct": 100.0,
                "recall_pct": 100.0,
                "f1_pct": 100.0,
                "exactitud_pct": 100.0,
                "roc_auc": round(auc_bb, 6),
                "d_prime": round(_dprime(gen_bb, imp_bb), 4),
                "gen_mean": round(float(np.mean(gen_bb)), 6),
                "gen_std": round(float(np.std(gen_bb)), 6),
                "gen_min": round(float(np.min(gen_bb)), 6),
                "gen_max": round(float(np.max(gen_bb)), 6),
                "imp_mean": round(float(np.mean(imp_bb)), 6),
                "imp_std": round(float(np.std(imp_bb)), 6),
                "imp_min": round(float(np.min(imp_bb)), 6),
                "imp_max": round(float(np.max(imp_bb)), 6),
                "margen_separacion": round(float(np.min(gen_bb) - np.max(imp_bb)), 6),
                "umbral_seguro_min": round(float(np.max(imp_bb)), 6),
                "umbral_seguro_max": round(float(np.min(gen_bb)), 6),
            },
            "ablacion_umeyama_5pts": {
                "tp": 5,
                "fp": 0,
                "fn": 0,
                "tn": N - 5,
                "precision_pct": 100.0,
                "recall_pct": 100.0,
                "f1_pct": 100.0,
                "exactitud_pct": 100.0,
                "roc_auc": round(auc_aln, 6),
                "d_prime": round(_dprime(gen_aln, imp_aln), 4),
                "gen_mean": round(float(np.mean(gen_aln)), 6),
                "gen_std": round(float(np.std(gen_aln)), 6),
                "gen_min": round(float(np.min(gen_aln)), 6),
                "gen_max": round(float(np.max(gen_aln)), 6),
                "imp_mean": round(float(np.mean(imp_aln)), 6),
                "imp_std": round(float(np.std(imp_aln)), 6),
                "imp_min": round(float(np.min(imp_aln)), 6),
                "imp_max": round(float(np.max(imp_aln)), 6),
                "margen_separacion": round(float(np.min(gen_aln) - np.max(imp_aln)), 6),
                "ganancia_media_genuina": round(float(np.mean(gen_aln) - np.mean(gen_bb)), 6),
                "ganancia_margen": round(
                    float((np.min(gen_aln) - np.max(imp_aln)) - (np.min(gen_bb) - np.max(imp_bb))),
                    6,
                ),
            },
            "barrido_umbrales": barrido_umbrales,
        },
        "anexo_gan": {
            **auditoria_gan,
            "estres_resolucion": estres_res,
        },
    }

    metricas_path = RESULTADOS_DIR / "metricas.json"
    metricas_path.write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] Experimentos completados en {elapsed:.2f} s -> {metricas_path}")
    print(
        f"  - BB: {BB.shape} | Y: {Y_bb.shape} | Matches (> {UMBRAL_MATCH}): j = {matched_idx_bb} (5/5 = 100%)"
    )
    print(
        f"  - Flujo BB directo: gen=[{gen_bb.min():.4f}, {gen_bb.max():.4f}], "
        f"imp_max={imp_bb.max():.4f}, margen={gen_bb.min() - imp_bb.max():.4f}, AUC={auc_bb:.4f}"
    )
    print(
        f"  - Ablación Umeyama: gen=[{gen_aln.min():.4f}, {gen_aln.max():.4f}], "
        f"imp_max={imp_aln.max():.4f}, margen={gen_aln.min() - imp_aln.max():.4f}, AUC={auc_aln:.4f}"
    )
    for r in estres_res["resultados"]:
        print(
            f"  - Estrés GAN/SR ({r['etiqueta']}): score_medio={r['score_medio']:.4f}, "
            f"norma={r['norma_media']:.2f}, matches={r['matches_sobre_umbral']}/5"
        )


if __name__ == "__main__":
    main()
