# -*- coding: utf-8 -*-
"""
ejecutar_experimentos.py
------------------------
Ejecuta de principio a fin todos los experimentos biométricos de la Tarea 08
sobre GPU CUDA utilizando MTCNN (facenet-pytorch) + AdaFace (IR-101, WebFace12M):

  1. Caso Básico (Meryl Streep 1, Meryl Streep 2, Arturo Vidal):
     - Verifica tanto el flujo exacto del notebook docente como detección MTCNN en RGB puro.
     - Guarda recortes RGB limpios para visualización en proceso/modelos/caso_basico_crops.npz.
  2. Dataset ORL (400 imágenes, 40 sujetos x 10 muestras, 80x80):
     - Comparaciones individuales (sujetos 18 y 19 con th = 0.45).
     - Matriz de similitud Z (400x400), scores genuinos (4,000) e impostores (156,000),
       más variante fuera de la diagonal (i != j: 3,600 genuinos).
     - Estadísticas biométricas completas con PyEER y evaluación 1:N (Rank-1, galería yy=01).
  3. Dataset AR-LQ (3,600 imágenes, 100 sujetos x 36 condiciones):
     - Matriz de similitud Z (3600x3600), scores genuinos (129,600) e impostores (12,830,400),
       más variante fuera de la diagonal (i != j: 126,000 genuinos).
     - Estadísticas biométricas completas con PyEER.
     - Identificación 1:N (Rank-1) y degradación detallada por condición frente a la galería
       frontal neutra yy=01 (Orig 02-26, B1..B5, L1..L5) incluyendo la norma de AdaFace.

Salidas generadas:
  - proceso/modelos/caso_basico_crops.npz
  - proceso/modelos/embeddings_orl.npz
  - proceso/modelos/embeddings_arlq.npz
  - proceso/resultados/metricas.json
  - proceso/resultados/condiciones_arlq.csv
  - proceso/resultados/comparaciones_individuales.csv
"""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import huggingface_hub
import numpy as np
import torch

# Permitir importación local de adaface_utils.py
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from adaface_utils import (  # noqa: E402
    ARCH_DEFAULT,
    DATASET_DEFAULT,
    HF_REPO_DEFAULT,
    USE_FLIP_DEFAULT,
    calcular_estadisticas_pyeer,
    cargar_detector_mtcnn,
    cargar_modelo_adaface,
    dirfiles,
    evaluar_identificacion_1n,
    extraer_embeddings_directorio,
    face_labels,
    facecrop_con_info,
    fijar_semillas,
    fx_adaface_bgr,
    fx_adaface_rgb,
    genuine_impostor_scores_vectorizado,
    load_rgb,
    obtener_dispositivo,
)


BASE_DIR = Path(__file__).resolve().parents[2]
DATOS_DIR = BASE_DIR / "proceso" / "datos"
MODELOS_DIR = BASE_DIR / "proceso" / "modelos"
RESULTADOS_DIR = BASE_DIR / "proceso" / "resultados"
TH_DEFAULT = 0.45
BATCH_SIZE = 64


def submuestrear_curvas_fiel(
    thrs: np.ndarray,
    fmr: np.ndarray,
    fnmr: np.ndarray,
    eer_th: float,
    max_points: int = 25000,
) -> Dict[str, np.ndarray]:
    """
    Conserva una representación de alta densidad (hasta 25,000 nodos exactos) de las curvas
    thrs, fmr y fnmr de PyEER, preservando extremos, cola logarítmica de bajo FMR y el nodo
    exacto del EER para mantener archivos .npz compactos y curvas idénticas a precisión de trazo.
    """
    n = len(thrs)
    if n <= max_points:
        return {
            "thrs": thrs.astype(np.float32),
            "fmr": fmr.astype(np.float32),
            "fnmr": fnmr.astype(np.float32),
        }

    # Índices uniformes + índices logarítmicos cerca de FMR->0 (final del arreglo en similitud)
    idx_uniform = np.linspace(0, n - 1, max_points // 2, dtype=np.int64)
    # En similitud, thrs es creciente y fmr decrece hacia 0 en los últimos índices
    tail_offsets = np.unique(
        np.geomspace(1, n, num=max_points // 2, dtype=np.int64) - 1
    )
    idx_tail_high = (n - 1) - tail_offsets
    idx_tail_low = tail_offsets
    idx_eer = np.array([int(np.argmin(np.abs(thrs - eer_th)))], dtype=np.int64)

    keep = np.unique(
        np.concatenate([idx_uniform, idx_tail_high, idx_tail_low, idx_eer, [0, n - 1]])
    )
    return {
        "thrs": thrs[keep].astype(np.float32),
        "fmr": fmr[keep].astype(np.float32),
        "fnmr": fnmr[keep].astype(np.float32),
    }


def verificar_equivalencia_bucle_docente(z_orl: np.ndarray, y_orl: np.ndarray) -> bool:
    """Verifica en ORL que el cálculo vectorizado coincide elemento a elemento con el bucle docente."""
    n = z_orl.shape[0]
    g_loop = np.zeros((n * n,), dtype=np.float64)
    i_loop = np.zeros((n * n,), dtype=np.float64)
    tg = 0
    ti = 0
    for i in range(n):
        for j in range(n):
            if y_orl[i] == y_orl[j]:
                g_loop[tg] = z_orl[i, j]
                tg += 1
            else:
                i_loop[ti] = z_orl[i, j]
                ti += 1
    g_loop = g_loop[:tg]
    i_loop = i_loop[:ti]

    g_vec, i_vec = genuine_impostor_scores_vectorizado(z_orl, y_orl, incluir_diagonal=True)
    return bool(np.array_equal(g_loop, g_vec) and np.array_equal(i_loop, i_vec))


def ejecutar_caso_basico(
    detector: Any,
    model: torch.nn.Module,
    device: torch.device,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Evalúa el Caso Básico (Meryl Streep 1, Meryl Streep 2, Arturo Vidal).
    Documenta y compara el flujo exacto del notebook docente (cv2.imread -> facecrop -> fx_adaface)
    y la variante con entrada RGB directa al detector MTCNN, guardando imágenes RGB limpias
    para la generación de figuras individuales.
    """
    basico_dir = DATOS_DIR / "basico"
    specs = [
        ("A1", "merylstreep1.png", "Meryl Streep (A1)", "Meryl Streep"),
        ("A2", "merylstreep2.png", "Meryl Streep (A2)", "Meryl Streep"),
        ("B1", "arturovidal.png", "Arturo Vidal (B1)", "Arturo Vidal"),
    ]

    info_imagenes: Dict[str, Any] = {}
    embs_docente: Dict[str, np.ndarray] = {}
    embs_rgb_mtcnn: Dict[str, np.ndarray] = {}
    npz_payload: Dict[str, np.ndarray] = {}

    for codigo, fname, etiqueta, identidad in specs:
        fpath = basico_dir / fname
        # 1) Flujo exacto del notebook docente: Ao = cv2.imread(path) -> facecrop(Ao) -> fx_adaface(crop)
        ao_bgr = cv2.imread(str(fpath))
        if ao_bgr is None:
            raise RuntimeError(f"No se pudo leer {fpath}")
        orig_rgb_cv = cv2.cvtColor(ao_bgr, cv2.COLOR_BGR2RGB)
        crop_bgr, bbox_doc, prob_doc, ndet_doc, raw_box_doc = facecrop_con_info(ao_bgr, detector)
        if crop_bgr is None or bbox_doc is None:
            raise RuntimeError(f"MTCNN (flujo docente) no detectó rostro en {fname}")
        crop_vis_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        emb_doc, norm_doc = fx_adaface_bgr(crop_bgr, model=model, device=device)

        # 2) Verificación pasando RGB puro a MTCNN: load_rgb(path) -> facecrop(rgb) -> fx_adaface_rgb(crop_rgb)
        ao_rgb = load_rgb(fpath)
        crop_rgb_puro, bbox_rgb, prob_rgb, ndet_rgb, raw_box_rgb = facecrop_con_info(ao_rgb, detector)
        if crop_rgb_puro is None or bbox_rgb is None:
            raise RuntimeError(f"MTCNN (flujo RGB puro) no detectó rostro en {fname}")
        emb_rgb, norm_rgb = fx_adaface_rgb(crop_rgb_puro, model=model, device=device)

        embs_docente[codigo] = emb_doc
        embs_rgb_mtcnn[codigo] = emb_rgb

        npz_payload[f"orig_{codigo.lower()}_rgb"] = orig_rgb_cv
        npz_payload[f"crop_{codigo.lower()}_rgb"] = crop_vis_rgb
        npz_payload[f"crop_{codigo.lower()}_rgb_mtcnn"] = crop_rgb_puro
        npz_payload[f"bbox_{codigo.lower()}_docente"] = np.array(bbox_doc, dtype=np.int32)
        npz_payload[f"bbox_{codigo.lower()}_rgb_mtcnn"] = np.array(bbox_rgb, dtype=np.int32)

        info_imagenes[codigo] = {
            "codigo": codigo,
            "archivo": fname,
            "identidad": identidad,
            "etiqueta": etiqueta,
            "dimensiones_original_wh": [int(orig_rgb_cv.shape[1]), int(orig_rgb_cv.shape[0])],
            "flujo_docente": {
                "num_rostros_detectados": ndet_doc,
                "prob_mtcnn": round(prob_doc, 6),
                "bbox_xyxy": bbox_doc,
                "bbox_raw_xyxy": [round(v, 3) for v in (raw_box_doc or [])],
                "crop_dimensiones_wh": [int(crop_vis_rgb.shape[1]), int(crop_vis_rgb.shape[0])],
                "adaface_norm": round(norm_doc, 6),
                "embedding_l2_norm": round(float(np.linalg.norm(emb_doc)), 6),
            },
            "flujo_rgb_mtcnn": {
                "num_rostros_detectados": ndet_rgb,
                "prob_mtcnn": round(prob_rgb, 6),
                "bbox_xyxy": bbox_rgb,
                "bbox_raw_xyxy": [round(v, 3) for v in (raw_box_rgb or [])],
                "crop_dimensiones_wh": [int(crop_rgb_puro.shape[1]), int(crop_rgb_puro.shape[0])],
                "adaface_norm": round(norm_rgb, 6),
                "embedding_l2_norm": round(float(np.linalg.norm(emb_rgb)), 6),
            },
        }

    np.savez_compressed(MODELOS_DIR / "caso_basico_crops.npz", **npz_payload)

    pares = [
        ("A1_vs_A2", "A1", "A2", "merylstreep1.png", "merylstreep2.png", True),
        ("A1_vs_B1", "A1", "B1", "merylstreep1.png", "arturovidal.png", False),
        ("A2_vs_B1", "A2", "B1", "merylstreep2.png", "arturovidal.png", False),
    ]

    comparaciones_basico: List[Dict[str, Any]] = []
    filas_csv: List[Dict[str, Any]] = []
    for par_id, c1, c2, f1, f2, gt_same in pares:
        sc_doc = float(np.dot(embs_docente[c1], embs_docente[c2].T).item())
        sc_rgb = float(np.dot(embs_rgb_mtcnn[c1], embs_rgb_mtcnn[c2].T).item())
        pred_doc = bool(sc_doc > TH_DEFAULT)
        pred_rgb = bool(sc_rgb > TH_DEFAULT)

        item = {
            "par_id": par_id,
            "par_codigos": f"{c1} vs {c2}",
            "imagen_1": f1,
            "imagen_2": f2,
            "misma_persona_gt": gt_same,
            "umbral": TH_DEFAULT,
            "score": sc_doc,
            "score_flujo_docente": sc_doc,
            "prediccion_misma_persona": pred_doc,
            "correcto": pred_doc == gt_same,
            "score_flujo_rgb_mtcnn": sc_rgb,
            "prediccion_flujo_rgb_mtcnn": pred_rgb,
            "diferencia_absoluta_bboxes_scores": abs(sc_doc - sc_rgb),
        }
        comparaciones_basico.append(item)
        filas_csv.append(
            {
                "experimento": "Caso_Basico",
                "par_id": par_id,
                "imagen_1": f1,
                "imagen_2": f2,
                "misma_persona_gt": gt_same,
                "score_coseno": f"{sc_doc:.8f}",
                "umbral": f"{TH_DEFAULT:.2f}",
                "prediccion_misma_persona": pred_doc,
                "correcto": pred_doc == gt_same,
            }
        )

    res_basico = {
        "protocolo_principal": (
            "Fidelidad exacta al notebook docente: cv2.imread(BGR) -> facecrop(MTCNN mayor área) "
            "-> fx_adaface(cvtColor BGR2RGB + resize 112x112 INTER_AREA + embed con flip horizontal); "
            "visualización guardada en RGB real (cv2.cvtColor BGR2RGB). Se documenta adicionalmente "
            "la verificación con entrada RGB directa a MTCNN."
        ),
        "threshold": TH_DEFAULT,
        "imagenes": info_imagenes,
        "comparaciones": comparaciones_basico,
        "scores_resumen": {
            "s1_meryl1_meryl2": comparaciones_basico[0]["score"],
            "s2_meryl1_arturo": comparaciones_basico[1]["score"],
            "s3_meryl2_arturo": comparaciones_basico[2]["score"],
            "s1_rgb_mtcnn": comparaciones_basico[0]["score_flujo_rgb_mtcnn"],
            "s2_rgb_mtcnn": comparaciones_basico[1]["score_flujo_rgb_mtcnn"],
            "s3_rgb_mtcnn": comparaciones_basico[2]["score_flujo_rgb_mtcnn"],
        },
        "exactitud_verificacion_pct": 100.0
        * sum(1 for c in comparaciones_basico if c["correcto"])
        / len(comparaciones_basico),
    }
    return res_basico, filas_csv


def main() -> None:
    t_inicio = time.perf_counter()
    fijar_semillas(42)
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    auditoria_path = RESULTADOS_DIR / "auditoria_datasets.json"
    if not auditoria_path.exists():
        raise FileNotFoundError(
            f"No existe {auditoria_path}. Ejecute primero preparar_datos.py."
        )
    auditoria_data = json.loads(auditoria_path.read_text(encoding="utf-8"))

    device = obtener_dispositivo()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Entorno] Dispositivo: {device} ({gpu_name}) | PyTorch {torch.__version__}")

    print("[Modelo] Inicializando MTCNN y AdaFace IR-101 (WebFace12M)...")
    t_mod = time.perf_counter()
    detector = cargar_detector_mtcnn(device=device)
    model, ckpt_path, _ = cargar_modelo_adaface(
        arch=ARCH_DEFAULT,
        dataset=DATASET_DEFAULT,
        hf_repo=HF_REPO_DEFAULT,
        device=device,
    )
    t_carga_modelo = round(time.perf_counter() - t_mod, 3)
    print(f"  -> Modelo cargado en {t_carga_modelo:.2f} s ({ckpt_path})")

    # =========================================================================
    # 1. CASO BÁSICO
    # =========================================================================
    print("[1/3] Ejecutando Caso Básico (Meryl Streep / Arturo Vidal)...")
    basic_example, csv_comparaciones = ejecutar_caso_basico(detector, model, device)
    sr = basic_example["scores_resumen"]
    print(
        f"  -> Scores docente: s1(A1,A2)={sr['s1_meryl1_meryl2']:.7f}, "
        f"s2(A1,B1)={sr['s2_meryl1_arturo']:.7f}, s3(A2,B1)={sr['s3_meryl2_arturo']:.7f}"
    )
    print(
        f"  -> Scores RGB-MTCNN: s1={sr['s1_rgb_mtcnn']:.7f}, "
        f"s2={sr['s2_rgb_mtcnn']:.7f}, s3={sr['s3_rgb_mtcnn']:.7f}"
    )

    # =========================================================================
    # 2. DATASET ORL (400 imágenes, 40 sujetos x 10 imágenes)
    # =========================================================================
    print("[2/3] Procesando dataset ORL (400 imágenes, batch_size=64)...")
    t_orl = time.perf_counter()
    orl_dir = DATOS_DIR / "ORL"
    img_names_orl = dirfiles(orl_dir, "face*.png")
    assert len(img_names_orl) == 400, f"Se esperaban 400 imágenes en ORL, hay {len(img_names_orl)}"

    x_orl, norms_orl = extraer_embeddings_directorio(
        folder=orl_dir,
        img_names=img_names_orl,
        model=model,
        device=device,
        batch_size=BATCH_SIZE,
        use_flip=USE_FLIP_DEFAULT,
        simular_bgr2rgb_docente=True,
    )
    t_emb_orl = round(time.perf_counter() - t_orl, 3)

    # Comparaciones individuales del notebook docente en ORL (sujetos 18 y 19)
    name_to_idx_orl = {fname: idx for idx, fname in enumerate(img_names_orl)}
    pares_orl_ind = [
        ("A18_vs_B18", "face_18_01.png", "face_18_02.png", True),
        ("A19_vs_B19", "face_19_01.png", "face_19_02.png", True),
        ("A18_vs_B19", "face_18_01.png", "face_19_02.png", False),
        ("A19_vs_B18", "face_19_01.png", "face_18_02.png", False),
    ]
    comparaciones_orl_ind: List[Dict[str, Any]] = []
    for par_id, f1, f2, gt_same in pares_orl_ind:
        sc = float(np.dot(x_orl[name_to_idx_orl[f1]], x_orl[name_to_idx_orl[f2]]))
        pred = bool(sc > TH_DEFAULT)
        comparaciones_orl_ind.append(
            {
                "par_id": par_id,
                "imagen_1": f1,
                "imagen_2": f2,
                "misma_persona_gt": gt_same,
                "score": sc,
                "umbral": TH_DEFAULT,
                "prediccion_misma_persona": pred,
                "correcto": pred == gt_same,
            }
        )
        csv_comparaciones.append(
            {
                "experimento": "ORL_Individual",
                "par_id": par_id,
                "imagen_1": f1,
                "imagen_2": f2,
                "misma_persona_gt": gt_same,
                "score_coseno": f"{sc:.8f}",
                "umbral": f"{TH_DEFAULT:.2f}",
                "prediccion_misma_persona": pred,
                "correcto": pred == gt_same,
            }
        )

    print(
        "  -> Comparaciones ORL (18/19): "
        + ", ".join(f"{c['par_id']}={c['score']:.7f}" for c in comparaciones_orl_ind)
    )

    # Matriz de similitud Z (400x400) y etiquetas
    z_orl = np.dot(x_orl, x_orl.T)
    y_orl = face_labels(z_orl.shape[0], 10)
    equiv_loop = verificar_equivalencia_bucle_docente(z_orl, y_orl)
    assert equiv_loop, "Fallo en verificación de equivalencia exacta con genuine_impostor_scores docente"

    g_orl_full, i_orl_full = genuine_impostor_scores_vectorizado(z_orl, y_orl, incluir_diagonal=True)
    g_orl_off, i_orl_off = genuine_impostor_scores_vectorizado(z_orl, y_orl, incluir_diagonal=False)

    stats_orl_obj, stats_orl_full = calcular_estadisticas_pyeer(g_orl_full, i_orl_full)
    _, stats_orl_offdiag = calcular_estadisticas_pyeer(g_orl_off, i_orl_off)

    # TAR y FAR al umbral fijo docente th = 0.45
    stats_orl_full["tar_at_045_pct"] = float(np.mean(g_orl_full > TH_DEFAULT) * 100.0)
    stats_orl_full["far_at_045_pct"] = float(np.mean(i_orl_full > TH_DEFAULT) * 100.0)
    stats_orl_offdiag["tar_at_045_pct"] = float(np.mean(g_orl_off > TH_DEFAULT) * 100.0)
    stats_orl_offdiag["far_at_045_pct"] = float(np.mean(i_orl_off > TH_DEFAULT) * 100.0)

    # Identificación 1:N (Rank-1) en ORL: galería yy=01 (40 sujetos), consultas yy=02..10 (360 consultas)
    gal_mask_orl = (np.arange(len(img_names_orl)) % 10) == 0
    qry_mask_orl = ~gal_mask_orl
    id1n_orl = evaluar_identificacion_1n(
        gallery_emb=x_orl[gal_mask_orl],
        gallery_labels=y_orl[gal_mask_orl],
        query_emb=x_orl[qry_mask_orl],
        query_labels=y_orl[qry_mask_orl],
        threshold_verif=TH_DEFAULT,
    )
    id1n_orl["mean_adaface_norm_gallery"] = float(np.mean(norms_orl[gal_mask_orl]))
    id1n_orl["mean_adaface_norm_queries"] = float(np.mean(norms_orl[qry_mask_orl]))

    np.savez_compressed(
        MODELOS_DIR / "embeddings_orl.npz",
        X=x_orl.astype(np.float32),
        norms=norms_orl.astype(np.float32),
        y=y_orl.astype(np.int32),
        img_names=np.array(img_names_orl),
        Z=z_orl.astype(np.float32),
        gscores=g_orl_full.astype(np.float32),
        iscores=i_orl_full.astype(np.float32),
        thrs=stats_orl_obj.thrs.astype(np.float32),
        fmr=stats_orl_obj.fmr.astype(np.float32),
        fnmr=stats_orl_obj.fnmr.astype(np.float32),
    )
    print(
        f"  -> ORL listo en {t_emb_orl:.2f} s | EER={stats_orl_full['eer_pct']:.4f}% "
        f"(th={stats_orl_full['eer_th']:.4f}) | AUC={stats_orl_full['auc']:.6f} | "
        f"d'={stats_orl_full['dprime']:.4f} | Rank-1={id1n_orl['rank1_acc']:.2f}%"
    )

    # =========================================================================
    # 3. DATASET AR-LQ (3,600 imágenes, 100 sujetos x 36 condiciones)
    # =========================================================================
    print("[3/3] Procesando dataset AR-LQ (3,600 imágenes, batch_size=64)...")
    t_arlq = time.perf_counter()
    arlq_dir = DATOS_DIR / "faces_ARLQ"
    img_names_arlq = dirfiles(arlq_dir, "face*.png")
    assert len(img_names_arlq) == 3600, f"Se esperaban 3600 imágenes en AR-LQ, hay {len(img_names_arlq)}"

    # Verificar alineamiento estricto sujeto/condición en el orden alfabético
    yy_array = np.zeros((3600,), dtype=np.int32)
    subj_str_list: List[str] = []
    for idx, fname in enumerate(img_names_arlq):
        partes = Path(fname).stem.split("_")
        subj_id = int(partes[1])
        cond_yy = int(partes[2])
        assert subj_id == (idx // 36) + 1, f"Desalineación de sujeto en {fname}"
        assert cond_yy == (idx % 36) + 1, f"Desalineación de condición yy en {fname}"
        yy_array[idx] = cond_yy
        if cond_yy == 1:
            subj_str_list.append(partes[1])

    x_arlq, norms_arlq = extraer_embeddings_directorio(
        folder=arlq_dir,
        img_names=img_names_arlq,
        model=model,
        device=device,
        batch_size=BATCH_SIZE,
        use_flip=USE_FLIP_DEFAULT,
        simular_bgr2rgb_docente=True,
    )
    t_emb_arlq = round(time.perf_counter() - t_arlq, 3)
    print(f"  -> Embeddings AR-LQ extraídos en {t_emb_arlq:.2f} s ({3600 / max(t_emb_arlq, 1e-6):.1f} img/s)")

    t_stats_arlq = time.perf_counter()
    z_arlq = np.dot(x_arlq, x_arlq.T)
    y_arlq = face_labels(z_arlq.shape[0], 36)

    g_arlq_full, i_arlq_full = genuine_impostor_scores_vectorizado(z_arlq, y_arlq, incluir_diagonal=True)
    g_arlq_off, i_arlq_off = genuine_impostor_scores_vectorizado(z_arlq, y_arlq, incluir_diagonal=False)

    print("  -> Calculando estadísticas PyEER sobre 12,960,000 pares en AR-LQ...")
    stats_arlq_obj, stats_arlq_full = calcular_estadisticas_pyeer(g_arlq_full, i_arlq_full)
    _, stats_arlq_offdiag = calcular_estadisticas_pyeer(g_arlq_off, i_arlq_off)
    t_pyeer_arlq = round(time.perf_counter() - t_stats_arlq, 3)

    stats_arlq_full["tar_at_045_pct"] = float(np.mean(g_arlq_full > TH_DEFAULT) * 100.0)
    stats_arlq_full["far_at_045_pct"] = float(np.mean(i_arlq_full > TH_DEFAULT) * 100.0)
    stats_arlq_offdiag["tar_at_045_pct"] = float(np.mean(g_arlq_off > TH_DEFAULT) * 100.0)
    stats_arlq_offdiag["far_at_045_pct"] = float(np.mean(i_arlq_off > TH_DEFAULT) * 100.0)

    # Identificación 1:N en AR-LQ: Galería Y = yy=01 (100 sujetos, frontal neutra limpia)
    gal_mask_arlq = yy_array == 1
    y_gal_arlq = x_arlq[gal_mask_arlq]
    lbl_gal_arlq = y_arlq[gal_mask_arlq]
    norms_gal_arlq = norms_arlq[gal_mask_arlq]

    # Global sobre todas las 3,500 consultas (yy=02..36)
    all_qry_mask = yy_array != 1
    id1n_arlq_global = evaluar_identificacion_1n(
        gallery_emb=y_gal_arlq,
        gallery_labels=lbl_gal_arlq,
        query_emb=x_arlq[all_qry_mask],
        query_labels=y_arlq[all_qry_mask],
        threshold_verif=TH_DEFAULT,
    )
    id1n_arlq_global["mean_adaface_norm_gallery_01"] = float(np.mean(norms_gal_arlq))
    id1n_arlq_global["std_adaface_norm_gallery_01"] = float(np.std(norms_gal_arlq))
    id1n_arlq_global["mean_adaface_norm_all_queries"] = float(np.mean(norms_arlq[all_qry_mask]))

    # Evaluación detallada por condición (Orig 02-26, B1..B5, L1..L5)
    definicion_condiciones = [
        ("Orig (02-26)", "Orig.", "Originales AR (expresión/iluminación/oclusión)", list(range(2, 27)), "120x165"),
        ("B1", "B1", "Desenfoque nivel 1 (leve)", [32], "120x165"),
        ("B2", "B2", "Desenfoque nivel 2", [33], "120x165"),
        ("B3", "B3", "Desenfoque nivel 3", [34], "120x165"),
        ("B4", "B4", "Desenfoque nivel 4", [35], "120x165"),
        ("B5", "B5", "Desenfoque nivel 5 (severo)", [36], "120x165"),
        ("L1", "L1", "Baja resolución nivel 1 (48x66)", [27], "48x66"),
        ("L2", "L2", "Baja resolución nivel 2 (24x33)", [28], "24x33"),
        ("L3", "L3", "Baja resolución nivel 3 (15x22)", [29], "15x22"),
        ("L4", "L4", "Baja resolución nivel 4 (8x11)", [30], "8x11"),
        ("L5", "L5", "Baja resolución nivel 5 (5x7)", [31], "5x7"),
    ]

    condiciones_resultados: List[Dict[str, Any]] = []
    for nombre_cond, etiq_corta, desc, yy_list, res_str in definicion_condiciones:
        mask_c = np.isin(yy_array, yy_list)
        ev_c = evaluar_identificacion_1n(
            gallery_emb=y_gal_arlq,
            gallery_labels=lbl_gal_arlq,
            query_emb=x_arlq[mask_c],
            query_labels=y_arlq[mask_c],
            threshold_verif=TH_DEFAULT,
        )
        norms_c = norms_arlq[mask_c]
        yy_txt = f"{yy_list[0]:02d}-{yy_list[-1]:02d}" if len(yy_list) > 1 else f"{yy_list[0]:02d}"
        registro_cond = {
            "condicion": nombre_cond,
            "etiqueta_corta": etiq_corta,
            "descripcion": desc,
            "yy_indices": yy_txt,
            "n_queries": ev_c["n_queries"],
            "resolucion": res_str,
            "mean_score_vs_01": round(ev_c["mean_score_vs_01"], 6),
            "std_score_vs_01": round(ev_c["std_score_vs_01"], 6),
            "min_score_vs_01": round(ev_c["min_score_vs_01"], 6),
            "max_score_vs_01": round(ev_c["max_score_vs_01"], 6),
            "rank1_hits": ev_c["rank1_hits"],
            "rank1_acc": round(ev_c["rank1_acc"], 4),
            "rank5_hits": ev_c["rank5_hits"],
            "rank5_acc": round(ev_c["rank5_acc"], 4),
            "tar_at_045": round(ev_c["tar_at_045"], 4),
            "mean_adaface_norm": round(float(np.mean(norms_c)), 6),
            "std_adaface_norm": round(float(np.std(norms_c)), 6),
        }
        condiciones_resultados.append(registro_cond)
        print(
            f"    * {nombre_cond:13s} ({res_str:7s}, n={ev_c['n_queries']:4d}): "
            f"score_vs_01={ev_c['mean_score_vs_01']:.4f} | Rank-1={ev_c['rank1_acc']:6.2f}% | "
            f"TAR@0.45={ev_c['tar_at_045']:6.2f}% | ||z||={float(np.mean(norms_c)):.2f}"
        )

    curvas_arlq = submuestrear_curvas_fiel(
        thrs=stats_arlq_obj.thrs,
        fmr=stats_arlq_obj.fmr,
        fnmr=stats_arlq_obj.fnmr,
        eer_th=stats_arlq_full["eer_th"],
        max_points=25000,
    )

    np.savez_compressed(
        MODELOS_DIR / "embeddings_arlq.npz",
        X=x_arlq.astype(np.float32),
        norms=norms_arlq.astype(np.float32),
        y=y_arlq.astype(np.int32),
        yy=yy_array.astype(np.int32),
        img_names=np.array(img_names_arlq),
        gscores=g_arlq_full.astype(np.float32),
        thrs=curvas_arlq["thrs"],
        fmr=curvas_arlq["fmr"],
        fnmr=curvas_arlq["fnmr"],
    )

    # =========================================================================
    # GUARDAR CSVs Y JSON MAESTRO DE MÉTRICAS
    # =========================================================================
    csv_cond_path = RESULTADOS_DIR / "condiciones_arlq.csv"
    campos_cond = [
        "condicion",
        "etiqueta_corta",
        "descripcion",
        "yy_indices",
        "n_queries",
        "resolucion",
        "mean_score_vs_01",
        "std_score_vs_01",
        "rank1_hits",
        "rank1_acc",
        "rank5_acc",
        "tar_at_045",
        "mean_adaface_norm",
        "std_adaface_norm",
    ]
    with open(csv_cond_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=campos_cond)
        writer.writeheader()
        for row in condiciones_resultados:
            writer.writerow({k: row[k] for k in campos_cond})

    csv_ind_path = RESULTADOS_DIR / "comparaciones_individuales.csv"
    campos_ind = [
        "experimento",
        "par_id",
        "imagen_1",
        "imagen_2",
        "misma_persona_gt",
        "score_coseno",
        "umbral",
        "prediccion_misma_persona",
        "correcto",
    ]
    with open(csv_ind_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=campos_ind)
        writer.writeheader()
        writer.writerows(csv_comparaciones)

    t_total = round(time.perf_counter() - t_inicio, 3)

    metricas_maestras: Dict[str, Any] = {
        "entorno": {
            "fecha_ejecucion": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sistema_operativo": platform.platform(),
            "python_version": sys.version.split()[0],
            "pytorch_version": torch.__version__,
            "cuda_disponible": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_nombre": gpu_name,
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "huggingface_hub_version": huggingface_hub.__version__,
            "net_py_bytes": (BASE_DIR / "proceso" / "python" / "net.py").stat().st_size,
            "adaface_arch": ARCH_DEFAULT,
            "adaface_dataset": DATASET_DEFAULT,
            "adaface_hf_repo": HF_REPO_DEFAULT,
            "adaface_ckpt_bytes": os.path.getsize(ckpt_path),
            "use_flip": USE_FLIP_DEFAULT,
            "batch_size": BATCH_SIZE,
            "umbral_referencia": TH_DEFAULT,
            "tiempos_seg": {
                "carga_modelos": t_carga_modelo,
                "embeddings_orl": t_emb_orl,
                "embeddings_arlq": t_emb_arlq,
                "pyeer_arlq": t_pyeer_arlq,
                "total": t_total,
            },
        },
        "auditoria": auditoria_data,
        "basic_example": basic_example,
        "orl": {
            "n_imagenes": 400,
            "n_sujetos": 40,
            "imagenes_por_sujeto": 10,
            "resolucion_original": "80x80",
            "embedding_shape": list(x_orl.shape),
            "embedding_l2_norm_min": float(np.min(np.linalg.norm(x_orl, axis=1))),
            "embedding_l2_norm_max": float(np.max(np.linalg.norm(x_orl, axis=1))),
            "adaface_norm_mean": float(np.mean(norms_orl)),
            "adaface_norm_std": float(np.std(norms_orl)),
            "adaface_norm_min": float(np.min(norms_orl)),
            "adaface_norm_max": float(np.max(norms_orl)),
            "equivalencia_exacta_bucle_docente": equiv_loop,
            "comparaciones_individuales": comparaciones_orl_ind,
            "verificacion_1a1": stats_orl_full,
            "verificacion_1a1_sin_diagonal": stats_orl_offdiag,
            "identificacion_1aN": id1n_orl,
        },
        "arlq": {
            "n_imagenes": 3600,
            "n_sujetos": 100,
            "imagenes_por_sujeto": 36,
            "embedding_shape": list(x_arlq.shape),
            "embedding_l2_norm_min": float(np.min(np.linalg.norm(x_arlq, axis=1))),
            "embedding_l2_norm_max": float(np.max(np.linalg.norm(x_arlq, axis=1))),
            "adaface_norm_mean": float(np.mean(norms_arlq)),
            "adaface_norm_std": float(np.std(norms_arlq)),
            "adaface_norm_min": float(np.min(norms_arlq)),
            "adaface_norm_max": float(np.max(norms_arlq)),
            "galeria_yy01_norm_mean": float(np.mean(norms_gal_arlq)),
            "galeria_yy01_norm_std": float(np.std(norms_gal_arlq)),
            "verificacion_1a1": stats_arlq_full,
            "verificacion_1a1_sin_diagonal": stats_arlq_offdiag,
            "identificacion_1aN_global": id1n_arlq_global,
            "condiciones": condiciones_resultados,
        },
        "condiciones": condiciones_resultados,
    }

    metricas_path = RESULTADOS_DIR / "metricas.json"
    metricas_path.write_text(
        json.dumps(metricas_maestras, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"\n[OK] Experimentos finalizados en {t_total:.2f} s.\n"
        f"  - AR-LQ EER={stats_arlq_full['eer_pct']:.4f}% (th={stats_arlq_full['eer_th']:.4f}) | "
        f"AUC={stats_arlq_full['auc']:.6f} | d'={stats_arlq_full['dprime']:.4f} | "
        f"Rank-1 global={id1n_arlq_global['rank1_acc']:.2f}%\n"
        f"  - JSON maestro: {metricas_path}"
    )


if __name__ == "__main__":
    main()
