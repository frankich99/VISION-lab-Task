# -*- coding: utf-8 -*-
"""
adaface_utils.py
----------------
Utilidades modulares y deterministas para detección facial con MTCNN
(facenet-pytorch), extracción de descriptores profundos L2-normalizados (512-D)
y normas de calidad mediante AdaFace (IR-101 entrenado en WebFace12M), así como
cálculo vectorizado de matrices de similitud coseno, estadísticas biométricas
1:1 (PyEER) e identificación en galería abierta/cerrada 1:N (Rank-1).

Replica con fidelidad matemática exacta el pipeline de referencia:
MATERIAL-DE-DESARROLLO/FaceRecognition_AdaFace.ipynb
"""

from __future__ import annotations

import fnmatch
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as Fnn
from facenet_pytorch import MTCNN
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

# Compatibilidad con Python 3.12+ / setuptools >= 82 donde pkg_resources fue removido,
# requerido únicamente por pyeer.report al importar pyeer.eer_info.
try:
    import pkg_resources  # type: ignore  # noqa: F401
except ModuleNotFoundError:
    import importlib.metadata as _im
    import types as _types

    class _PkgDist:
        def __init__(self, pkg_name: str) -> None:
            try:
                self.version = _im.version(pkg_name)
            except Exception:
                self.version = "0.5.6"

    _shim = _types.ModuleType("pkg_resources")
    _shim.require = lambda pkg_name: [_PkgDist(pkg_name)]  # type: ignore[attr-defined]
    sys.modules["pkg_resources"] = _shim

from pyeer.eer_info import get_eer_stats
from pyeer.eer_stats import get_fmr_op

# Asegurar que net.py en el mismo directorio sea importable
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import net  # noqa: E402


# Constantes del modelo docente
ARCH_DEFAULT = "ir_101"
DATASET_DEFAULT = "webface12m"
HF_REPO_DEFAULT = "VishalMishraTss/AdaFace"
MIN_DET_PROB = 0.90
MIN_BOX_SIZE = 32
USE_FLIP_DEFAULT = True

# Plantilla estándar ArcFace/AdaFace 112x112 de 5 puntos faciales
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def fijar_semillas(seed: int = 42) -> None:
    """Fija todas las semillas aleatorias para garantizar reproducibilidad total."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def obtener_dispositivo() -> torch.device:
    """Devuelve cuda:0 si hay GPU disponible, o cpu en caso contrario."""
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def cargar_detector_mtcnn(device: Optional[torch.device] = None) -> MTCNN:
    """Inicializa el detector MTCNN con los mismos hiperparámetros del notebook docente."""
    if device is None:
        device = obtener_dispositivo()
    return MTCNN(keep_all=True, device=device)


def cargar_modelo_adaface(
    arch: str = ARCH_DEFAULT,
    dataset: str = DATASET_DEFAULT,
    hf_repo: str = HF_REPO_DEFAULT,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, str, torch.device]:
    """
    Descarga (o recupera de caché local de Hugging Face) el checkpoint de AdaFace
    IR-101 entrenado sobre WebFace12M, limpia el prefijo 'model.' de PyTorch Lightning
    y retorna (modelo_eval, ruta_ckpt, device).
    """
    if device is None:
        device = obtener_dispositivo()
    ckpt_name = f"adaface_{arch.replace('_', '')}_{dataset}.ckpt"
    ckpt_path = hf_hub_download(repo_id=hf_repo, filename=ckpt_name)

    model = net.build_model(arch)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
    model_sd = {k[6:]: v for k, v in sd.items() if k.startswith("model.")}
    model.load_state_dict(model_sd, strict=True)
    model.eval().to(device)
    return model, str(ckpt_path), device


def load_rgb(path: str | Path) -> np.ndarray:
    """Lee una imagen respetando orientación EXIF y devuelve un arreglo uint8 RGB (H, W, 3)."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def to_input(aligned_batch: List[np.ndarray]) -> torch.Tensor:
    """
    Convierte una lista de recortes 112x112 uint8 RGB al tensor de entrada de AdaFace:
    orden de canales BGR, rango normalizado [-1, 1], formato NCHW float32.
    """
    arr = np.stack(aligned_batch).astype(np.float32)[:, :, :, ::-1]  # RGB -> BGR
    arr = ((arr / 255.0) - 0.5) / 0.5
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))


@torch.no_grad()
def embed(
    aligned_batch: List[np.ndarray],
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int = 64,
    use_flip: bool = USE_FLIP_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extrae descriptores L2-normalizados [N, 512] y normas pre-normalizadas [N]
    (proxy de calidad de imagen de AdaFace) usando test-time horizontal flip.
    """
    feats: List[np.ndarray] = []
    norms: List[np.ndarray] = []
    for i in range(0, len(aligned_batch), batch_size):
        x = to_input(aligned_batch[i : i + batch_size]).to(device)
        f, n = model(x)
        if use_flip:
            f_flip, _ = model(torch.flip(x, dims=[3]))
            f = f + f_flip
        f = Fnn.normalize(f, dim=1)
        feats.append(f.float().cpu().numpy())
        norms.append(n.squeeze(1).float().cpu().numpy())
    if not feats:
        return np.zeros((0, 512), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.concatenate(feats, axis=0), np.concatenate(norms, axis=0)


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Transformación de similitud por mínimos cuadrados src -> dst (Umeyama, 1991). Retorna matriz 2x3."""
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    mu_s, mu_d = src_f.mean(0), dst_f.mean(0)
    sc, dc = src_f - mu_s, dst_f - mu_d
    u_mat, d_vec, vt_mat = np.linalg.svd(dc.T @ sc / len(src_f))
    s_mat = np.eye(2)
    if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0:
        s_mat[1, 1] = -1
    r_mat = u_mat @ s_mat @ vt_mat
    scale = (d_vec * np.diag(s_mat)).sum() / ((sc**2).sum() / len(src_f))
    m_mat = np.zeros((2, 3), dtype=np.float64)
    m_mat[:, :2] = scale * r_mat
    m_mat[:, 2] = mu_d - scale * r_mat @ mu_s
    return m_mat


def align_face(rgb: np.ndarray, landmarks5: np.ndarray) -> np.ndarray:
    """Alinea un rostro hacia la plantilla canónica 112x112 usando sus 5 puntos clave."""
    m_mat = umeyama(np.asarray(landmarks5, dtype=np.float64), ARCFACE_TEMPLATE)
    return cv2.warpAffine(rgb, m_mat, (112, 112), borderValue=0.0)


def facecrop_con_info(
    img_arr: np.ndarray,
    detector: MTCNN,
    margin: float = 0.0,
) -> Tuple[Optional[np.ndarray], Optional[List[int]], float, int, Optional[List[float]]]:
    """
    Replica exacta de facecrop(Ao, margin=0.0) del notebook docente, devolviendo además
    metadatos completos de detección:
      (recorte, bbox_entera_xyxy, prob_mayor_area, total_rostros_detectados, bbox_float_raw)
    """
    boxes, probs = detector.detect(Image.fromarray(img_arr))
    if boxes is None or len(boxes) == 0:
        return None, None, 0.0, 0, None

    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    idx = int(np.argmax(areas))
    raw_box = [float(v) for v in boxes[idx]]
    x1, y1, x2, y2 = raw_box
    prob = float(probs[idx]) if probs is not None and probs[idx] is not None else 0.0

    if margin:
        dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
        x1, y1, x2, y2 = x1 - dx, y1 - dy, x2 + dx, y2 + dy

    h, w = img_arr.shape[:2]
    ix1, ix2 = int(max(0, round(x1))), int(min(w, round(x2)))
    iy1, iy2 = int(max(0, round(y1))), int(min(h, round(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return None, None, prob, len(boxes), raw_box

    return img_arr[iy1:iy2, ix1:ix2, :], [ix1, iy1, ix2, iy2], prob, int(len(boxes)), raw_box


def fx_adaface_bgr(
    crop_bgr: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    use_flip: bool = USE_FLIP_DEFAULT,
) -> Tuple[np.ndarray, float]:
    """
    Replica exacta de fx_adaface(A) del notebook docente:
    recibe A en BGR -> convierte a RGB -> cv2.resize(..., (112, 112), INTER_AREA) -> embed([crop]).
    Devuelve (embedding [1, 512], norma_calidad float).
    """
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop_112 = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA)
    emb, norms = embed([crop_112], model=model, device=device, batch_size=1, use_flip=use_flip)
    return emb, float(norms[0])


def fx_adaface_rgb(
    crop_rgb: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    use_flip: bool = USE_FLIP_DEFAULT,
) -> Tuple[np.ndarray, float]:
    """Extrae embedding AdaFace a partir de un recorte ya en formato RGB uint8."""
    crop_112 = cv2.resize(crop_rgb, (112, 112), interpolation=cv2.INTER_AREA)
    emb, norms = embed([crop_112], model=model, device=device, batch_size=1, use_flip=use_flip)
    return emb, float(norms[0])


def dirfiles(img_path: str | Path, img_ext: str = "face*.png") -> List[str]:
    """Lista ordenada alfabéticamente de archivos que cumplen el patrón img_ext."""
    return fnmatch.filter(sorted(os.listdir(img_path)), img_ext)


def extraer_embeddings_directorio(
    folder: str | Path,
    img_names: List[str],
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int = 64,
    use_flip: bool = USE_FLIP_DEFAULT,
    simular_bgr2rgb_docente: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Procesa por lotes una lista de imágenes en folder y devuelve (X [N, 512], norms [N]).
    Nota matemática: En imágenes en escala de grises (ORL y AR-LQ), R=G=B, por lo que
    cv2.cvtColor(rgb, COLOR_BGR2RGB) es exactamente la identidad. Mantener
    simular_bgr2rgb_docente=True garantiza equivalencia bit a bit con image2embedding()
    del notebook docente incluso si alguna imagen tuviera ligeras diferencias cromáticas.
    """
    folder_path = Path(folder)
    crops_112: List[np.ndarray] = []
    for fname in img_names:
        rgb = load_rgb(folder_path / fname)
        if simular_bgr2rgb_docente:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        crop = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA)
        crops_112.append(crop)

    return embed(
        aligned_batch=crops_112,
        model=model,
        device=device,
        batch_size=batch_size,
        use_flip=use_flip,
    )


def face_labels(n_samples: int, m_per_subject: int) -> np.ndarray:
    """Etiquetas ground-truth enteras: m imágenes consecutivas por sujeto (0 .. N/m - 1)."""
    return (np.arange(n_samples, dtype=np.int32) // m_per_subject).astype(np.int32)


def genuine_impostor_scores_vectorizado(
    z_mat: np.ndarray,
    y: np.ndarray,
    incluir_diagonal: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Versión 100% vectorizada de genuine_impostor_scores(Z, y).
    Cuando incluir_diagonal=True, produce exactamente los mismos arreglos y en el mismo
    orden fila-mayor que el doble bucle anidado del notebook docente.
    Cuando incluir_diagonal=False, excluye las autocomparaciones triviales (i == j).
    """
    same_subject = y[:, None] == y[None, :]
    if incluir_diagonal:
        gscores = z_mat[same_subject]
        iscores = z_mat[~same_subject]
    else:
        off_diag = ~np.eye(z_mat.shape[0], dtype=bool)
        gscores = z_mat[same_subject & off_diag]
        iscores = z_mat[(~same_subject) & off_diag]
    return np.asarray(gscores, dtype=np.float64), np.asarray(iscores, dtype=np.float64)


def calcular_estadisticas_pyeer(
    gscores: np.ndarray,
    iscores: np.ndarray,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Ejecuta pyeer.eer_info.get_eer_stats(gscores, iscores) y empaqueta todos los
    indicadores biométricos escalares en un diccionario serializable a JSON, incluyendo
    FMR10000 (FNMR cuando FMR = 10^-4).
    """
    stats = get_eer_stats(gscores, iscores)
    ind_10000, fmr10000 = get_fmr_op(stats.fmr, stats.fnmr, 0.0001)
    fmr10000_th = float(stats.thrs[ind_10000])

    resumen = {
        "n_genuine": int(len(gscores)),
        "n_impostor": int(len(iscores)),
        "gmean": float(stats.gmean),
        "gstd": float(stats.gstd),
        "gmin": float(np.min(gscores)),
        "gmax": float(np.max(gscores)),
        "imean": float(stats.imean),
        "istd": float(stats.istd),
        "imin": float(np.min(iscores)),
        "imax": float(np.max(iscores)),
        "dprime": float(stats.decidability),
        "decidability": float(stats.decidability),
        "auc": float(stats.auc),
        "eer": float(stats.eer),
        "eer_pct": float(stats.eer * 100.0),
        "eer_low": float(stats.eer_low),
        "eer_high": float(stats.eer_high),
        "eer_th": float(stats.eer_th),
        "fmr10": float(stats.fmr10),
        "fmr10_th": float(stats.fmr10_th),
        "fmr20": float(stats.fmr20),
        "fmr20_th": float(stats.fmr20_th),
        "fmr100": float(stats.fmr100),
        "fmr100_pct": float(stats.fmr100 * 100.0),
        "fmr100_th": float(stats.fmr100_th),
        "fmr1000": float(stats.fmr1000),
        "fmr1000_pct": float(stats.fmr1000 * 100.0),
        "fmr1000_th": float(stats.fmr1000_th),
        "fmr10000": float(fmr10000),
        "fmr10000_pct": float(fmr10000 * 100.0),
        "fmr10000_th": fmr10000_th,
        "zerofmr": float(stats.fmr0),
        "zerofmr_pct": float(stats.fmr0 * 100.0),
        "zerofmr_th": float(stats.fmr0_th),
        "zerofnmr": float(stats.fnmr0),
        "zerofnmr_pct": float(stats.fnmr0 * 100.0),
        "zerofnmr_th": float(stats.fnmr0_th),
        "j_index": float(stats.j_index),
        "j_index_th": float(stats.j_index_th),
        "mccoef": float(stats.mccoef),
        "mccoef_th": float(stats.mccoef_th),
    }
    return stats, resumen


def evaluar_identificacion_1n(
    gallery_emb: np.ndarray,
    gallery_labels: np.ndarray,
    query_emb: np.ndarray,
    query_labels: np.ndarray,
    threshold_verif: float = 0.45,
) -> Dict[str, Any]:
    """
    Evalúa identificación 1:N en galería cerrada (s = Y @ x^T, diapositivas 24-29 de Mery)
    y tasa de aceptación verdadera (TAR) frente al rostro enrolado del mismo sujeto al
    umbral threshold_verif (por defecto th = 0.45).
    """
    # Matriz de similitudes [N_queries, N_gallery] = X_query @ Y_gallery.T
    sim_qg = query_emb @ gallery_emb.T
    top1_idx = np.argmax(sim_qg, axis=1)
    pred_labels = gallery_labels[top1_idx]
    aciertos_rank1 = int(np.sum(pred_labels == query_labels))
    n_queries = int(len(query_labels))
    rank1_acc = (aciertos_rank1 / n_queries * 100.0) if n_queries > 0 else 0.0

    # Top-5 accuracy si la galería tiene al menos 5 sujetos
    k_top = min(5, gallery_emb.shape[0])
    topk_idx = np.argsort(-sim_qg, axis=1)[:, :k_top]
    topk_labels = gallery_labels[topk_idx]
    aciertos_rank5 = int(np.sum(np.any(topk_labels == query_labels[:, None], axis=1)))
    rank5_acc = (aciertos_rank5 / n_queries * 100.0) if n_queries > 0 else 0.0

    # Score genuino directo contra la plantilla enrolada del propio sujeto en la galería
    label_to_gal_col = {int(lbl): idx for idx, lbl in enumerate(gallery_labels)}
    true_gal_cols = np.array([label_to_gal_col[int(lbl)] for lbl in query_labels], dtype=np.int32)
    scores_vs_enrolled = sim_qg[np.arange(n_queries), true_gal_cols]
    tar_at_th = float(np.mean(scores_vs_enrolled > threshold_verif) * 100.0) if n_queries > 0 else 0.0

    return {
        "n_gallery": int(gallery_emb.shape[0]),
        "n_queries": n_queries,
        "rank1_hits": aciertos_rank1,
        "rank1_acc": float(rank1_acc),
        "rank5_hits": aciertos_rank5,
        "rank5_acc": float(rank5_acc),
        "mean_score_vs_01": float(np.mean(scores_vs_enrolled)),
        "std_score_vs_01": float(np.std(scores_vs_enrolled)),
        "min_score_vs_01": float(np.min(scores_vs_enrolled)),
        "max_score_vs_01": float(np.max(scores_vs_enrolled)),
        "threshold_verif": float(threshold_verif),
        "tar_at_045": tar_at_th,
    }
