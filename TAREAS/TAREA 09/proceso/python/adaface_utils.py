# -*- coding: utf-8 -*-
"""
adaface_utils.py
----------------
Utilidades modulares y deterministas para detección facial con MTCNN
(`facenet-pytorch`) y extracción de descriptores profundos L2-normalizados
de 512 dimensiones mediante AdaFace (`ir_101 / webface12m`).

Reutiliza y extiende el pipeline canónico del curso (`TAREA 08` /
`FaceRecognition_AdaFace.ipynb`) para la Práctica 10: Búsqueda de una cara
(`loreto.zip`: enrolamiento + galería multifacial).
"""

from __future__ import annotations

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

# Asegurar que net.py en el mismo directorio sea importable
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import net  # noqa: E402


ARCH_DEFAULT = "ir_101"
DATASET_DEFAULT = "webface12m"
HF_REPO_DEFAULT = "VishalMishraTss/AdaFace"
MIN_DET_PROB = 0.90
MIN_BOX_SIZE = 24
USE_FLIP_DEFAULT = True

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
    """Fija todas las semillas aleatorias para garantizar reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def obtener_dispositivo() -> torch.device:
    """Devuelve cuda:0 si hay GPU CUDA disponible, o cpu en caso contrario."""
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def cargar_detector_mtcnn(
    device: Optional[torch.device] = None,
    min_face_size: int = 20,
) -> MTCNN:
    """Inicializa el detector MTCNN con soporte multifacial (`keep_all=True`)."""
    if device is None:
        device = obtener_dispositivo()
    return MTCNN(keep_all=True, min_face_size=min_face_size, device=device)


def cargar_modelo_adaface(
    arch: str = ARCH_DEFAULT,
    dataset: str = DATASET_DEFAULT,
    hf_repo: str = HF_REPO_DEFAULT,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, str, torch.device]:
    """
    Carga el checkpoint de AdaFace IR-101 (WebFace12M) desde caché local de
    Hugging Face o descarga automática, limpia el prefijo `model.` de PyTorch
    Lightning y devuelve `(model_eval, ckpt_path, device)`.
    """
    if device is None:
        device = obtener_dispositivo()
    ckpt_name = f"adaface_{arch.replace('_', '')}_{dataset}.ckpt"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    ckpt_path = hf_hub_download(repo_id=hf_repo, filename=ckpt_name)

    model = net.build_model(arch)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
    model_sd = {k[6:]: v for k, v in sd.items() if k.startswith("model.")}
    model.load_state_dict(model_sd, strict=True)
    model.eval().to(device)
    return model, str(ckpt_path), device


def load_rgb(path: str | Path) -> np.ndarray:
    """Lee una imagen respetando orientación EXIF y devuelve uint8 RGB (H, W, 3)."""
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(img, dtype=np.uint8)


def to_input(aligned_batch: List[np.ndarray]) -> torch.Tensor:
    """
    Convierte recortes RGB uint8 112x112 al tensor de entrada esperado por AdaFace:
    canales BGR, rango normalizado [-1, 1], formato NCHW float32.
    """
    arr = np.stack(aligned_batch).astype(np.float32)[:, :, :, ::-1]  # RGB -> BGR
    arr = ((arr / 255.0) - 0.5) / 0.5
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))


@torch.no_grad()
def embed(
    aligned_batch: List[np.ndarray],
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int = 32,
    use_flip: bool = USE_FLIP_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extrae descriptores L2-normalizados `[N, 512]` y normas de calidad `[N]`
    (`||f||_2` previa a normalización) usando horizontal flip en inferencia.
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
    """Transformación de similitud 2x3 por mínimos cuadrados (Umeyama, 1991)."""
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
    """Alinea un rostro hacia la plantilla canónica ArcFace/AdaFace 112x112."""
    m_mat = umeyama(np.asarray(landmarks5, dtype=np.float64), ARCFACE_TEMPLATE)
    return cv2.warpAffine(rgb, m_mat, (112, 112), borderValue=0.0)


def detectar_rostros_rgb(
    img_rgb: np.ndarray,
    detector: MTCNN,
    min_prob: float = MIN_DET_PROB,
    min_box_size: int = MIN_BOX_SIZE,
) -> List[Dict[str, Any]]:
    """
    Detecta todos los rostros válidos en `img_rgb` ordenados de izquierda a derecha
    (`x1` ascendente, luego `y1`) para indexación determinista de `BB`.
    """
    h, w = img_rgb.shape[:2]
    boxes, probs, landmarks = detector.detect(Image.fromarray(img_rgb), landmarks=True)
    if boxes is None or len(boxes) == 0:
        return []

    rostros: List[Dict[str, Any]] = []
    for box, prob, lmk in zip(boxes, probs, landmarks):
        if prob is None or float(prob) < min_prob:
            continue
        x1 = int(max(0, round(float(box[0]))))
        y1 = int(max(0, round(float(box[1]))))
        x2 = int(min(w, round(float(box[2]))))
        y2 = int(min(h, round(float(box[3]))))
        bw, bh = x2 - x1, y2 - y1
        if bw < min_box_size or bh < min_box_size:
            continue
        crop = img_rgb[y1:y2, x1:x2, :].copy()
        aligned = align_face(img_rgb, lmk)
        rostros.append(
            {
                "bbox": [x1, y1, x2, y2],
                "bbox_float": [float(v) for v in box],
                "width": bw,
                "height": bh,
                "area": bw * bh,
                "prob": float(prob),
                "landmarks": lmk.astype(np.float32),
                "crop_rgb": crop,
                "aligned_112": aligned,
            }
        )

    rostros.sort(key=lambda r: (r["bbox"][0], r["bbox"][1]))
    return rostros


def facecrop_principal(
    img_rgb: np.ndarray,
    detector: MTCNN,
    margin: float = 0.0,
) -> Dict[str, Any]:
    """Detecta y recorta el rostro de mayor área en `img_rgb` (foto de enrolamiento)."""
    h, w = img_rgb.shape[:2]
    boxes, probs, landmarks = detector.detect(Image.fromarray(img_rgb), landmarks=True)
    if boxes is None or len(boxes) == 0:
        raise RuntimeError("MTCNN no detectó ningún rostro en la imagen de enrolamiento.")

    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    idx = int(np.argmax(areas))
    x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
    prob = float(probs[idx]) if probs is not None and probs[idx] is not None else 0.0
    lmk = landmarks[idx].astype(np.float32)

    if margin:
        dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
        x1, y1, x2, y2 = x1 - dx, y1 - dy, x2 + dx, y2 + dy

    ix1, ix2 = int(max(0, round(x1))), int(min(w, round(x2)))
    iy1, iy2 = int(max(0, round(y1))), int(min(h, round(y2)))
    crop = img_rgb[iy1:iy2, ix1:ix2, :].copy()

    return {
        "bbox": [ix1, iy1, ix2, iy2],
        "bbox_float": [float(v) for v in boxes[idx]],
        "width": ix2 - ix1,
        "height": iy2 - iy1,
        "prob": prob,
        "total_detected": int(len(boxes)),
        "landmarks": lmk,
        "crop_rgb": crop,
        "aligned_112": align_face(img_rgb, lmk),
    }


def fx_adaface_rgb(
    crop_rgb: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    use_flip: bool = USE_FLIP_DEFAULT,
) -> Tuple[np.ndarray, float]:
    """Extrae embedding AdaFace `[1, 512]` y norma de calidad desde un recorte RGB."""
    crop_112 = cv2.resize(crop_rgb, (112, 112), interpolation=cv2.INTER_AREA)
    emb, norms = embed([crop_112], model=model, device=device, batch_size=1, use_flip=use_flip)
    return emb, float(norms[0])
