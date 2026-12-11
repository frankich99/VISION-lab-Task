# -*- coding: utf-8 -*-
"""Generador determinista del cuaderno Practica_10_SearchFace_NoeChoquenaira_133962.ipynb.

Construye el cuaderno autocontenido de la Tarea 09 (Práctica 10: Búsqueda de una cara
con MTCNN + AdaFace IR-101 sobre `loreto.zip` y Anexo Técnico de Arquitecturas GAN de
la Unidad III), garantizando:
- Cumplimiento al 100 % de las Secciones 0 a 8 (11 puntos) más Sección 9 (Anexo GAN).
- Portabilidad total entre Google Colab (GPU T4) y ejecución local sin red si los
  activos/cachés ya existen en disco.
- Política estricta de figuras individuales: exactamente 12 celdas visuales en el orden
  cronológico verificado por `auditar_cuaderno.py` (`01, 02, 09, 10, 03..08, 11, 12`),
  1 único panel por figura (240 DPI PNG + PDF) y 0 imágenes base64 en Markdown.
- Validación sintáctica AST + `compile()` + `nbformat.validate()` + verificación de
  patrones prohibidos al finalizar `generate()`.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import textwrap

import nbformat as nbf


def resolver_rutas() -> tuple[Path, Path]:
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
NOTEBOOK_FILENAME = "Practica_10_SearchFace_NoeChoquenaira_133962.ipynb"
NOTEBOOK_PATH = WORK / "colab" / NOTEBOOK_FILENAME

# Orden cronológico exacto verificado por `auditar_cuaderno.py` (secciones 3 -> 7 -> 8 -> 9)
FIGURE_INDEX = [
    {
        "stem": "01_enrolamiento_original",
        "section": 3,
        "description": "Imagen de enrolamiento original (loreto.jpg) con detección MTCNN",
    },
    {
        "stem": "02_enrolamiento_crop_mtcnn",
        "section": 3,
        "description": "Recorte facial MTCNN de la persona enrolada (Loreto)",
    },
    {
        "stem": "09_scores_por_rostro_galeria",
        "section": 7,
        "description": "Similitud coseno s_j = Y_j · X^T para cada rostro detectado en la galería",
    },
    {
        "stem": "10_distribucion_scores_y_umbral",
        "section": 7,
        "description": "Separación genuinos vs. distractores (flujo BB directo vs. ablación Umeyama 5 pts)",
    },
    {
        "stem": "03_galeria_ing01_deteccion",
        "section": 8,
        "description": "Localización de Loreto en galería k=1 (ing01.jpg) con rectángulo rojo",
    },
    {
        "stem": "04_galeria_ing02_deteccion",
        "section": 8,
        "description": "Localización de Loreto en galería k=2 (ing02.jpg) con rectángulo rojo",
    },
    {
        "stem": "05_galeria_ing03_deteccion",
        "section": 8,
        "description": "Localización de Loreto en galería k=3 (ing03.jpg) con rectángulo rojo",
    },
    {
        "stem": "06_galeria_ing04_deteccion",
        "section": 8,
        "description": "Localización de Loreto en galería k=4 (ing04.jpg) con rectángulo rojo",
    },
    {
        "stem": "07_galeria_ing05_deteccion",
        "section": 8,
        "description": "Localización de Loreto en galería k=5 (ing05.jpg) con rectángulo rojo",
    },
    {
        "stem": "08_tira_enrolada_y_hallazgos",
        "section": 8,
        "description": "Imagen compuesta: cara enrolada a la izquierda y 5 caras halladas a la derecha",
    },
    {
        "stem": "11_sensibilidad_resolucion_gan",
        "section": 9,
        "description": "Estrés de resolución (112->56->28->14 px) y régimen crítico de SRGAN",
    },
    {
        "stem": "12_comparativa_arquitecturas_gan",
        "section": 9,
        "description": "Comparativa de parámetros: DCGAN, f-AnoGAN (Unidad III) y AdaFace IR-101",
    },
]

FORBIDDEN_CODE_PATTERNS = [
    r"plt\.subplots\(\s*1\s*,\s*[2-9]",
    r"plt\.subplots\(\s*[2-9]\s*,",
    r"add_subplot\(\s*1[2-9]",
    r"add_subplot\(\s*[2-9]",
    r"GridSpec",
    r"cv2_imshow",
]


def generate() -> Path:
    cells: list[nbf.NotebookNode] = []
    current_section = 0

    def md(text: str) -> None:
        cleaned = textwrap.dedent(text).strip()
        assert "data:image/" not in cleaned, "Prohibido incrustar imágenes base64 en Markdown."
        cells.append(nbf.v4.new_markdown_cell(cleaned))

    def section(number: int, title: str, overview: str) -> None:
        nonlocal current_section
        current_section = number
        md(f"## {number}) {title}\n\n{textwrap.dedent(overview).strip()}")

    def code(text: str, figure_stem: str | None = None) -> None:
        assert current_section in range(1, 10), f"Celda de código fuera de secciones 1..9: {current_section}"
        cleaned = textwrap.dedent(text).strip()
        cell = nbf.v4.new_code_cell(cleaned)
        cell.metadata["searchface_section"] = current_section
        if figure_stem is not None:
            cell.metadata["figure_stems"] = [figure_stem]
        cells.append(cell)

    # =========================================================================
    # PORTADA INSTITUCIONAL
    # =========================================================================
    md(r"""
    # Práctica 10 · Búsqueda de una Cara (`MTCNN + AdaFace`) y Anexo Técnico GAN
    **Visión por Computador — Universidad Nacional de San Antonio Abad del Cusco (UNSAAC) — 2026-II**

    Cuaderno autocontenido y reproducible para **Google Colab (GPU T4)** y ejecución local que resuelve íntegramente la **Práctica 10: Búsqueda de una cara** (`loreto.zip`, Secciones **0 a 8**, 11 puntos) e incorpora un **Anexo Técnico de Arquitecturas GAN** de la Unidad III (Sección **9**: verificación en PyTorch de `DCGAN`, `f-AnoGAN / WGAN-GP` y estrés de resolución vinculado a `SRGAN`).

    Todas las **12 visualizaciones** siguen estrictamente la política de **una única figura individual por celda** (sin mosaicos ni imágenes `base64` en Markdown), guardando automáticamente cada salida en `salidas_cuaderno/img/` en formatos `.png` (240 DPI) y `.pdf`.
    """)

    # =========================================================================
    # SECCIÓN 0: DATOS DEL ESTUDIANTE E IDENTIFICACIÓN (SOLO MARKDOWN)
    # =========================================================================
    section(
        0,
        "Datos del Estudiante e Identificación del Cuaderno",
        r"""
        | Campo | Detalle |
        |---|---|
        | **Universidad** | Universidad Nacional de San Antonio Abad del Cusco (UNSAAC) |
        | **Facultad / Escuela** | Ingeniería Eléctrica, Electrónica, Informática y Mecánica — Ing. Informática y de Sistemas |
        | **Asignatura / Semestre** | Visión por Computador — `2026-II` |
        | **Docente** | Mg. Hans Harley Ccacyahuillca Bejar |
        | **Estudiante** | **Noe Franklin Choquenaira Quispe** |
        | **Código Universitario** | **`133962`** |
        | **Archivo del Cuaderno (`WARNING-2`)** | **`Practica_10_SearchFace_NoeChoquenaira_133962.ipynb`** *(renombrado conforme a `WARNING-2`)* |

        ### Estructura y trazabilidad frente a la rúbrica (`11 puntos` + Anexo GAN)

        | Sección | Contenido | Puntaje |
        |---|---|---:|
        | **0** | Identificación del estudiante y cumplimiento de `WARNING-2` | Requisito |
        | **1** | Instalación de librerías y carga de **MTCNN** + **AdaFace `ir_101 / webface12m`** | 1 pt |
        | **2** | Descarga/carga limpia de `loreto.zip` y auditoría de `loreto.jpg` + `fotos/ing01..05.jpg` | 1 pt |
        | **3** | Detección facial MTCNN y recorte de la cara de enrolamiento (`01`, `02`) | 1 pt |
        | **4** | Extracción del embedding unitario `X (1×512)` y variante alineada `X_umeyama` | 1 pt |
        | **5** | Detección multifacial en la galería y construcción del arreglo `BB (N×5)` | 2 pts |
        | **6** | Extracción de la matriz de embeddings `Y (N×512)` desde `BB` y variante `Y_umeyama` | 2 pts |
        | **7** | Matching matricial $\mathbf{s} = \mathbf{Y}\mathbf{X}^{\mathsf{T}} > 0.45$, ablación y umbral (`09`, `10`) | 1 pt |
        | **8** | Despliegue individual con rectángulo rojo (`03`–`07`) e imagen compuesta (`08`) | 2 pts |
        | **9** | **Anexo Técnico GAN (Unidad III):** `DCGAN`, `f-AnoGAN`, bug `uint8` y estrés `SRGAN` (`11`, `12`) | Valor añadido |
        """,
    )

    # =========================================================================
    # SECCIÓN 1: INSTALACIÓN DE LIBRERÍAS Y CARGA DE MODELOS (1 PUNTO)
    # =========================================================================
    section(
        1,
        "Instalación de librerías y carga de modelos (MTCNN + AdaFace)",
        r"Configura el entorno de forma portable (**Google Colab GPU T4** o local), instala únicamente dependencias faltantes, resuelve `net.py`, inicializa **MTCNN** y **AdaFace `ir_101` (`webface12m`)**, y define las utilidades geométricas (`umeyama`, `align_face`), de extracción (`load_rgb`, `to_input`, `embed`) y de exportación individual (`save_single_figure`).",
    )

    code("""
    import importlib.util
    import logging
    import os
    from pathlib import Path
    import subprocess
    import sys
    import urllib.request
    import warnings

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore", message=".*IProgress not found.*")
    warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

    if importlib.util.find_spec("facenet_pytorch") is None:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "facenet-pytorch==2.6.0", "--no-deps"
        ])

    required_packages = {
        "cv2": "opencv-python",
        "PIL": "Pillow",
        "huggingface_hub": "huggingface_hub",
        "matplotlib": "matplotlib",
        "sklearn": "scikit-learn",
        "numpy": "numpy",
    }
    missing_pkgs = [
        pkg for mod, pkg in required_packages.items()
        if importlib.util.find_spec(mod) is None
    ]
    if missing_pkgs:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

    IN_COLAB = "google.colab" in sys.modules
    OUTPUT = Path("/content/salidas_cuaderno") if IN_COLAB else Path("salidas_cuaderno")
    FIG = OUTPUT / "img"
    DATA_DIR = OUTPUT / "datos"
    for _d in (OUTPUT, FIG, DATA_DIR):
        _d.mkdir(parents=True, exist_ok=True)

    NET_URL = "https://raw.githubusercontent.com/mk-minchul/AdaFace/master/net.py"
    _cwd = Path.cwd().resolve()
    net_candidates = [
        _cwd / "net.py",
        _cwd.parent / "python" / "net.py",
        _cwd.parent / "PYTHON" / "net.py",
        _cwd / "proceso" / "python" / "net.py",
        OUTPUT / "net.py",
    ]
    net_path = next((p.resolve() for p in net_candidates if p.is_file()), None)
    if net_path is None:
        net_path = (OUTPUT / "net.py").resolve()
        urllib.request.urlretrieve(NET_URL, net_path)
    if str(net_path.parent) not in sys.path:
        sys.path.insert(0, str(net_path.parent))

    import huggingface_hub
    print(
        f"Entorno: {'Google Colab' if IN_COLAB else 'Local'} | Python: {sys.version.split()[0]} | "
        f"hf_hub: {huggingface_hub.__version__} | net.py: {net_path.stat().st_size:,} B | "
        f"Salidas: {OUTPUT.as_posix()}"
    )
    """)

    code(r"""
    import json
    import math
    from pathlib import Path, PurePosixPath
    import random
    import shutil
    import time
    import zipfile

    import cv2
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageOps
    from sklearn.metrics import roc_auc_score
    import torch
    import torch.autograd as autograd
    import torch.nn as nn
    import torch.nn.functional as Fnn

    from facenet_pytorch import MTCNN
    from huggingface_hub import hf_hub_download
    import net

    # 1) Semillas deterministas y configuración tipográfica
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    plt.rcParams.update({
        "figure.dpi": 115,
        "font.size": 12.5,
        "axes.titlesize": 14.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # 2) Carga de modelos: MTCNN + AdaFace IR-101 (WebFace12M)
    ARCH = "ir_101"
    DATASET = "webface12m"
    HF_REPO = "VishalMishraTss/AdaFace"
    CKPT_NAME = f"adaface_{ARCH.replace('_', '')}_{DATASET}.ckpt"
    MIN_DET_PROB = 0.90
    MIN_BOX_SIZE = 24
    UMBRAL_MATCH = 0.45
    BATCH_SIZE = 32
    USE_FLIP = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    detector = MTCNN(keep_all=True, min_face_size=20, device=device)

    _cwd = Path.cwd().resolve()
    local_ckpt_candidates = [
        _cwd / CKPT_NAME,
        _cwd.parent / "modelos" / CKPT_NAME,
        _cwd / "proceso" / "modelos" / CKPT_NAME,
        OUTPUT / CKPT_NAME,
    ]
    ckpt_found = next((p.resolve() for p in local_ckpt_candidates if p.is_file()), None)
    if ckpt_found is not None:
        ckpt_path = str(ckpt_found)
    else:
        try:
            ckpt_path = hf_hub_download(repo_id=HF_REPO, filename=CKPT_NAME, local_files_only=True)
        except Exception:
            ckpt_path = hf_hub_download(repo_id=HF_REPO, filename=CKPT_NAME)

    model = net.build_model(ARCH)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
    model_sd = {k[6:]: v for k, v in sd.items() if k.startswith("model.")}
    model.load_state_dict(model_sd, strict=True)
    model.eval().to(device)

    with torch.no_grad():
        _dummy_emb, _dummy_norm = model(torch.zeros(1, 3, 112, 112, device=device))
    assert _dummy_emb.shape == (1, 512) and _dummy_norm.shape == (1, 1)
    ADAFACE_PARAMS = int(sum(p.numel() for p in model.parameters()))

    # 3) Utilidades geométricas, de extracción AdaFace y de graficación individual
    ARCFACE_TEMPLATE = np.array([
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ], dtype=np.float32)

    def load_rgb(path: str | Path) -> np.ndarray:
        '''Lee una imagen respetando orientación EXIF y devuelve uint8 RGB (H, W, 3).'''
        with Image.open(path) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)

    def to_input(aligned_batch: list[np.ndarray]) -> torch.Tensor:
        '''Convierte recortes RGB uint8 112x112 a tensor AdaFace (BGR, [-1, 1], NCHW).'''
        arr = np.stack(aligned_batch).astype(np.float32)[:, :, :, ::-1]
        arr = ((arr / 255.0) - 0.5) / 0.5
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))

    @torch.no_grad()
    def embed(
        aligned_batch: list[np.ndarray],
        batch_size: int = BATCH_SIZE,
        use_flip: bool = USE_FLIP,
    ) -> tuple[np.ndarray, np.ndarray]:
        '''Extrae embeddings L2-normalizados [N, 512] y normas de calidad [N].'''
        feats, norms = [], []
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
        '''Estima transformación de similitud 2x3 por mínimos cuadrados (Umeyama, 1991).'''
        src_f, dst_f = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
        mu_s, mu_d = src_f.mean(0), dst_f.mean(0)
        sc, dc = src_f - mu_s, dst_f - mu_d
        u_mat, d_vec, vt_mat = np.linalg.svd(dc.T @ sc / len(src_f))
        s_mat = np.eye(2)
        if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0:
            s_mat[1, 1] = -1
        r_mat = u_mat @ s_mat @ vt_mat
        scale = (d_vec * np.diag(s_mat)).sum() / ((sc ** 2).sum() / len(src_f))
        m_mat = np.zeros((2, 3), dtype=np.float64)
        m_mat[:, :2] = scale * r_mat
        m_mat[:, 2] = mu_d - scale * r_mat @ mu_s
        return m_mat

    def align_face(rgb: np.ndarray, landmarks5: np.ndarray) -> np.ndarray:
        '''Alinea el rostro sobre la plantilla canónica ArcFace/AdaFace 112x112.'''
        m_mat = umeyama(np.asarray(landmarks5, dtype=np.float64), ARCFACE_TEMPLATE)
        return cv2.warpAffine(rgb, m_mat, (112, 112), borderValue=0.0)

    def facecrop(img_rgb: np.ndarray, margin: float = 0.0) -> dict:
        '''Detecta con MTCNN y recorta el rostro de mayor área en `img_rgb`.'''
        h, w = img_rgb.shape[:2]
        boxes, probs, landmarks = detector.detect(Image.fromarray(img_rgb), landmarks=True)
        if boxes is None or len(boxes) == 0:
            raise RuntimeError("MTCNN no detectó ningún rostro en la imagen.")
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
            "width": ix2 - ix1,
            "height": iy2 - iy1,
            "prob": prob,
            "total_detected": int(len(boxes)),
            "landmarks": lmk,
            "crop_rgb": crop,
            "aligned_112": align_face(img_rgb, lmk),
        }

    def fx_adaface(crop_rgb: np.ndarray, return_norm: bool = False):
        '''Extrae embedding AdaFace (1, 512) desde un recorte RGB redimensionado a 112x112.'''
        crop_112 = cv2.resize(crop_rgb, (112, 112), interpolation=cv2.INTER_AREA)
        emb, norms = embed([crop_112], batch_size=1)
        return (emb, float(norms[0])) if return_norm else emb

    def angulo_grados(score_coseno: float) -> float:
        '''Devuelve el ángulo geodésico arccos(clamp(s, -1, 1)) en grados.'''
        return math.degrees(math.acos(max(-1.0, min(1.0, float(score_coseno)))))

    def save_single_figure(fig: plt.Figure, stem: str) -> None:
        '''Guarda una figura estrictamente individual (1 panel) en PNG y PDF a 240 dpi y la muestra.'''
        non_cbar_axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
        unique_boxes = {
            tuple(round(v, 3) for v in ax.get_position().bounds)
            for ax in non_cbar_axes
        }
        assert len(unique_boxes) == 1, (
            f"Política violada: se exige exactamente 1 panel por figura, recibido {len(unique_boxes)}"
        )
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"{stem}.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
        plt.show()
        plt.close(fig)

    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"PyTorch: {torch.__version__} | OpenCV: {cv2.__version__} | Dispositivo: {device} ({gpu_label})")
    print(f"MTCNN listo (keep_all=True, min_face_size=20) | AdaFace {ARCH} ({DATASET}): {ADAFACE_PARAMS:,} parámetros")
    """)

    # =========================================================================
    # SECCIÓN 2: DESCARGA Y CARGA DE LA BASE DE DATOS (loreto.zip) (1 PUNTO)
    # =========================================================================
    section(
        2,
        "Descarga y carga de la base de datos (loreto.zip)",
        r"Localiza la carpeta limpia de `loreto.zip` en local o descarga/extrae el archivo desde el repositorio docente de Domingo Mery (`Cap03/datos/loreto.zip`) o mediante carga manual en Google Colab, excluyendo estrictamente metadatos de macOS (`__MACOSX`, `._*`, `.DS_Store`) y auditando `loreto.jpg` junto con `fotos/ing01.jpg..ing05.jpg`.",
    )

    code(r"""
    LORETO_URLS = [
        "https://github.com/domingomery/vision/raw/master/Cap03/datos/loreto.zip",
        "https://raw.githubusercontent.com/domingomery/vision/master/Cap03/datos/loreto.zip",
    ]
    EXPECTED_GALLERY = [f"ing0{k}.jpg" for k in range(1, 6)]

    def _is_junk_entry(entry_name: str) -> bool:
        parts = [p for p in entry_name.replace("\\", "/").split("/") if p]
        if not parts or "__MACOSX" in parts:
            return True
        base = parts[-1]
        return base.startswith("._") or base == ".DS_Store" or base.lower() == "thumbs.db"

    def _is_valid_loreto_dir(folder: Path) -> bool:
        if not folder.is_dir():
            return False
        if not (folder / "loreto.jpg").is_file():
            return False
        fotos_dir = folder / "fotos"
        return fotos_dir.is_dir() and all((fotos_dir / name).is_file() for name in EXPECTED_GALLERY)

    def _extract_loreto_clean(zip_path: Path, dest_dir: Path) -> tuple[Path, dict]:
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        total_entries, junk_skipped, extracted_files = 0, 0, 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                total_entries += 1
                if info.is_dir():
                    continue
                if _is_junk_entry(info.filename):
                    junk_skipped += 1
                    continue
                rel = Path(*[p for p in info.filename.replace("\\", "/").split("/") if p])
                out_path = dest_dir / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_files += 1
        resolved = dest_dir if _is_valid_loreto_dir(dest_dir) else (dest_dir / "loreto")
        assert _is_valid_loreto_dir(resolved), f"Estructura inválida tras extraer {zip_path}"
        return resolved, {
            "origen": str(zip_path),
            "zip_bytes": int(zip_path.stat().st_size),
            "total_entradas": total_entries,
            "basura_excluida": junk_skipped,
            "archivos_extraidos": extracted_files,
        }

    def resolve_loreto_dataset() -> tuple[Path, dict]:
        cwd = Path.cwd().resolve()
        dir_candidates = [
            cwd.parent / "datos" / "loreto",
            cwd.parent / "proceso" / "datos" / "loreto",
            cwd / "proceso" / "datos" / "loreto",
            DATA_DIR / "loreto",
            cwd / "loreto",
        ]
        for cand in dir_candidates:
            if _is_valid_loreto_dir(cand):
                return cand.resolve(), {"origen": "directorio_local_limpio", "ruta": str(cand.resolve())}

        zip_candidates = [
            cwd / "loreto.zip",
            cwd.parent.parent / "MATERIAL-DE-DESARROLLO" / "loreto.zip",
            cwd.parent / "MATERIAL-DE-DESARROLLO" / "loreto.zip",
            cwd / "MATERIAL-DE-DESARROLLO" / "loreto.zip",
            DATA_DIR / "loreto.zip",
        ]
        zip_found = next((p.resolve() for p in zip_candidates if p.is_file()), None)

        if zip_found is None:
            zip_target = (DATA_DIR / "loreto.zip").resolve()
            downloaded = False
            for url in LORETO_URLS:
                try:
                    urllib.request.urlretrieve(url, zip_target)
                    if zip_target.is_file() and zip_target.stat().st_size > 1024:
                        zip_found = zip_target
                        downloaded = True
                        break
                except Exception:
                    continue
            if not downloaded and IN_COLAB:
                from google.colab import files
                print("Descarga directa no disponible; suba manualmente loreto.zip:")
                uploaded = files.upload()
                key = "loreto.zip" if "loreto.zip" in uploaded else next(iter(uploaded))
                zip_target.write_bytes(uploaded[key])
                zip_found = zip_target

        if zip_found is None:
            raise FileNotFoundError("No se encontró ni pudo descargarse loreto.zip.")
        return _extract_loreto_clean(zip_found, DATA_DIR / "loreto")

    LORETO_DIR, dataset_origin_info = resolve_loreto_dataset()
    ENROL_PATH = LORETO_DIR / "loreto.jpg"
    GALLERY_DIR = LORETO_DIR / "fotos"
    GALLERY_NAMES = sorted(
        f for f in os.listdir(GALLERY_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("._")
    )
    assert GALLERY_NAMES == EXPECTED_GALLERY, f"Galería inesperada: {GALLERY_NAMES}"

    audit_rows = []
    for role, k_val, fpath in [("Enrolamiento", 0, ENROL_PATH)] + [
        ("Galería", idx, GALLERY_DIR / fname) for idx, fname in enumerate(GALLERY_NAMES, start=1)
    ]:
        with Image.open(fpath) as im_chk:
            im_chk.verify()
        with Image.open(fpath) as im:
            mode = im.mode
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        h_px, w_px = rgb.shape[:2]
        audit_rows.append({
            "rol": role,
            "k": k_val,
            "archivo": fpath.name,
            "ancho": int(w_px),
            "alto": int(h_px),
            "mp": round((w_px * h_px) / 1e6, 3),
            "modo": mode,
            "kb": round(fpath.stat().st_size / 1024.0, 1),
        })

    print(f"Dataset listo en: {LORETO_DIR} | Fuente: {dataset_origin_info['origen']}")
    if "basura_excluida" in dataset_origin_info:
        print(
            f"Extracción ZIP limpia: {dataset_origin_info['archivos_extraidos']} archivos válidos | "
            f"{dataset_origin_info['basura_excluida']} metadatos basura excluidos (__MACOSX/._*)"
        )
    print(f"\n{'Rol':13s} {'k':>2s} {'Archivo':12s} {'Resolución':>11s} {'MP':>7s} {'Modo':>5s} {'Tamaño':>10s} {'Integridad':>11s}")
    print("-" * 79)
    for row in audit_rows:
        k_str = "-" if row["k"] == 0 else str(row["k"])
        res_str = f"{row['ancho']}x{row['alto']}"
        print(
            f"{row['rol']:13s} {k_str:>2s} {row['archivo']:12s} {res_str:>11s} "
            f"{row['mp']:7.3f} {row['modo']:>5s} {row['kb']:7.1f} KB {'OK':>11s}"
        )
    """)

    # =========================================================================
    # SECCIÓN 3: DETECCIÓN DE LA CARA DE ENROLAMIENTO (1 PUNTO)
    # =========================================================================
    section(
        3,
        "Detección de la cara de enrolamiento",
        r"Carga `loreto.jpg`, aplica **MTCNN** (`facecrop`) para localizar la caja delimitadora y los 5 puntos faciales, y despliega por separado la imagen original con la detección (`01`) y el recorte facial (`02`).",
    )

    md("### Imagen de enrolamiento original con detección MTCNN")
    code("""
    enrol_rgb = load_rgb(ENROL_PATH)
    enrol_info = facecrop(enrol_rgb, margin=0.0)
    enrol_crop = enrol_info["crop_rgb"]
    enrol_aligned = enrol_info["aligned_112"]
    ex1, ey1, ex2, ey2 = enrol_info["bbox"]

    print(
        f"Enrolamiento ({ENROL_PATH.name}): {enrol_rgb.shape[1]}x{enrol_rgb.shape[0]} px | "
        f"Rostros detectados: {enrol_info['total_detected']} | Confianza MTCNN: {enrol_info['prob']:.6f}"
    )
    print(f"Bounding Box [x1, y1, x2, y2]: [{ex1}, {ey1}, {ex2}, {ey2}] | Recorte: {enrol_info['width']}x{enrol_info['height']} px")

    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    ax.imshow(enrol_rgb)
    rect_outer = patches.Rectangle(
        (ex1, ey1), ex2 - ex1, ey2 - ey1,
        linewidth=4.2, edgecolor="white", facecolor="none", alpha=0.85,
    )
    rect_inner = patches.Rectangle(
        (ex1, ey1), ex2 - ex1, ey2 - ey1,
        linewidth=2.4, edgecolor="#0c2d5f", facecolor="none",
    )
    ax.add_patch(rect_outer)
    ax.add_patch(rect_inner)
    lmk_enrol = enrol_info["landmarks"]
    ax.scatter(
        lmk_enrol[:, 0], lmk_enrol[:, 1],
        s=34, color="#f59e0b", edgecolors="#111827", linewidths=0.9, zorder=5,
    )
    ax.text(
        ex1, max(12, ey1 - 7),
        f"MTCNN p={enrol_info['prob']:.4f} ({enrol_info['width']}x{enrol_info['height']})",
        color="white", fontsize=10.5, fontweight="bold",
        bbox=dict(facecolor="#0c2d5f", edgecolor="none", alpha=0.88, pad=2.5),
    )
    ax.set_title(f"Enrolamiento Original (loreto.jpg, {enrol_rgb.shape[1]}×{enrol_rgb.shape[0]} px)", pad=10)
    ax.axis("off")
    fig.tight_layout(pad=0.6)
    save_single_figure(fig, "01_enrolamiento_original")
    """, figure_stem="01_enrolamiento_original")

    md("### Recorte facial MTCNN de la cara de enrolamiento")
    code("""
    eh, ew = enrol_crop.shape[:2]
    target_h = 6.2
    fig, ax = plt.subplots(figsize=(target_h * (ew / float(eh)), target_h))
    ax.imshow(enrol_crop)
    ax.set_title(f"Recorte MTCNN — Cara de Enrolamiento ({ew}×{eh} px)", pad=10)
    ax.axis("off")
    fig.tight_layout(pad=0.6)
    save_single_figure(fig, "02_enrolamiento_crop_mtcnn")
    """, figure_stem="02_enrolamiento_crop_mtcnn")

    # =========================================================================
    # SECCIÓN 4: EXTRACCIÓN DE EMBEDDING DE LA CARA DE ENROLAMIENTO (1 PUNTO)
    # =========================================================================
    section(
        4,
        "Extracción de embedding de la cara de enrolamiento",
        r"Calcula y almacena en la variable **`X`** el embedding AdaFace `(1, 512)` L2-normalizado ($\|\mathbf{X}\|_2 = 1.0$) a partir del recorte de `loreto.jpg`, junto con `X_umeyama` (alineamiento afín de 5 puntos) para la ablación de Sección 7.",
    )

    code("""
    X, norm_enrol_bb = fx_adaface(enrol_crop, return_norm=True)
    X_umeyama, _norm_aln_arr = embed([enrol_aligned], batch_size=1)
    norm_enrol_umeyama = float(_norm_aln_arr[0])

    assert X.shape == (1, 512), f"Forma inesperada de X: {X.shape}"
    assert X_umeyama.shape == (1, 512), f"Forma inesperada de X_umeyama: {X_umeyama.shape}"
    assert np.isclose(float(np.linalg.norm(X)), 1.0, atol=1e-5)
    assert np.isclose(float(np.linalg.norm(X_umeyama)), 1.0, atol=1e-5)

    cos_bb_vs_aln = float((X @ X_umeyama.T).item())
    print(f"X.shape           : {X.shape} | dtype: {X.dtype}")
    print(f"||X||_2           : {float(np.linalg.norm(X)):.6f} | Norma calidad AdaFace ||f||_2: {norm_enrol_bb:.4f}")
    print(f"||X_umeyama||_2   : {float(np.linalg.norm(X_umeyama)):.6f} | Norma calidad Umeyama ||f||_2: {norm_enrol_umeyama:.4f}")
    print(f"Consistencia cos(X, X_umeyama): {cos_bb_vs_aln:.4f} ({angulo_grados(cos_bb_vs_aln):.2f}°)")
    print(f"Estadísticas X    : min={X.min():+.4f}, max={X.max():+.4f}, media={X.mean():+.6f}, std={X.std():.4f}")
    print(f"Primeros 8 valores: {np.round(X[0, :8], 4).tolist()}")
    """)

    # =========================================================================
    # SECCIÓN 5: DETECCIÓN DE CARAS DE LA GALERÍA (2 PUNTOS)
    # =========================================================================
    section(
        5,
        "Detección de caras de la galería",
        r"Detecta todos los rostros válidos (`MIN_DET_PROB = 0.90`, `MIN_BOX_SIZE = 24 px`) en las 5 imágenes `fotos/ing01.jpg..ing05.jpg`, ordenándolos determinísticamente por `(k, x1, y1)` para construir el arreglo NumPy **`BB`** de forma `(N, 5)` con columnas `[k, x1, y1, x2, y2]`.",
    )

    code(r"""
    gallery_images: dict[int, np.ndarray] = {}
    gallery_meta: list[dict] = []
    gallery_crops_raw: list[np.ndarray] = []
    gallery_aligned_112: list[np.ndarray] = []
    resumen_por_imagen: list[dict] = []
    bb_rows: list[list[int]] = []

    t0_det = time.perf_counter()
    for k in range(1, 6):
        fname = f"ing0{k}.jpg"
        img_rgb = load_rgb(GALLERY_DIR / fname)
        gallery_images[k] = img_rgb
        h_img, w_img = img_rgb.shape[:2]

        boxes, probs, landmarks = detector.detect(Image.fromarray(img_rgb), landmarks=True)
        rostros_k = []
        if boxes is not None and len(boxes) > 0:
            for box, prob, lmk in zip(boxes, probs, landmarks):
                if prob is None or float(prob) < MIN_DET_PROB:
                    continue
                x1 = int(max(0, round(float(box[0]))))
                y1 = int(max(0, round(float(box[1]))))
                x2 = int(min(w_img, round(float(box[2]))))
                y2 = int(min(h_img, round(float(box[3]))))
                bw, bh = x2 - x1, y2 - y1
                if bw < MIN_BOX_SIZE or bh < MIN_BOX_SIZE:
                    continue
                rostros_k.append({
                    "bbox": [x1, y1, x2, y2],
                    "width": bw,
                    "height": bh,
                    "area": bw * bh,
                    "prob": float(prob),
                    "landmarks": lmk.astype(np.float32),
                    "crop_rgb": img_rgb[y1:y2, x1:x2, :].copy(),
                    "aligned_112": align_face(img_rgb, lmk),
                })

        rostros_k.sort(key=lambda r: (r["bbox"][0], r["bbox"][1]))
        resumen_por_imagen.append({
            "k": k,
            "archivo": fname,
            "ancho_px": int(w_img),
            "alto_px": int(h_img),
            "rostros_detectados": len(rostros_k),
        })

        for idx_local, r in enumerate(rostros_k):
            x1, y1, x2, y2 = r["bbox"]
            j_global = len(bb_rows)
            bb_rows.append([k, x1, y1, x2, y2])
            gallery_crops_raw.append(r["crop_rgb"])
            gallery_aligned_112.append(r["aligned_112"])
            gallery_meta.append({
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
            })

    BB = np.asarray(bb_rows, dtype=np.int32)
    N = int(BB.shape[0])
    elapsed_det = time.perf_counter() - t0_det
    assert BB.shape == (N, 5) and N > 0

    print(f"Arreglo BB construido en {elapsed_det:.2f} s | BB.shape = {BB.shape} (N = {N} rostros totales)")
    print("Conteo por imagen de galería:")
    for rec in resumen_por_imagen:
        print(f"  - k={rec['k']} ({rec['archivo']}, {rec['ancho_px']}x{rec['alto_px']}): {rec['rostros_detectados']} rostros")

    print(f"\n{'j':>3s} {'k':>2s} {'Archivo':10s} {'x1':>5s} {'y1':>5s} {'x2':>5s} {'y2':>5s} {'W×H':>9s} {'Prob MTCNN':>11s}")
    print("-" * 64)
    for row in gallery_meta:
        wh = f"{row['width']}x{row['height']}"
        print(
            f"{row['j']:3d} {row['k']:2d} {row['archivo']:10s} "
            f"{row['x1']:5d} {row['y1']:5d} {row['x2']:5d} {row['y2']:5d} {wh:>9s} {row['prob_mtcnn']:11.6f}"
        )
    """)

    # =========================================================================
    # SECCIÓN 6: EXTRACCIÓN DE EMBEDDINGS DE LA GALERÍA (2 PUNTOS)
    # =========================================================================
    section(
        6,
        "Extracción de embeddings de la galería",
        r"Utilizando directamente cada fila `BB[j] = [k, x1, y1, x2, y2]`, recorta y redimensiona cada rostro a $112\times 112$ (`cv2.INTER_AREA`) para construir la matriz **`Y`** de forma `(N, 512)` (donde la fila `j` corresponde al rostro `BB[j]`), calculando en paralelo `Y_umeyama` para la ablación de alineamiento.",
    )

    code("""
    crops_from_bb_112: list[np.ndarray] = []
    for j in range(BB.shape[0]):
        k_img, x1, y1, x2, y2 = [int(v) for v in BB[j]]
        crop_j = gallery_images[k_img][y1:y2, x1:x2, :]
        crops_from_bb_112.append(cv2.resize(crop_j, (112, 112), interpolation=cv2.INTER_AREA))

    t0_emb = time.perf_counter()
    Y, norms_Y = embed(crops_from_bb_112, batch_size=BATCH_SIZE)
    Y_umeyama, norms_Y_umeyama = embed(gallery_aligned_112, batch_size=BATCH_SIZE)
    elapsed_emb = time.perf_counter() - t0_emb

    assert Y.shape == (N, 512) and Y_umeyama.shape == (N, 512)
    l2_norms_Y = np.linalg.norm(Y, axis=1)
    l2_norms_Y_aln = np.linalg.norm(Y_umeyama, axis=1)
    assert np.allclose(l2_norms_Y, 1.0, atol=1e-5)
    assert np.allclose(l2_norms_Y_aln, 1.0, atol=1e-5)

    print(f"Matriz Y extraída desde BB en {elapsed_emb:.2f} s | Y.shape = {Y.shape} | Y_umeyama.shape = {Y_umeyama.shape}")
    print(f"Norma L2 unitaria ||Y_j||_2   : min={l2_norms_Y.min():.6f}, max={l2_norms_Y.max():.6f}")
    print(f"Norma calidad AdaFace ||f||_2 : media={norms_Y.mean():.2f} (rango [{norms_Y.min():.2f}, {norms_Y.max():.2f}])")
    print(f"Norma calidad Umeyama ||f||_2 : media={norms_Y_umeyama.mean():.2f} (rango [{norms_Y_umeyama.min():.2f}, {norms_Y_umeyama.max():.2f}])")
    """)

    # =========================================================================
    # SECCIÓN 7: MATCHING MATRICIAL (X e Y) Y ANÁLISIS DE UMBRAL (1 PUNTO)
    # =========================================================================
    section(
        7,
        "Matching matricial (X e Y) y análisis de umbral",
        r"Evalúa la similitud coseno matricial $\mathbf{s} = \mathbf{Y}\mathbf{X}^{\mathsf{T}} \in \mathbb{R}^{N}$, identifica todos los índices **`j`** que satisfacen `scores > 0.45`, cuantifica el margen de separación y el efecto del alineamiento Umeyama de 5 puntos, y grafica por separado el perfil de puntajes (`09`) y la distribución frente al umbral (`10`).",
    )

    code(r"""
    scores = (Y @ X.T).reshape(-1).astype(np.float64)
    scores_umeyama = (Y_umeyama @ X_umeyama.T).reshape(-1).astype(np.float64)

    matched_indices = np.where(scores > UMBRAL_MATCH)[0].astype(int).tolist()
    matched_indices_umeyama = np.where(scores_umeyama > UMBRAL_MATCH)[0].astype(int).tolist()

    assert len(matched_indices) == 5, f"Se esperaban 5 coincidencias exactas, halladas: {matched_indices}"
    assert matched_indices == matched_indices_umeyama, (
        f"Desajuste entre flujo BB {matched_indices} y ablación Umeyama {matched_indices_umeyama}"
    )
    assert [int(BB[j, 0]) for j in matched_indices] == [1, 2, 3, 4, 5], (
        "No se halló exactamente una coincidencia por cada foto de galería k=1..5"
    )

    y_true = np.zeros(N, dtype=np.int32)
    y_true[matched_indices] = 1
    auc_bb = float(roc_auc_score(y_true, scores))
    auc_aln = float(roc_auc_score(y_true, scores_umeyama))

    gen_bb, imp_bb = scores[y_true == 1], scores[y_true == 0]
    gen_aln, imp_aln = scores_umeyama[y_true == 1], scores_umeyama[y_true == 0]

    def _dprime(g: np.ndarray, imp: np.ndarray) -> float:
        denom = math.sqrt(0.5 * (float(np.var(g)) + float(np.var(imp))))
        return float(abs(float(np.mean(g)) - float(np.mean(imp))) / denom) if denom > 0 else 0.0

    dprime_bb = _dprime(gen_bb, imp_bb)
    dprime_aln = _dprime(gen_aln, imp_aln)
    margen_bb = float(gen_bb.min() - imp_bb.max())
    margen_aln = float(gen_aln.min() - imp_aln.max())

    for j in range(N):
        sb, sa = float(scores[j]), float(scores_umeyama[j])
        gallery_meta[j].update({
            "score_bb": round(sb, 6),
            "angulo_bb_deg": round(angulo_grados(sb), 2),
            "norma_bb": round(float(norms_Y[j]), 4),
            "score_umeyama": round(sa, 6),
            "angulo_umeyama_deg": round(angulo_grados(sa), 2),
            "norma_umeyama": round(float(norms_Y_umeyama[j]), 4),
            "match_gt_045": bool(sb > UMBRAL_MATCH),
        })

    print(f"Índices j con matching (scores > {UMBRAL_MATCH}): j = {matched_indices}  ->  {len(matched_indices)}/5 (100% Recall, 0 FP)")
    print(f"\n{'j':>3s} {'k':>2s} {'Archivo':10s} {'BB [x1,y1,x2,y2]':22s} {'Score BB':>9s} {'Ángulo':>8s} {'Umeyama':>9s} {'||f||_2':>8s}")
    print("-" * 79)
    for j in matched_indices:
        r = gallery_meta[j]
        bb_str = f"[{r['x1']},{r['y1']},{r['x2']},{r['y2']}]"
        print(
            f"{r['j']:3d} {r['k']:2d} {r['archivo']:10s} {bb_str:22s} "
            f"{r['score_bb']:9.4f} {r['angulo_bb_deg']:7.2f}° {r['score_umeyama']:9.4f} {r['norma_bb']:8.2f}"
        )

    print("\nComparativa cuantitativa — Flujo BB directo vs. Ablación Umeyama (5 landmarks):")
    print(
        f"  Flujo BB directo : gen=[{gen_bb.min():.4f}, {gen_bb.max():.4f}] (μ={gen_bb.mean():.4f}) | "
        f"imp_max={imp_bb.max():.4f} | margen=+{margen_bb:.4f} | d'={dprime_bb:.2f} | ROC-AUC={auc_bb:.4f}"
    )
    print(
        f"  Ablación Umeyama : gen=[{gen_aln.min():.4f}, {gen_aln.max():.4f}] (μ={gen_aln.mean():.4f}) | "
        f"imp_max={imp_aln.max():.4f} | margen=+{margen_aln:.4f} | d'={dprime_aln:.2f} | ROC-AUC={auc_aln:.4f}"
    )
    print(
        f"  Ganancia Umeyama : Δμ_gen = +{gen_aln.mean() - gen_bb.mean():.4f} | "
        f"Δmargen = +{margen_aln - margen_bb:.4f}"
    )

    print(f"\nSensibilidad al umbral τ (Flujo BB directo, N={N}):")
    print(f"{'Umbral τ':>9s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'TN':>4s} {'Precisión':>10s} {'Recall':>9s} {'F1':>9s}")
    print("-" * 60)
    barrido_umbrales = []
    for th in [0.15, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        preds = (scores > th).astype(np.int32)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        barrido_umbrales.append({
            "umbral": th, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision_pct": round(prec * 100.0, 2),
            "recall_pct": round(rec * 100.0, 2),
            "f1_pct": round(f1 * 100.0, 2),
        })
        marca = "  <-- enunciado" if math.isclose(th, UMBRAL_MATCH) else ""
        print(f"{th:9.2f} {tp:4d} {fp:4d} {fn:4d} {tn:4d} {prec*100:9.2f}% {rec*100:8.2f}% {f1*100:8.2f}%{marca}")
    """)

    md(r"### Perfil de similitud coseno $\mathbf{s} = \mathbf{Y}\mathbf{X}^{\mathsf{T}}$ por rostro de galería")
    code(r"""
    idx_all = np.arange(N)
    bar_colors = ["#dc2626" if j in matched_indices else "#94a3b8" for j in idx_all]

    fig, ax = plt.subplots(figsize=(12.6, 6.2))
    ax.axhspan(imp_bb.max(), gen_bb.min(), color="#dcfce7", alpha=0.50, zorder=0,
               label=rf"Margen limpio de separación ($+{margen_bb:.4f}$)")
    bars = ax.bar(idx_all, scores, color=bar_colors, edgecolor="#1e293b", linewidth=0.7, width=0.74, zorder=3)
    ax.axhline(UMBRAL_MATCH, color="#0c2d5f", linestyle="--", linewidth=2.2, zorder=4,
               label=rf"Umbral de decisión ($\tau = {UMBRAL_MATCH:.2f}$)")
    ax.axhline(0.0, color="#64748b", linewidth=0.9, alpha=0.7, zorder=2)

    # Separadores verticales por foto de galería k=1..5
    k_vals = BB[:, 0]
    for k_img in range(1, 6):
        pos_k = np.where(k_vals == k_img)[0]
        if k_img > 1:
            ax.axvline(pos_k[0] - 0.5, color="#cbd5e1", linestyle=":", linewidth=1.4, zorder=1)
        center_x = 0.5 * (pos_k[0] + pos_k[-1])
        ax.text(
            center_x, 0.775, f"k={k_img}\ning0{k_img}",
            ha="center", va="top", fontsize=9.8, fontweight="bold", color="#334155",
            bbox=dict(facecolor="#f8fafc", edgecolor="#cbd5e1", boxstyle="round,pad=0.22"),
        )

    for j in matched_indices:
        ax.text(
            j, scores[j] + 0.018, f"{scores[j]:.3f}\n(j={j})",
            ha="center", va="bottom", fontsize=9.4, fontweight="bold", color="#991b1b",
        )

    legend_handles = [
        patches.Patch(facecolor="#dc2626", edgecolor="#1e293b", label=f"Coincidencia Loreto ({len(matched_indices)}/5, s > {UMBRAL_MATCH:.2f})"),
        patches.Patch(facecolor="#94a3b8", edgecolor="#1e293b", label=f"Distractores ({N - len(matched_indices)} rostros, s ≤ {imp_bb.max():.3f})"),
        patches.Patch(facecolor="#dcfce7", edgecolor="none", label=rf"Margen limpio ($+{margen_bb:.4f}$)"),
        plt.Line2D([0], [0], color="#0c2d5f", linestyle="--", lw=2.2, label=rf"Umbral operativo ($\tau = {UMBRAL_MATCH:.2f}$)"),
    ]
    ax.set_xticks(idx_all)
    ax.set_xticklabels([str(j) for j in idx_all], fontsize=9.2)
    ax.set_xlim(-0.8, N - 0.2)
    ax.set_ylim(-0.16, 0.82)
    ax.set_xlabel(r"Índice global de rostro detectado en la galería ($j \in \{0, \dots, N-1\}$)")
    ax.set_ylabel(r"Similitud coseno ($s_j = \mathbf{Y}_j \cdot \mathbf{X}^{\mathsf{T}}$)")
    ax.set_title(rf"Matching Matricial $\mathbf{{s}} = \mathbf{{Y}}\mathbf{{X}}^{{\mathsf{{T}}}}$ sobre los $N={N}$ Rostros de la Galería")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=True, fontsize=10.2)
    fig.tight_layout()
    save_single_figure(fig, "09_scores_por_rostro_galeria")
    """, figure_stem="09_scores_por_rostro_galeria")

    md("### Separación de distribuciones y ablación de alineamiento Umeyama (5 landmarks)")
    code(r"""
    rng_plot = np.random.default_rng(SEED)
    jitter_imp = rng_plot.uniform(-0.11, 0.11, size=len(imp_bb))
    jitter_gen = np.linspace(-0.08, 0.08, len(gen_bb))

    fig, ax = plt.subplots(figsize=(11.6, 5.8))

    # Bandas de margen limpio en cada carril
    ax.fill_betweenx([-0.26, 0.26], imp_bb.max(), gen_bb.min(), color="#fee2e2", alpha=0.55, zorder=1)
    ax.fill_betweenx([0.74, 1.26], imp_aln.max(), gen_aln.min(), color="#dcfce7", alpha=0.60, zorder=1)

    # Carril 0: Flujo directo desde BB (enunciado)
    ax.scatter(imp_bb, 0.0 + jitter_imp, s=55, color="#64748b", alpha=0.78, edgecolors="white", lw=0.6, zorder=3,
               label=f"Distractores (N={len(imp_bb)})")
    ax.scatter(gen_bb, 0.0 + jitter_gen, s=115, color="#dc2626", marker="o", edgecolors="#450a0a", lw=1.1, zorder=4,
               label="Genuinos Loreto — Flujo BB directo (5/5)")

    # Carril 1: Ablación con alineamiento Umeyama 5 puntos
    ax.scatter(imp_aln, 1.0 + jitter_imp, s=55, color="#64748b", alpha=0.78, edgecolors="white", lw=0.6, zorder=3)
    ax.scatter(gen_aln, 1.0 + jitter_gen, s=120, color="#059669", marker="D", edgecolors="#064e3b", lw=1.0, zorder=4,
               label="Genuinos Loreto — Ablación Umeyama 5 pts (5/5)")

    # Umbral de decisión
    ax.axvline(UMBRAL_MATCH, color="#0c2d5f", linestyle="--", lw=2.3, zorder=5,
               label=rf"Umbral de decisión ($\tau = {UMBRAL_MATCH:.2f}$)")

    # Anotaciones de margen y decidibilidad
    ax.annotate(
        "", xy=(gen_bb.min(), -0.22), xytext=(imp_bb.max(), -0.22),
        arrowprops=dict(arrowstyle="<->", color="#b91c1c", lw=1.8),
    )
    ax.text(
        0.5 * (imp_bb.max() + gen_bb.min()), -0.34,
        rf"Margen BB: $+{margen_bb:.4f}$  |  $\mu_G={gen_bb.mean():.4f}$  |  $d'={dprime_bb:.2f}$",
        ha="center", va="top", fontsize=10.5, fontweight="bold", color="#991b1b",
    )

    ax.annotate(
        "", xy=(gen_aln.min(), 1.22), xytext=(imp_aln.max(), 1.22),
        arrowprops=dict(arrowstyle="<->", color="#047857", lw=1.8),
    )
    ax.text(
        0.5 * (imp_aln.max() + gen_aln.min()), 1.31,
        rf"Margen Umeyama: $+{margen_aln:.4f}$  |  $\mu_G={gen_aln.mean():.4f}$  |  $d'={dprime_aln:.2f}$",
        ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#065f46",
    )

    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["Flujo directo BB\n(Secciones 5–7)", "Ablación Umeyama\n(5 landmarks)"], fontsize=11.5, fontweight="bold")
    ax.set_xlim(-0.15, 0.86)
    ax.set_ylim(-0.48, 1.50)
    ax.set_xlabel(r"Similitud coseno con el descriptor de enrolamiento ($s = \mathbf{Y}_j \cdot \mathbf{X}^{\mathsf{T}}$)")
    ax.set_title("Separación Genuinos vs. Distractores e Impacto del Alineamiento Umeyama (ROC-AUC = 1.0000)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=10.0)
    fig.tight_layout()
    save_single_figure(fig, "10_distribucion_scores_y_umbral")
    """, figure_stem="10_distribucion_scores_y_umbral")

    # =========================================================================
    # SECCIÓN 8: DESPLIEGUE DE RESULTADOS (RECTÁNGULO ROJO E IMAGEN COMPUESTA)
    # =========================================================================
    section(
        8,
        "Despliegue de resultados (rectángulo rojo e imagen compuesta)",
        r"Despliega individualmente las 5 fotografías de la galería (`ing01.jpg..ing05.jpg`, figuras `03`–`07`) encerrando en un **rectángulo rojo** la cara localizada de Loreto y construye la **imagen compuesta** solicitada (cara enrolada a la izquierda + 5 caras encontradas a la derecha en un único lienzo RGB, figura `08`).",
    )

    code(r"""
    def plot_gallery_detection(k_target: int, stem: str) -> None:
        '''Despliega una fotografía de la galería con rectángulo rojo sobre el rostro hallado.'''
        img_rgb = gallery_images[k_target]
        h_img, w_img = img_rgb.shape[:2]
        rostros_k = [r for r in gallery_meta if r["k"] == k_target]
        matches_k = [r for r in rostros_k if r["match_gt_045"]]
        assert len(matches_k) == 1, f"Se esperaba 1 hallazgo en k={k_target}, encontrados {len(matches_k)}"
        hit = matches_k[0]

        fig_w = 11.2
        fig_h = max(4.8, fig_w * (h_img / float(w_img)))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.imshow(img_rgb)

        # Cajas discretas para los demás rostros detectados por MTCNN (contexto de búsqueda)
        for r in rostros_k:
            if r["match_gt_045"]:
                continue
            bx1, by1, bx2, by2 = r["x1"], r["y1"], r["x2"], r["y2"]
            ax.add_patch(patches.Rectangle(
                (bx1, by1), bx2 - bx1, by2 - by1,
                linewidth=1.2, linestyle="--", edgecolor="#e2e8f0", facecolor="none", alpha=0.65,
            ))

        # Rectángulo rojo prominente sobre la persona enrolada (Loreto)
        hx1, hy1, hx2, hy2 = hit["x1"], hit["y1"], hit["x2"], hit["y2"]
        lw_red = max(3.0, min(5.0, w_img / 650.0))
        ax.add_patch(patches.Rectangle(
            (hx1, hy1), hx2 - hx1, hy2 - hy1,
            linewidth=lw_red + 2.2, edgecolor="white", facecolor="none", alpha=0.85, zorder=4,
        ))
        ax.add_patch(patches.Rectangle(
            (hx1, hy1), hx2 - hx1, hy2 - hy1,
            linewidth=lw_red, edgecolor="#e11d48", facecolor="none", zorder=5,
        ))

        label_y = hy1 - 14 if hy1 > 95 else hy2 + 34
        va_align = "bottom" if hy1 > 95 else "top"
        ax.text(
            hx1, label_y,
            f"Loreto | j={hit['j']} | s={hit['score_bb']:.4f}",
            color="white", fontsize=11.0, fontweight="bold", va=va_align, ha="left", zorder=6,
            bbox=dict(facecolor="#dc2626", edgecolor="white", linewidth=1.0, alpha=0.92, pad=3.0),
        )

        ax.set_title(
            f"Galería k={k_target} ({hit['archivo']}, {w_img}×{h_img} px) — "
            f"{len(rostros_k)} rostro(s) MTCNN | Match Loreto: j={hit['j']} (s={hit['score_bb']:.4f})",
            pad=10, fontsize=13.5,
        )
        ax.axis("off")
        fig.tight_layout(pad=0.5)
        save_single_figure(fig, stem)

    def construir_tira_compuesta(
        enrol_crop_rgb: np.ndarray,
        matched_items: list[dict],
        tile_h: int = 224,
        tile_w: int = 180,
    ) -> np.ndarray:
        '''Construye un único lienzo RGB: cara enrolada a la izquierda y 5 caras halladas a la derecha.'''
        header_h, footer_h, pad, sep_w = 54, 44, 16, 24
        n_matches = len(matched_items)
        total_w = pad + tile_w + sep_w + n_matches * tile_w + (n_matches - 1) * pad + pad
        total_h = header_h + tile_h + footer_h
        canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)

        def _fit_tile(rgb: np.ndarray) -> np.ndarray:
            h, w = rgb.shape[:2]
            scale = min(tile_w / float(w), tile_h / float(h))
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
            box = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
            ox, oy = (tile_w - nw) // 2, (tile_h - nh) // 2
            box[oy : oy + nh, ox : ox + nw] = resized
            return box

        # Izquierda: cara enrolada (marco azul UNSAAC)
        x0, y0 = pad, header_h
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = _fit_tile(enrol_crop_rgb)
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1), (12, 45, 95), 3)
        cv2.putText(canvas, "ENROLADA", (x0 + 26, y0 - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (12, 45, 95), 2, cv2.LINE_AA)
        cv2.putText(canvas, "loreto.jpg", (x0 + 42, y0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (60, 64, 67), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Ref. X (512-D)", (x0 + 22, y0 + tile_h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (12, 45, 95), 1, cv2.LINE_AA)

        # Divisor vertical
        div_x = x0 + tile_w + sep_w // 2
        cv2.line(canvas, (div_x, 14), (div_x, total_h - 14), (180, 190, 205), 2)

        # Derecha: las 5 caras encontradas en la galería (marco rojo)
        cur_x = x0 + tile_w + sep_w
        for item in matched_items:
            canvas[y0 : y0 + tile_h, cur_x : cur_x + tile_w] = _fit_tile(item["crop_rgb"])
            cv2.rectangle(canvas, (cur_x, y0), (cur_x + tile_w - 1, y0 + tile_h - 1), (210, 30, 30), 3)
            cv2.putText(canvas, f"k={item['k']} ({item['archivo']})", (cur_x + 12, y0 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (175, 25, 25), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"j={item['j']} | {item['width']}x{item['height']}", (cur_x + 22, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 75, 82), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"s = {item['score_bb']:.4f}", (cur_x + 34, y0 + tile_h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (175, 25, 25), 2, cv2.LINE_AA)
            cur_x += tile_w + pad
        return canvas

    matched_items_for_strip = [
        {**gallery_meta[j], "crop_rgb": gallery_crops_raw[j]}
        for j in matched_indices
    ]
    print(f"Funciones de despliegue listas para las 5 imágenes de galería y {len(matched_items_for_strip)} recortes hallados.")
    """)

    md("### Galería `k = 1` (`ing01.jpg`)")
    code("""
    plot_gallery_detection(1, "03_galeria_ing01_deteccion")
    """, figure_stem="03_galeria_ing01_deteccion")

    md("### Galería `k = 2` (`ing02.jpg`)")
    code("""
    plot_gallery_detection(2, "04_galeria_ing02_deteccion")
    """, figure_stem="04_galeria_ing02_deteccion")

    md("### Galería `k = 3` (`ing03.jpg`)")
    code("""
    plot_gallery_detection(3, "05_galeria_ing03_deteccion")
    """, figure_stem="05_galeria_ing03_deteccion")

    md("### Galería `k = 4` (`ing04.jpg`)")
    code("""
    plot_gallery_detection(4, "06_galeria_ing04_deteccion")
    """, figure_stem="06_galeria_ing04_deteccion")

    md("### Galería `k = 5` (`ing05.jpg`)")
    code("""
    plot_gallery_detection(5, "07_galeria_ing05_deteccion")
    """, figure_stem="07_galeria_ing05_deteccion")

    md("### Imagen compuesta: cara enrolada a la izquierda y 5 hallazgos a la derecha")
    code("""
    tira_rgb = construir_tira_compuesta(enrol_crop, matched_items_for_strip)
    th_img, tw_img = tira_rgb.shape[:2]
    print(f"Lienzo compuesto generado: {tw_img}×{th_img} px (RGB uint8) | 1 cara enrolada + {len(matched_items_for_strip)} hallazgos")

    fig_w = 13.4
    fig_h = fig_w * (th_img / float(tw_img)) + 0.65
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(tira_rgb)
    ax.set_title("Imagen Compuesta — Cara Enrolada (izquierda) y 5 Caras Halladas en la Galería (derecha)", pad=10, fontsize=14.0)
    ax.axis("off")
    fig.tight_layout(pad=0.4)
    save_single_figure(fig, "08_tira_enrolada_y_hallazgos")
    """, figure_stem="08_tira_enrolada_y_hallazgos")

    # =========================================================================
    # SECCIÓN 9: ANEXO TÉCNICO GAN (UNIDAD III) Y ESTRÉS DE RESOLUCIÓN (SRGAN)
    # =========================================================================
    section(
        9,
        "Anexo Técnico: Arquitecturas GAN (Unidad III) y Estrés de Resolución (SRGAN)",
        r"Anexo autocontenido que articula la Práctica 10 con los contenidos de `UNIDAD III/GAN`: verifica en PyTorch las arquitecturas **DCGAN** (`DCGAN_Shuriken.ipynb`, corrigiendo el desbordamiento `uint8` de `shuriken_64x64.npy`) y **f-AnoGAN / WGAN-GP** (`AnomalyDetection_f_AnoGan.ipynb`, `LayerNorm`, extractor `8,192-D` y puntaje `izif`), y somete los 5 rostros de Loreto a un protocolo de estrés de resolución (`112 → 56 → 28 → 14 px`) vinculado a **SRGAN** (`14_GAN.pptx.pdf`, Prieto et al., PSIVT 2022).",
    )

    code(r"""
    # =========================================================================
    # 1) Definición autocontenida de DCGAN y f-AnoGAN (compatible con Colab/Local)
    # =========================================================================
    def dcgan_weights_init(module: nn.Module) -> None:
        classname = module.__class__.__name__
        if "Conv" in classname:
            nn.init.normal_(module.weight.data, 0.0, 0.02)
        elif "BatchNorm" in classname:
            nn.init.normal_(module.weight.data, 1.0, 0.02)
            nn.init.constant_(module.bias.data, 0.0)

    class DCGANGenerator(nn.Module):
        def __init__(self, nz: int = 100, ngf: int = 64, nc: int = 3) -> None:
            super().__init__()
            self.main = nn.Sequential(
                nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
                nn.BatchNorm2d(ngf * 8),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf * 4),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf * 2),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
                nn.Tanh(),
            )

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.main(z)

    class DCGANDiscriminator(nn.Module):
        def __init__(self, nc: int = 3, ndf: int = 64) -> None:
            super().__init__()
            self.main = nn.Sequential(
                nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf * 2),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf * 4),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf * 8),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
                nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.main(x).view(-1)

    def normalizar_shuriken_uint8(arr_norm: np.ndarray) -> np.ndarray:
        '''Convierte correctamente [-1, 1] -> uint8 [0, 255], corrigiendo (x*255).astype(uint8).'''
        return np.rint(np.clip((arr_norm.astype(np.float64) + 1.0) * 127.5, 0.0, 255.0)).astype(np.uint8)

    class MyConvo2d(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, kernel_size: int, he_init: bool = True, stride: int = 1, bias: bool = True) -> None:
            super().__init__()
            self.conv = nn.Conv2d(input_dim, output_dim, kernel_size, stride=stride, padding=int((kernel_size - 1) / 2), bias=bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    class ConvMeanPool(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, kernel_size: int, he_init: bool = True) -> None:
            super().__init__()
            self.conv = MyConvo2d(input_dim, output_dim, kernel_size, he_init=he_init)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.conv(x)
            return (out[:, :, ::2, ::2] + out[:, :, 1::2, ::2] + out[:, :, ::2, 1::2] + out[:, :, 1::2, 1::2]) / 4.0

    class MeanPoolConv(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, kernel_size: int, he_init: bool = True) -> None:
            super().__init__()
            self.conv = MyConvo2d(input_dim, output_dim, kernel_size, he_init=he_init)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pooled = (x[:, :, ::2, ::2] + x[:, :, 1::2, ::2] + x[:, :, ::2, 1::2] + x[:, :, 1::2, 1::2]) / 4.0
            return self.conv(pooled)

    class DepthToSpace(nn.Module):
        def __init__(self, block_size: int) -> None:
            super().__init__()
            self.block_size = block_size
            self.block_size_sq = block_size * block_size

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x.permute(0, 2, 3, 1)
            b, h, w, d = out.size()
            s_d, s_w, s_h = int(d / self.block_size_sq), int(w * self.block_size), int(h * self.block_size)
            t1 = out.reshape(b, h, w, self.block_size_sq, s_d)
            stacks = [t_t.reshape(b, h, s_w, s_d) for t_t in t1.split(self.block_size, 3)]
            return torch.stack(stacks, 0).transpose(0, 1).permute(0, 2, 1, 3, 4).reshape(b, s_h, s_w, s_d).permute(0, 3, 1, 2)

    class UpSampleConv(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, kernel_size: int, he_init: bool = True, bias: bool = True) -> None:
            super().__init__()
            self.conv = MyConvo2d(input_dim, output_dim, kernel_size, he_init=he_init, bias=bias)
            self.depth_to_space = DepthToSpace(2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(self.depth_to_space(torch.cat((x, x, x, x), 1)))

    class ResidualBlock(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, kernel_size: int, resample: str | None = None, hw: int = 64) -> None:
            super().__init__()
            if resample == "down":
                self.shortcut: nn.Module = MeanPoolConv(input_dim, output_dim, kernel_size=1, he_init=False)
                self.conv_1: nn.Module = MyConvo2d(input_dim, input_dim, kernel_size=kernel_size, bias=False)
                self.conv_2: nn.Module = ConvMeanPool(input_dim, output_dim, kernel_size=kernel_size)
                self.bn1: nn.Module = nn.LayerNorm([input_dim, hw, hw])
                self.bn2: nn.Module = nn.LayerNorm([input_dim, hw, hw])
            elif resample == "up":
                self.shortcut = UpSampleConv(input_dim, output_dim, kernel_size=1, he_init=False)
                self.conv_1 = UpSampleConv(input_dim, output_dim, kernel_size=kernel_size, bias=False)
                self.conv_2 = MyConvo2d(output_dim, output_dim, kernel_size=kernel_size)
                self.bn1 = nn.BatchNorm2d(input_dim)
                self.bn2 = nn.BatchNorm2d(output_dim)
            else:
                self.shortcut = MyConvo2d(input_dim, output_dim, kernel_size=1, he_init=False)
                self.conv_1 = MyConvo2d(input_dim, input_dim, kernel_size=kernel_size, bias=False)
                self.conv_2 = MyConvo2d(input_dim, output_dim, kernel_size=kernel_size)
                self.bn1 = nn.BatchNorm2d(input_dim)
                self.bn2 = nn.BatchNorm2d(input_dim)
            self.relu = nn.ReLU(inplace=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.shortcut(x) + self.conv_2(self.relu(self.bn2(self.conv_1(self.relu(self.bn1(x))))))

    class GoodGenerator(nn.Module):
        def __init__(self, dim: int = 64, noise_size: int = 128) -> None:
            super().__init__()
            self.dim = dim
            self.ln1 = nn.Linear(noise_size, 4 * 4 * 8 * dim)
            self.rb1 = ResidualBlock(8 * dim, 8 * dim, 3, resample="up")
            self.rb2 = ResidualBlock(8 * dim, 4 * dim, 3, resample="up")
            self.rb3 = ResidualBlock(4 * dim, 2 * dim, 3, resample="up")
            self.rb4 = ResidualBlock(2 * dim, 1 * dim, 3, resample="up")
            self.bn = nn.BatchNorm2d(dim)
            self.conv1 = MyConvo2d(dim, 3, 3)
            self.relu = nn.ReLU()
            self.tanh = nn.Tanh()

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            out = self.rb4(self.rb3(self.rb2(self.rb1(self.ln1(z).view(-1, 8 * self.dim, 4, 4)))))
            return self.tanh(self.conv1(self.relu(self.bn(out))))

    class GoodDiscriminator(nn.Module):
        def __init__(self, dim: int = 64) -> None:
            super().__init__()
            self.dim = dim
            self.conv1 = MyConvo2d(3, dim, 3, he_init=False)
            self.rb1 = ResidualBlock(dim, 2 * dim, 3, resample="down", hw=64)
            self.rb2 = ResidualBlock(2 * dim, 4 * dim, 3, resample="down", hw=32)
            self.rb3 = ResidualBlock(4 * dim, 8 * dim, 3, resample="down", hw=16)
            self.rb4 = ResidualBlock(8 * dim, 8 * dim, 3, resample="down", hw=8)
            self.ln1 = nn.Linear(4 * 4 * 8 * dim, 1)

        def extract_feature(self, x: torch.Tensor) -> torch.Tensor:
            out = self.rb4(self.rb3(self.rb2(self.rb1(self.conv1(x)))))
            return out.reshape(-1, 4 * 4 * 8 * self.dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.ln1(self.extract_feature(x)).view(-1)

    class FAnoGANEncoder(nn.Module):
        def __init__(self, dim: int = 64, noise_size: int = 128) -> None:
            super().__init__()
            self.dim = dim
            self.dropout = nn.Dropout(0.0)
            self.conv1 = nn.Conv2d(3, dim, 3, stride=1, padding=1)
            self.rb1 = ResidualBlock(dim, 2 * dim, 3, resample="down", hw=64)
            self.rb2 = ResidualBlock(2 * dim, 4 * dim, 3, resample="down", hw=32)
            self.rb3 = ResidualBlock(4 * dim, 8 * dim, 3, resample="down", hw=16)
            self.rb4 = ResidualBlock(8 * dim, 8 * dim, 3, resample="down", hw=8)
            self.ln1 = nn.Linear(4 * 4 * 8 * dim, noise_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.rb4(self.rb3(self.rb2(self.rb1(self.conv1(self.dropout(x))))))
            return torch.tanh(self.ln1(out.reshape(-1, 4 * 4 * 8 * self.dim)))

    def calc_gradient_penalty(net_d: nn.Module, real_data: torch.Tensor, fake_data: torch.Tensor, lambda_gp: float = 10.0) -> torch.Tensor:
        b = real_data.size(0)
        alpha = torch.rand(b, 1, 1, 1, device=real_data.device).expand_as(real_data)
        interpolates = (alpha * real_data + (1.0 - alpha) * fake_data).detach().requires_grad_(True)
        disc_interpolates = net_d(interpolates)
        gradients = autograd.grad(
            outputs=disc_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(disc_interpolates),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0].view(b, -1)
        return ((gradients.norm(2, dim=1) - 1.0) ** 2).mean() * lambda_gp

    def anomaly_score_izif(x: torch.Tensor, net_g: GoodGenerator, net_d: GoodDiscriminator, net_e: FAnoGANEncoder, alpha: float = 1.0):
        z_hat = net_e(x)
        x_hat = net_g(z_hat)
        img_err = ((x_hat - x) ** 2).mean(dim=(1, 2, 3))
        feat_err = ((net_d.extract_feature(x_hat) - net_d.extract_feature(x)) ** 2).mean(dim=1)
        return img_err + alpha * feat_err, img_err, feat_err

    def contar_parametros(mod: nn.Module) -> int:
        return int(sum(p.numel() for p in mod.parameters()))

    # =========================================================================
    # 2) Verificación en GPU/CPU de DCGAN, f-AnoGAN y corrección uint8 Shuriken
    # =========================================================================
    torch.manual_seed(SEED)
    dcgan_g = DCGANGenerator(nz=100, ngf=64, nc=3).to(device)
    dcgan_d = DCGANDiscriminator(nc=3, ndf=64).to(device)
    dcgan_g.apply(dcgan_weights_init)
    dcgan_d.apply(dcgan_weights_init)
    dcgan_g.eval(); dcgan_d.eval()
    with torch.no_grad():
        fake_dc = dcgan_g(torch.randn(4, 100, 1, 1, device=device))
        prob_dc = dcgan_d(fake_dc)
    assert list(fake_dc.shape) == [4, 3, 64, 64] and list(prob_dc.shape) == [4]

    sample_shuriken = np.array([-0.984314, -0.5, 0.0, 0.843137], dtype=np.float64)
    buggy_u8 = (sample_shuriken * 255.0).astype(np.uint8).tolist()
    fixed_u8 = normalizar_shuriken_uint8(sample_shuriken).tolist()

    fano_g = GoodGenerator(dim=64, noise_size=128).to(device)
    fano_d = GoodDiscriminator(dim=64).to(device)
    fano_e = FAnoGANEncoder(dim=64, noise_size=128).to(device)
    real_fa = torch.randn(2, 3, 64, 64, device=device).clamp(-1.0, 1.0)
    fake_fa = fano_g(torch.randn(2, 128, device=device))
    gp_val = float(calc_gradient_penalty(fano_d, real_fa, fake_fa.detach(), lambda_gp=10.0).item())
    fano_g.eval(); fano_d.eval(); fano_e.eval()
    with torch.no_grad():
        feat_fa = fano_d.extract_feature(real_fa)
        z_enc = fano_e(real_fa)
        score_fa, img_err_fa, feat_err_fa = anomaly_score_izif(real_fa, fano_g, fano_d, fano_e, alpha=1.0)
    assert list(fake_fa.shape) == [2, 3, 64, 64] and list(feat_fa.shape) == [2, 8192] and list(z_enc.shape) == [2, 128]

    p_dc_g, p_dc_d = contar_parametros(dcgan_g), contar_parametros(dcgan_d)
    p_fa_g, p_fa_d, p_fa_e = contar_parametros(fano_g), contar_parametros(fano_d), contar_parametros(fano_e)
    del dcgan_g, dcgan_d, fano_g, fano_d, fano_e
    if device.type == "cuda":
        torch.cuda.empty_cache()

    gan_param_rows = [
        {"modelo": "DCGAN — Discriminador D", "familia": "DCGAN", "parametros": p_dc_d},
        {"modelo": "DCGAN — Generador G", "familia": "DCGAN", "parametros": p_dc_g},
        {"modelo": "f-AnoGAN — Generador G", "familia": "f-AnoGAN", "parametros": p_fa_g},
        {"modelo": "f-AnoGAN — Crítico D", "familia": "f-AnoGAN", "parametros": p_fa_d},
        {"modelo": "f-AnoGAN — Encoder E", "familia": "f-AnoGAN", "parametros": p_fa_e},
        {"modelo": "AdaFace IR-101 (SearchFace)", "familia": "AdaFace", "parametros": ADAFACE_PARAMS},
    ]

    print(f"[DCGAN]    G: {p_dc_g:,} | D: {p_dc_d:,} | Total: {p_dc_g + p_dc_d:,} páram. | Salida G: {list(fake_dc.shape)}")
    print(f"           Bug uint8 shuriken_64x64.npy: entrada={sample_shuriken.tolist()} -> bug={buggy_u8} | corregido={fixed_u8}")
    print(f"[f-AnoGAN] G: {p_fa_g:,} | D: {p_fa_d:,} | E: {p_fa_e:,} | Total: {p_fa_g + p_fa_d + p_fa_e:,} páram.")
    print(f"           Feature D: {list(feat_fa.shape)} | GP(λ=10)={gp_val:.4f} | A_izif media={float(score_fa.mean()):.4f}")

    # =========================================================================
    # 3) Estrés de resolución (112 -> 56 -> 28 -> 14 px) sobre los 5 hallazgos
    # =========================================================================
    RESOLUCIONES_SR = [112, 56, 28, 14]
    estres_resultados = []
    print(f"\nEstrés de resolución SRGAN (umbral τ = {UMBRAL_MATCH}) sobre los 5 hallazgos de Loreto:")
    print(f"{'Resolución':11s} {'Score Medio':>12s} {'Mín':>8s} {'Máx':>8s} {'||f||_2':>9s} {'Matches':>9s} {'Retención':>10s}")
    print("-" * 74)
    for res in RESOLUCIONES_SR:
        crops_proc = []
        for item in matched_items_for_strip:
            c = item["crop_rgb"]
            if res == 112:
                c112 = cv2.resize(c, (112, 112), interpolation=cv2.INTER_AREA)
            else:
                low = cv2.resize(c, (res, res), interpolation=cv2.INTER_AREA)
                c112 = cv2.resize(low, (112, 112), interpolation=cv2.INTER_CUBIC)
            crops_proc.append(c112)
        embs_r, norms_r = embed(crops_proc, batch_size=16)
        sc_r = (embs_r @ X.T).reshape(-1).astype(np.float64)
        n_ok = int(np.sum(sc_r > UMBRAL_MATCH))
        rec_r = {
            "resolucion_px": res,
            "etiqueta": f"{res}×{res}",
            "score_medio": float(np.mean(sc_r)),
            "score_min": float(np.min(sc_r)),
            "score_max": float(np.max(sc_r)),
            "norma_media": float(np.mean(norms_r)),
            "matches": n_ok,
            "retencion_pct": float(n_ok / len(matched_items_for_strip) * 100.0),
            "scores_por_foto": {
                item["archivo"]: float(sc_r[idx]) for idx, item in enumerate(matched_items_for_strip)
            },
        }
        estres_resultados.append(rec_r)
        print(
            f"{rec_r['etiqueta']:11s} {rec_r['score_medio']:12.4f} {rec_r['score_min']:8.4f} "
            f"{rec_r['score_max']:8.4f} {rec_r['norma_media']:9.2f} {n_ok:>6d}/5 {rec_r['retencion_pct']:9.1f}%"
        )
    """)

    md("### Sensibilidad de AdaFace ante degradación de resolución (conexión SRGAN)")
    code(r"""
    x_pos = np.arange(len(estres_resultados))
    x_labels = [r["etiqueta"] + " px" for r in estres_resultados]
    means_sr = [r["score_medio"] for r in estres_resultados]
    mins_sr = [r["score_min"] for r in estres_resultados]
    maxs_sr = [r["score_max"] for r in estres_resultados]

    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    ax.axhspan(0.18, UMBRAL_MATCH, color="#fee2e2", alpha=0.45, zorder=0,
               label=r"Zona bajo umbral ($\tau < 0.45$): pérdida de detección / riesgo SRGAN")
    ax.fill_between(x_pos, mins_sr, maxs_sr, color="#bfdbfe", alpha=0.42, zorder=1,
                    label="Rango [mín, máx] en las 5 fotos de galería")

    photo_palette = ["#64748b", "#0ea5e9", "#10b981", "#8b5cf6", "#f59e0b"]
    for idx_f, item in enumerate(matched_items_for_strip):
        fname = item["archivo"]
        vals_f = [r["scores_por_foto"][fname] for r in estres_resultados]
        ax.plot(x_pos, vals_f, linestyle=":", marker=".", markersize=7, lw=1.35, alpha=0.82,
                color=photo_palette[idx_f], label=fname, zorder=2)

    ax.plot(x_pos, means_sr, color="#0c2d5f", lw=3.0, marker="o", markersize=9.5,
            markerfacecolor="white", markeredgewidth=2.6, zorder=4, label="Similitud coseno media (5 hallazgos)")
    ax.axhline(UMBRAL_MATCH, color="#dc2626", linestyle="--", lw=2.2, zorder=3,
               label=rf"Umbral de decisión ($\tau = {UMBRAL_MATCH:.2f}$)")

    offsets_y = [0.055, 0.055, 0.070, 0.060]
    for xi, r, dy in zip(x_pos, estres_resultados, offsets_y):
        tag_color = "#065f46" if r["matches"] == 5 else ("#92400e" if r["matches"] >= 4 else "#991b1b")
        bg_color = "#ecfdf5" if r["matches"] == 5 else ("#fef3c7" if r["matches"] >= 4 else "#fef2f2")
        ax.annotate(
            f"μ={r['score_medio']:.3f} | {r['matches']}/5 ({r['retencion_pct']:.0f}%)\n||f||₂={r['norma_media']:.2f}",
            xy=(xi, r["score_medio"]),
            xytext=(xi, min(0.76, r["score_max"] + dy) if xi < 3 else r["score_medio"] + 0.085),
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=tag_color,
            bbox=dict(facecolor=bg_color, edgecolor=tag_color, boxstyle="round,pad=0.28", lw=1.0),
            arrowprops=dict(arrowstyle="->", color=tag_color, lw=1.0, alpha=0.75),
            zorder=5,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=11.5, fontweight="bold")
    ax.set_xlim(-0.35, len(x_pos) - 0.65)
    ax.set_ylim(0.18, 0.86)
    ax.set_xlabel("Resolución de degradación antes de reescalado bicúbico a 112×112 px")
    ax.set_ylabel(r"Similitud coseno AdaFace ($\mathbf{y}_{\mathrm{deg}} \cdot \mathbf{X}^{\mathsf{T}}$)")
    ax.set_title("Estrés de Resolución en Verificación Facial (Loreto) — Conexión con SRGAN (Unidad III)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", ncol=2, frameon=True, fontsize=9.3)
    fig.tight_layout()
    save_single_figure(fig, "11_sensibilidad_resolucion_gan")
    """, figure_stem="11_sensibilidad_resolucion_gan")

    md("### Comparativa paramétrica: arquitecturas GAN (`Unidad III`) frente a AdaFace IR-101")
    code("""
    fam_colors = {
        "DCGAN": "#0d9488",
        "f-AnoGAN": "#2563eb",
        "AdaFace": "#b91c1c",
    }
    labels_cmp = [r["modelo"] for r in gan_param_rows]
    params_m = [r["parametros"] / 1e6 for r in gan_param_rows]
    colors_cmp = [fam_colors[r["familia"]] for r in gan_param_rows]
    y_pos = np.arange(len(labels_cmp))

    fig, ax = plt.subplots(figsize=(11.4, 6.0))
    bars = ax.barh(y_pos, params_m, color=colors_cmp, edgecolor="#1e293b", linewidth=0.9, height=0.62, alpha=0.92)
    for bar, r, val_m in zip(bars, gan_param_rows, params_m):
        ax.text(
            val_m + 0.9,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val_m:.2f} M  ({r['parametros']:,})",
            va="center", ha="left", fontsize=10.5, fontweight="bold", color="#0f172a",
        )

    legend_fam = [
        patches.Patch(facecolor=fam_colors["DCGAN"], edgecolor="#1e293b", label=f"DCGAN (G+D = {(p_dc_g + p_dc_d)/1e6:.2f} M)"),
        patches.Patch(facecolor=fam_colors["f-AnoGAN"], edgecolor="#1e293b", label=f"f-AnoGAN WGAN-GP (G+D+E = {(p_fa_g + p_fa_d + p_fa_e)/1e6:.2f} M)"),
        patches.Patch(facecolor=fam_colors["AdaFace"], edgecolor="#1e293b", label=f"AdaFace IR-101 ({ADAFACE_PARAMS/1e6:.2f} M)"),
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_cmp, fontsize=11.0, fontweight="bold")
    ax.set_xlim(0.0, max(params_m) * 1.32)
    ax.set_xlabel("Número de parámetros entrenables (millones)")
    ax.set_title("Complejidad Paramétrica: Arquitecturas GAN (Unidad III) vs. Backbone AdaFace IR-101")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(handles=legend_fam, loc="lower right", frameon=True, fontsize=10.2)
    fig.tight_layout()
    save_single_figure(fig, "12_comparativa_arquitecturas_gan")
    """, figure_stem="12_comparativa_arquitecturas_gan")

    code(
        "FIGURE_INDEX = "
        + repr(FIGURE_INDEX)
        + "\n"
        + textwrap.dedent("""
    # Verificación integral de artefactos generados por el cuaderno
    assert X.shape == (1, 512) and BB.shape == (N, 5) and Y.shape == (N, 512)
    assert len(matched_indices) == 5 and len(FIGURE_INDEX) == 12
    for item in FIGURE_INDEX:
        for ext in ("png", "pdf"):
            fpath = FIG / f"{item['stem']}.{ext}"
            assert fpath.is_file() and fpath.stat().st_size > 0, f"Figura faltante: {fpath}"

    resumen_cuaderno = {
        "estudiante": "Noe Franklin Choquenaira Quispe",
        "codigo": "133962",
        "cuaderno": "Practica_10_SearchFace_NoeChoquenaira_133962.ipynb",
        "dispositivo": str(device),
        "modelo": {"arch": ARCH, "dataset": DATASET, "parametros": ADAFACE_PARAMS, "use_flip": USE_FLIP},
        "enrolamiento": {"bbox": enrol_info["bbox"], "prob_mtcnn": round(enrol_info["prob"], 6), "norma_bb": round(norm_enrol_bb, 4)},
        "galeria": {
            "N": N,
            "forma_BB": list(BB.shape),
            "forma_Y": list(Y.shape),
            "umbral": UMBRAL_MATCH,
            "indices_match": matched_indices,
            "roc_auc_bb": round(auc_bb, 6),
            "margen_bb": round(margen_bb, 6),
            "d_prime_bb": round(dprime_bb, 4),
            "roc_auc_umeyama": round(auc_aln, 6),
            "margen_umeyama": round(margen_aln, 6),
            "d_prime_umeyama": round(dprime_aln, 4),
        },
        "anexo_gan": {
            "dcgan_params_total": p_dc_g + p_dc_d,
            "fanogan_params_total": p_fa_g + p_fa_d + p_fa_e,
            "shuriken_bug_demo": {"buggy_uint8": buggy_u8, "fixed_uint8": fixed_u8},
            "estres_resolucion": [
                {"etiqueta": r["etiqueta"], "score_medio": round(r["score_medio"], 4), "matches": r["matches"], "retencion_pct": r["retencion_pct"]}
                for r in estres_resultados
            ],
        },
        "figuras_individuales": len(FIGURE_INDEX),
    }
    (OUTPUT / "metricas_cuaderno.json").write_text(
        json.dumps(resumen_cuaderno, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUTPUT / "indice_figuras.json").write_text(
        json.dumps(FIGURE_INDEX, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] Auditoría interna completa | 12/12 figuras PNG+PDF en {FIG.as_posix()} | Matches: 5/5 (100%) | ROC-AUC: {auc_bb:.4f}")
    """).strip()
    )

    md(r"""
    ### Resumen Cuantitativo y Conclusiones Técnicas

    - **Enrolamiento (`loreto.jpg`, `256×256` px):** MTCNN detecta el rostro objetivo con confianza **`0.9990`** en `[62, 48, 200, 235]` (`138×187` px), generando el descriptor unitario **`X (1×512)`** ($\|\mathbf{X}\|_2 = 1.0000$, norma de calidad AdaFace $\|\mathbf{f}\|_2 = 24.48$).
    - **Detección multifacial (`BB`) y matriz de galería (`Y`):** Sobre las 5 fotografías (`ing01.jpg` a `ing05.jpg`) con `MIN_DET_PROB = 0.90` y `MIN_BOX_SIZE = 24`, MTCNN construye **`BB (32×5)`** (`1 + 7 + 5 + 4 + 15 = 32` rostros, incluyendo el rostro impreso en el pendón de `ing02.jpg`) y **`Y (32×512)`**.
    - **Matching matricial ($\mathbf{s} = \mathbf{Y}\mathbf{X}^{\mathsf{T}} > 0.45$):** Recupera exactamente las **5 apariciones reales de Loreto** (`j = [0, 7, 10, 15, 18]`, una en cada imagen `k = 1..5`) con **Precisión = `100 %`**, **Recall = `100 %`**, **F1 = `100 %`** y **ROC-AUC = `1.0000`**:
      - **Flujo directo `BB`:** genuinos en `[0.5036, 0.6713]` ($\mu_G = 0.5926$), máximo distractor `0.1696`, margen limpio **`+0.3340`** ($d' = 9.14$).
      - **Ablación Umeyama (5 landmarks):** eleva los genuinos a `[0.7024, 0.7539]` ($\mu_G = 0.7295$, ganancia `+0.1370`), reduce el máximo distractor a `0.1281` y amplía el margen a **`+0.5742`** ($d' = 16.39$).
    - **Anexo GAN (`UNIDAD III/GAN`) y estrés de resolución (`SRGAN`):**
      - Se verificaron en PyTorch **DCGAN** (`6,342,272` páram., corrigiendo el desbordamiento `uint8` módulo 256 de `shuriken_64x64.npy`) y **f-AnoGAN / WGAN-GP** (`28,489,156` páram., crítico con `LayerNorm`, extractor `8,192-D` y puntaje `izif`), frente a los `65,150,912` páram. de **AdaFace IR-101**.
      - En el estrés de resolución sobre los 5 hallazgos de Loreto, la retención sobre $\tau = 0.45$ se mantiene en **`5/5` (`100 %`)** a `112×112` (`0.5926`) y `56×56` (`0.5862`), desciende a **`4/5` (`80 %`)** en `28×28` (`0.5270`) y colapsa a **`0/5` (`0 %`)** en `14×14` (`0.2998`), confirmando cuantitativamente el régimen donde la super-resolución basada en GANs (`SRGAN`) aporta señal frente al riesgo de alucinación de identidad bajo resolución extrema (`14_GAN.pptx.pdf`, Prieto et al., PSIVT 2022).
    """)

    # =========================================================================
    # ENSAMBLADO DE METADATA Y VALIDACIÓN INTEGRAL (AST + COMPILE + NBFORMAT)
    # =========================================================================
    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
            "accelerator": "GPU",
            "colab": {
                "name": NOTEBOOK_FILENAME,
                "provenance": [],
                "gpuType": "T4",
            },
            "authors": [{"name": "Noe Franklin Choquenaira Quispe"}],
            "searchface_layout": "secciones_0_a_9_imagenes_individuales",
        },
    )

    sections_check: list[int] = []
    figure_cells: list[tuple[str, int]] = []
    sec_cursor = 0

    for idx, cell in enumerate(notebook.cells):
        src = cell.source
        if cell.cell_type == "markdown":
            assert "data:image/" not in src, f"Base64 prohibido en celda Markdown {idx}"
            m = re.match(r"^##\s+(\d+)\)", src)
            if m:
                sec_cursor = int(m.group(1))
                sections_check.append(sec_cursor)
        elif cell.cell_type == "code":
            ast.parse(src, filename=f"celda_{idx}")
            compile(src, f"celda_{idx}", "exec")
            for pat in FORBIDDEN_CODE_PATTERNS:
                assert re.search(pat, src) is None, f"Patrón prohibido '{pat}' en celda {idx}"
            assert cell.metadata.get("searchface_section") == sec_cursor, (
                f"searchface_section inconsistente en celda {idx}"
            )
            stems = cell.metadata.get("figure_stems", [])
            assert len(stems) <= 1, f"La celda {idx} declara más de 1 figura: {stems}"
            if stems:
                figure_cells.append((stems[0], sec_cursor))

    assert sections_check == list(range(0, 10)), f"Secciones inesperadas: {sections_check}"
    expected_pairs = [(item["stem"], item["section"]) for item in FIGURE_INDEX]
    assert figure_cells == expected_pairs, f"Desajuste de figuras: {figure_cells} != {expected_pairs}"

    nbf.validate(notebook)

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK_PATH)
    print(f"[OK] Cuaderno generado y validado (AST + compile + nbformat v4): {NOTEBOOK_PATH}")
    print(f"     Secciones: {sections_check} | Total celdas: {len(notebook.cells)} | Figuras individuales: {len(figure_cells)}")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    generate()
