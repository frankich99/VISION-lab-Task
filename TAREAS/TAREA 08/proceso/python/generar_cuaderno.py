"""Generador determinista del cuaderno Colab/Local FaceRecognition_AdaFace_completo.ipynb.

Construye el cuaderno completo de la Tarea 08 (Reconocimiento Facial 1:1 y 1:N y
Evaluación Biométrica con AdaFace y MTCNN) con redacción compacta y precisa (estilo
TAREA 05) y figuras individuales más grandes y estrictamente proporcionales:
- Portabilidad 100 % entre Google Colab (GPU T4) y ejecución local.
- Regla estricta de figuras individuales: cada celda visual produce y muestra
  exactamente UNA sola imagen o UN solo gráfico (1 figura = 1 panel), guardado en
  salidas_cuaderno/img/<nombre>.png y .pdf a 240 dpi.
- Cero imágenes base64 incrustadas en celdas Markdown y cero mosaicos/collages.
"""
from __future__ import annotations

import ast
from pathlib import Path
import textwrap

import nbformat as nbf

WORK = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = WORK / "colab" / "FaceRecognition_AdaFace_completo.ipynb"

FIGURE_INDEX = [
    {"stem": "01_input_a1_meryl1", "section": 3, "description": "Imagen de entrada A1 (Meryl Streep 1)"},
    {"stem": "02_crop_a1_meryl1", "section": 3, "description": "Rostro detectado y recortado A1 (Meryl Streep 1)"},
    {"stem": "03_input_a2_meryl2", "section": 3, "description": "Imagen de entrada A2 (Meryl Streep 2)"},
    {"stem": "04_crop_a2_meryl2", "section": 3, "description": "Rostro detectado y recortado A2 (Meryl Streep 2)"},
    {"stem": "05_input_b1_arturo", "section": 3, "description": "Imagen de entrada B1 (Arturo Vidal)"},
    {"stem": "06_crop_b1_arturo", "section": 3, "description": "Rostro detectado y recortado B1 (Arturo Vidal)"},
    {"stem": "07_orl_matriz_similitud", "section": 4, "description": "Matriz de similitud coseno Z = X X^T en ORL (400x400)"},
    {"stem": "08_orl_curva_roc", "section": 4, "description": "Curva ROC biométrica en ORL"},
    {"stem": "09_orl_distribuciones", "section": 4, "description": "Distribuciones de scores genuinos e impostores en ORL"},
    {"stem": "10_orl_fmr_fnmr", "section": 4, "description": "Curvas de error FMR y FNMR frente al umbral en ORL"},
    {"stem": "11_orl_curva_det", "section": 4, "description": "Curva DET en escala log-log para ORL"},
    {"stem": "12_arlq_matriz_similitud", "section": 5, "description": "Matriz de similitud coseno Z = X X^T en AR-LQ (3600x3600)"},
    {"stem": "13_arlq_curva_roc", "section": 5, "description": "Curva ROC biométrica en AR-LQ"},
    {"stem": "14_arlq_distribuciones", "section": 5, "description": "Distribuciones de scores genuinos e impostores en AR-LQ"},
    {"stem": "15_arlq_fmr_fnmr", "section": 5, "description": "Curvas de error FMR y FNMR frente al umbral en AR-LQ"},
    {"stem": "16_arlq_curva_det", "section": 5, "description": "Curva DET en escala log-log para AR-LQ"},
    {"stem": "17_arlq_degradacion_condiciones", "section": 6, "description": "Rank-1 1:N por condición de calidad en AR-LQ frente a galería yy=01"},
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
        cleaned = textwrap.dedent(text).strip()
        cell = nbf.v4.new_code_cell(cleaned)
        cell.metadata["adaface_section"] = current_section
        if figure_stem is not None:
            cell.metadata["figure_stems"] = [figure_stem]
        cells.append(cell)

    # =========================================================================
    # CELDA 0: PORTADA INSTITUCIONAL (COMPACTA, ESTILO TAREA 05)
    # =========================================================================
    md(r"""
    # Tarea 08 · Reconocimiento Facial (1:1 y 1:N) con AdaFace y MTCNN
    **Visión por Computador — UNSAAC — 2026-II**

    **Estudiante:** Noe Franklin Choquenaira Quispe · **Código:** 133962  
    **Docente:** Mg. Hans Harley Ccacyahuillca Bejar

    Cuaderno autocontenido en **7 apartados** que desarrolla detección facial (**MTCNN**), extracción de descriptores unitarios de 512 dimensiones (**AdaFace `ir_101 / webface12m`**), verificación 1:1, identificación matricial 1:N y evaluación biométrica **PyEER** sobre **ORL** (400 imágenes) y **AR-LQ** (3,600 imágenes). Cada una de las **17 figuras** se muestra de forma individual inmediatamente debajo de su celda.

    Ejecute las celdas en orden (GPU T4 en Google Colab o entorno local). Si los archivos no existen en disco, en Colab se solicitará subir `merylstreep1.png`, `merylstreep2.png`, `arturovidal.png`, `ORL.zip` y `faces_ARLQ.zip`.
    """)

    # =========================================================================
    # SECCIÓN 1: CONFIGURACIÓN DEL ENTORNO, MTCNN Y ADAFACE
    # =========================================================================
    section(
        1,
        "Configuración del entorno, AdaFace y MTCNN",
        "Instala dependencias faltantes, carga `net.py` e inicializa **MTCNN** y **AdaFace `ir_101` (`webface12m`)** en GPU o CPU.",
    )

    code("""
    import importlib.metadata
    import importlib.util
    import logging
    import os
    from pathlib import Path
    import subprocess
    import sys
    import types
    import urllib.request
    import warnings

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore", message=".*IProgress not found.*")
    warnings.filterwarnings("ignore", message=".*Data has no positive values.*")
    warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

    if importlib.util.find_spec("facenet_pytorch") is None:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "facenet-pytorch==2.6.0", "--no-deps"
        ])

    required_packages = {
        "cv2": "opencv-python",
        "PIL": "Pillow",
        "pyeer": "pyeer",
        "seaborn": "seaborn",
        "huggingface_hub": "huggingface_hub",
        "matplotlib": "matplotlib",
    }
    missing_pkgs = [
        pkg for mod, pkg in required_packages.items()
        if importlib.util.find_spec(mod) is None
    ]
    if missing_pkgs:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

    # Compatibilidad para pyeer en Python 3.12+ (setuptools sin pkg_resources)
    if importlib.util.find_spec("pkg_resources") is None and "pkg_resources" not in sys.modules:
        _pkg_shim = types.ModuleType("pkg_resources")
        _pkg_shim.require = lambda name: [types.SimpleNamespace(version=importlib.metadata.version(name))]
        sys.modules["pkg_resources"] = _pkg_shim

    IN_COLAB = "google.colab" in sys.modules
    OUTPUT = Path("/content/salidas_cuaderno") if IN_COLAB else Path("salidas_cuaderno")
    FIG = OUTPUT / "img"
    DATA_DIR = OUTPUT / "datos"
    for _d in (OUTPUT, FIG, DATA_DIR):
        _d.mkdir(parents=True, exist_ok=True)

    NET_URL = "https://raw.githubusercontent.com/mk-minchul/AdaFace/master/net.py"
    net_candidates = [
        Path.cwd() / "net.py",
        Path.cwd().parent / "python" / "net.py",
        Path.cwd() / "proceso" / "python" / "net.py",
        OUTPUT / "net.py",
    ]
    net_path = next((p.resolve() for p in net_candidates if p.is_file()), None)
    if net_path is None:
        net_path = (OUTPUT / "net.py").resolve()
        urllib.request.urlretrieve(NET_URL, net_path)
    if str(net_path.parent) not in sys.path:
        sys.path.insert(0, str(net_path.parent))

    import huggingface_hub
    print(f"Entorno: {'Colab' if IN_COLAB else 'Local'} | net.py: {net_path.stat().st_size} B | hf_hub: {huggingface_hub.__version__} | Salidas: {OUTPUT.as_posix()}")
    """)

    code("""
    import fnmatch
    import json
    from pathlib import Path, PurePosixPath
    import random
    import time
    import zipfile

    import cv2
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageOps
    import torch
    import torch.nn.functional as Fnn

    from facenet_pytorch import MTCNN
    from huggingface_hub import hf_hub_download
    import net
    from pyeer.eer_info import get_eer_stats
    from pyeer.report import generate_eer_report

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # Tipografía amplia y figura inline más nítida y proporcional (estilo TAREA 05)
    plt.rcParams.update({
        "figure.dpi": 115,
        "font.size": 13,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    def save_single_figure(fig: plt.Figure, stem: str) -> None:
        \"\"\"Guarda una figura individual en PNG y PDF (240 dpi) y la muestra inline.\"\"\"
        non_cbar_axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
        assert len(non_cbar_axes) == 1, f"Se exige estrictamente 1 panel por figura, recibido: {len(non_cbar_axes)}"
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"{stem}.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
        plt.show()
        plt.close(fig)

    print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | OpenCV: {cv2.__version__}")
    """)

    code("""
    ARCH = "ir_101"
    DATASET = "webface12m"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    detector = MTCNN(keep_all=True, device=device)

    HF_REPO = "VishalMishraTss/AdaFace"
    CKPT_NAME = f"adaface_{ARCH.replace('_', '')}_{DATASET}.ckpt"
    local_ckpt_candidates = [
        Path.cwd() / CKPT_NAME,
        Path.cwd().parent / "modelos" / CKPT_NAME,
        Path.cwd() / "proceso" / "modelos" / CKPT_NAME,
        OUTPUT / CKPT_NAME,
    ]
    ckpt_found = next((p.resolve() for p in local_ckpt_candidates if p.is_file()), None)
    ckpt_path = str(ckpt_found) if ckpt_found is not None else hf_hub_download(repo_id=HF_REPO, filename=CKPT_NAME)

    model = net.build_model(ARCH)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd["state_dict"] if "state_dict" in sd else sd
    model_sd = {k[6:]: v for k, v in sd.items() if k.startswith("model.")}
    model.load_state_dict(model_sd, strict=True)
    model.eval().to(device)

    with torch.no_grad():
        _dummy_emb, _dummy_norm = model(torch.zeros(1, 3, 112, 112, device=device))
    assert _dummy_emb.shape == (1, 512) and _dummy_norm.shape == (1, 1)

    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"AdaFace {ARCH} ({DATASET}) | Dispositivo: {device} ({gpu_label}) | Parámetros: {sum(p.numel() for p in model.parameters()):,}")
    """)

    # =========================================================================
    # SECCIÓN 2: FUNCIONES BIOMÉTRICAS, DETECCIÓN, EMBEDDINGS Y GRÁFICOS
    # =========================================================================
    section(
        2,
        "Funciones de detección, embeddings y evaluación biométrica",
        r"Reúne la detección/alineamiento **MTCNN** (Umeyama a $112\times 112$), la extracción **AdaFace** por lotes (`INTER_AREA`, BGR en $[-1, 1]$, reflejo horizontal y norma unitaria $\|\mathbf{x}\|_2=1$) y los graficadores individuales proporcionales.",
    )

    code("""
    MIN_DET_PROB = 0.90
    MIN_BOX_SIZE = 32
    BATCH_SIZE = 64
    USE_FLIP = True

    ARCFACE_TEMPLATE = np.array([
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ], dtype=np.float32)

    def to_input(aligned_batch):
        \"\"\"Recortes RGB uint8 112x112 -> tensor AdaFace (BGR, [-1, 1], NCHW).\"\"\"
        arr = np.stack(aligned_batch).astype(np.float32)[:, :, :, ::-1]
        arr = ((arr / 255.0) - 0.5) / 0.5
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))

    @torch.no_grad()
    def embed(aligned_batch, batch_size=BATCH_SIZE):
        \"\"\"Recortes RGB 112x112 -> (embeddings [N, 512] L2-normalizados, normas de calidad [N]).\"\"\"
        feats, norms = [], []
        for i in range(0, len(aligned_batch), batch_size):
            x = to_input(aligned_batch[i:i + batch_size]).to(device)
            f, n = model(x)
            if USE_FLIP:
                f_flip, _ = model(torch.flip(x, dims=[3]))
                f = f + f_flip
            f = Fnn.normalize(f, dim=1)
            feats.append(f.float().cpu().numpy())
            norms.append(n.squeeze(1).float().cpu().numpy())
        if not feats:
            return np.zeros((0, 512), np.float32), np.zeros((0,), np.float32)
        return np.concatenate(feats), np.concatenate(norms)

    def load_rgb(path):
        \"\"\"Lee imagen respetando EXIF y devuelve arreglo RGB uint8.\"\"\"
        return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))

    def umeyama(src, dst):
        \"\"\"Transformación de similitud 2x3 por mínimos cuadrados (Umeyama, 1991).\"\"\"
        src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
        mu_s, mu_d = src.mean(0), dst.mean(0)
        sc, dc = src - mu_s, dst - mu_d
        U, D, Vt = np.linalg.svd(dc.T @ sc / len(src))
        S = np.eye(2)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            S[1, 1] = -1
        R = U @ S @ Vt
        scale = (D * np.diag(S)).sum() / ((sc ** 2).sum() / len(src))
        M = np.zeros((2, 3))
        M[:, :2] = scale * R
        M[:, 2] = mu_d - scale * R @ mu_s
        return M

    def align_face(rgb, landmarks5):
        \"\"\"Alinea el rostro sobre la plantilla ArcFace 112x112.\"\"\"
        M = umeyama(np.asarray(landmarks5, np.float64), ARCFACE_TEMPLATE)
        return cv2.warpAffine(rgb, M, (112, 112), borderValue=0.0)

    def detect_faces(rgb):
        \"\"\"Detecta rostros con MTCNN y devuelve cajas, confianza, landmarks y recortes alineados.\"\"\"
        boxes, probs, points = detector.detect(Image.fromarray(rgb), landmarks=True)
        out = []
        if boxes is None:
            return out
        for box, prob, lmk in zip(boxes, probs, points):
            if prob is None or prob < MIN_DET_PROB:
                continue
            if min(box[2] - box[0], box[3] - box[1]) < MIN_BOX_SIZE:
                continue
            out.append({
                "box": box.astype(float),
                "prob": float(prob),
                "landmarks": lmk.astype(float),
                "aligned": align_face(rgb, lmk),
            })
        return out

    def face_coordinates(Ao, which="largest", verbose=True):
        \"\"\"Devuelve (x1, x2, y1, y2) del rostro seleccionado en Ao.\"\"\"
        faces = detect_faces(Ao)
        if not faces:
            if verbose:
                print("no face detected")
            return None
        if which == "largest":
            areas = [(f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]) for f in faces]
            f = faces[int(np.argmax(areas))]
        else:
            f = faces[int(which)]
        h, w = Ao.shape[:2]
        x1, y1, x2, y2 = f["box"]
        x1, x2 = int(max(0, round(x1))), int(min(w, round(x2)))
        y1, y2 = int(max(0, round(y1))), int(min(h, round(y2)))
        if verbose:
            print(x1, x2, y1, y2)
        return x1, x2, y1, y2

    def facecrop(Ao, margin=0.0):
        \"\"\"Recorta el rostro de mayor área detectado por MTCNN (flujo docente).\"\"\"
        boxes, _ = detector.detect(Image.fromarray(Ao))
        if boxes is None:
            return None
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        x1, y1, x2, y2 = boxes[int(np.argmax(areas))]
        if margin:
            dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
            x1, y1, x2, y2 = x1 - dx, y1 - dy, x2 + dx, y2 + dy
        h, w = Ao.shape[:2]
        x1, x2 = int(max(0, round(x1))), int(min(w, round(x2)))
        y1, y2 = int(max(0, round(y1))), int(min(h, round(y2)))
        return Ao[y1:y2, x1:x2, :] if (x2 > x1 and y2 > y1) else None

    def dirfiles(img_path, img_ext):
        return fnmatch.filter(sorted(os.listdir(img_path)), img_ext)

    def fx_adaface(A, is_rgb=False, return_norm=False):
        \"\"\"Extrae embedding AdaFace (1, 512) desde imagen BGR (por defecto) o RGB.\"\"\"
        rgb = A if is_rgb else cv2.cvtColor(A, cv2.COLOR_BGR2RGB)
        crop = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA)
        emb, norms = embed([crop])
        return (emb, float(norms[0])) if return_norm else emb

    def image2embedding(image_path):
        return fx_adaface(load_rgb(image_path), is_rgb=True)

    def imagelist2adaface(img_path, img_names, batch_size=BATCH_SIZE, return_norms=False):
        \"\"\"Extracción por lotes en GPU manteniendo cv2.INTER_AREA a 112x112.\"\"\"
        base = Path(img_path)
        crops = [
            cv2.resize(load_rgb(base / name), (112, 112), interpolation=cv2.INTER_AREA)
            for name in img_names
        ]
        embeddings, norms = embed(crops, batch_size=batch_size)
        embeddings = embeddings.astype(np.float64)
        return (embeddings, norms.astype(np.float64)) if return_norms else embeddings

    def face_labels(Z, m):
        return np.arange(Z.shape[0], dtype=int) // int(m)

    def genuine_impostor_scores(Z, y):
        same_subject = (y[:, None] == y[None, :])
        return np.asarray(Z[same_subject], dtype=np.float64), np.asarray(Z[~same_subject], dtype=np.float64)
    """)

    code(r"""
    def _candidate_search_roots():
        cwd = Path.cwd().resolve()
        roots = [
            cwd,
            DATA_DIR.resolve(),
            cwd.parent / "datos",
            cwd.parent / "datos" / "basico",
            cwd / "proceso" / "datos",
            cwd / "proceso" / "datos" / "basico",
            cwd.parent.parent / "MATERIAL-DE-DESARROLLO",
            cwd.parent / "MATERIAL-DE-DESARROLLO",
            cwd / "MATERIAL-DE-DESARROLLO",
        ]
        seen = []
        for r in roots:
            if r not in seen:
                seen.append(r)
        return seen

    def ensure_asset(filename: str) -> Path:
        for root in _candidate_search_roots():
            candidate = (root / filename).resolve()
            if candidate.is_file():
                return candidate
        if IN_COLAB:
            from google.colab import files
            print(f"Suba el archivo requerido: {filename}")
            uploaded = files.upload()
            key = filename if filename in uploaded else next(iter(uploaded))
            target = (DATA_DIR / key).resolve()
            target.write_bytes(uploaded[key])
            return target
        raise FileNotFoundError(f"No se encontró el archivo requerido: {filename}")

    def extract_clean_zip(zip_name: str, folder_name: str, expected_pngs: int) -> Path:
        for root in (DATA_DIR.resolve(), Path.cwd().resolve(), Path.cwd().resolve().parent / "datos",
                     Path.cwd().resolve() / "proceso" / "datos"):
            existing = (root / folder_name).resolve()
            if existing.is_dir():
                clean = [f for f in existing.iterdir()
                         if f.is_file() and f.suffix.lower() == ".png" and not f.name.startswith("._")]
                if len(clean) == expected_pngs:
                    return existing

        zip_path = ensure_asset(zip_name)
        target_dir = (DATA_DIR / folder_name).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        extracted = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                parts = PurePosixPath(member.filename).parts
                if any(p == "__MACOSX" or p.startswith("._") or p == ".DS_Store" for p in parts):
                    continue
                if PurePosixPath(parts[-1]).suffix.lower() != ".png":
                    continue
                (target_dir / parts[-1]).write_bytes(zf.read(member))
                extracted += 1
        assert extracted == expected_pngs, f"Extracción inesperada en {zip_name}: {extracted} != {expected_pngs}"
        return target_dir

    def subsample_curve_indices(fmr: np.ndarray, fnmr: np.ndarray, max_points: int = 3500) -> np.ndarray:
        n = len(fmr)
        if n <= max_points:
            return np.arange(n)
        lin_idx = np.linspace(0, n - 1, max_points // 2, dtype=int)
        eer_idx = int(np.argmin(np.abs(fmr - fnmr)))
        win = max(500, n // 200)
        eer_win = np.linspace(max(0, eer_idx - win), min(n - 1, eer_idx + win), max_points // 4, dtype=int)
        pos_fmr = np.where((fmr > 0) & (fmr < 0.1))[0]
        if len(pos_fmr) > max_points // 4:
            log_pos = np.geomspace(1, len(pos_fmr), max_points // 4, dtype=int) - 1
            tail_idx = pos_fmr[np.clip(log_pos, 0, len(pos_fmr) - 1)]
        else:
            tail_idx = pos_fmr
        return np.unique(np.concatenate(([0, n - 1, eer_idx], lin_idx, eer_win, tail_idx)))

    def compute_rank1_metrics(Z: np.ndarray, y: np.ndarray, m: int) -> dict:
        Z_no_diag = Z.copy()
        np.fill_diagonal(Z_no_diag, -np.inf)
        rank1_loo = float(np.mean(y[np.argmax(Z_no_diag, axis=1)] == y) * 100.0)
        gallery_idx = np.arange(0, Z.shape[0], m)
        probe_mask = np.ones(Z.shape[0], dtype=bool)
        probe_mask[gallery_idx] = False
        scores_1n = Z[np.ix_(probe_mask, gallery_idx)]
        rank1_gallery01 = float(np.mean(np.argmax(scores_1n, axis=1) == y[probe_mask]) * 100.0)
        return {"rank1_loo_pct": rank1_loo, "rank1_gallery01_pct": rank1_gallery01}

    def print_biometric_summary(dataset_title: str, stats_obj, rank_info: dict) -> dict:
        summary = {
            "dataset": dataset_title,
            "n_genuine": int(len(stats_obj.gen_scores)),
            "n_impostor": int(len(stats_obj.imp_scores)),
            "gmean": float(stats_obj.gmean),
            "gstd": float(stats_obj.gstd),
            "imean": float(stats_obj.imean),
            "istd": float(stats_obj.istd),
            "d_prime": float(stats_obj.decidability),
            "auc": float(stats_obj.auc),
            "eer": float(stats_obj.eer),
            "eer_pct": float(stats_obj.eer * 100.0),
            "eer_th": float(stats_obj.eer_th),
            "fmr100": float(stats_obj.fmr100),
            "fmr100_th": float(stats_obj.fmr100_th),
            "fmr1000": float(stats_obj.fmr1000),
            "fmr1000_th": float(stats_obj.fmr1000_th),
            "zero_fmr": float(stats_obj.fmr0),
            "zero_fmr_th": float(stats_obj.fmr0_th),
            "j_index": float(stats_obj.j_index),
            "mccoef": float(stats_obj.mccoef),
            **rank_info,
        }
        print(f"=== {dataset_title} ===")
        print(f"Pares: {summary['n_genuine']:,} genuinos ({summary['gmean']:.4f} ± {summary['gstd']:.4f}) | "
              f"{summary['n_impostor']:,} impostores ({summary['imean']:.4f} ± {summary['istd']:.4f})")
        print(f"AUC: {summary['auc']:.6f} | d': {summary['d_prime']:.4f} | "
              f"EER: {summary['eer_pct']:.4f}% (th={summary['eer_th']:.4f})")
        print(f"FNMR @ FMR100: {summary['fmr100']*100:.2f}% | FMR1000: {summary['fmr1000']*100:.2f}% | "
              f"ZeroFMR: {summary['zero_fmr']*100:.2f}%")
        print(f"Rank-1 1:N (galería 01): {summary['rank1_gallery01_pct']:.2f}% | "
              f"Leave-1-out: {summary['rank1_loo_pct']:.2f}%")
        return summary

    def plot_single_photo(img_rgb: np.ndarray, title: str, stem: str, target_height: float = 6.8) -> None:
        '''Muestra una sola fotografía respetando exactamente su relación de aspecto nativa W:H.'''
        h, w = img_rgb.shape[:2]
        width_in = target_height * (w / float(h))
        fig, ax = plt.subplots(figsize=(width_in, target_height))
        ax.imshow(img_rgb)
        ax.set_title(title, pad=10, fontsize=14.5)
        ax.axis("off")
        fig.tight_layout(pad=0.6)
        save_single_figure(fig, stem)

    def plot_single_similarity_matrix(Z: np.ndarray, title: str, stem: str) -> None:
        fig, ax = plt.subplots(figsize=(9.2, 8.0))
        im = ax.imshow(Z, cmap="viridis", vmin=-0.25, vmax=1.0, aspect="equal",
                       interpolation="nearest", rasterized=True)
        ax.set_title(title, pad=12)
        ax.set_xlabel("Índice de muestra $j$")
        ax.set_ylabel("Índice de muestra $i$")
        for spine in ax.spines.values():
            spine.set_visible(True)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r"Similitud coseno $Z_{ij} = \mathbf{x}_i \cdot \mathbf{x}_j^{\mathsf{T}}$")
        fig.tight_layout()
        save_single_figure(fig, stem)

    def plot_single_roc(stats_obj, dataset_name: str, stem: str) -> None:
        idx = subsample_curve_indices(stats_obj.fmr, stats_obj.fnmr)
        fmr_s = stats_obj.fmr[idx]
        tpr_s = 1.0 - stats_obj.fnmr[idx]
        order = np.argsort(fmr_s)
        fig, ax = plt.subplots(figsize=(9.4, 7.0))
        ax.plot(fmr_s[order], tpr_s[order], color="#1d4ed8", lw=2.8,
                label=f"{dataset_name} (AUC = {stats_obj.auc:.6f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1.4, alpha=0.6, label="Clasificador aleatorio")
        ax.scatter([stats_obj.eer], [1.0 - stats_obj.eer], color="#dc2626", zorder=5, s=75,
                   label=rf"EER = {stats_obj.eer*100:.2f}% ($\tau={stats_obj.eer_th:.3f}$)")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_xlabel("FMR — Tasa de Falsa Aceptación")
        ax.set_ylabel(r"TAR — Verdadera Aceptación ($1 - \mathrm{FNMR}$)")
        ax.set_title(f"Curva ROC — {dataset_name}")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True)
        fig.tight_layout()
        save_single_figure(fig, stem)

    def plot_single_distributions(stats_obj, dataset_name: str, stem: str) -> None:
        fig, ax = plt.subplots(figsize=(10.6, 6.6))
        bins = np.linspace(-0.35, 1.02, 95)
        ax.hist(stats_obj.imp_scores, bins=bins, density=True, color="#ef4444", alpha=0.55,
                edgecolor="none", label=rf"Impostores ($N={len(stats_obj.imp_scores):,}$, $\mu={stats_obj.imean:.3f}$)")
        ax.hist(stats_obj.gen_scores, bins=bins, density=True, color="#10b981", alpha=0.60,
                edgecolor="none", label=rf"Genuinos ($N={len(stats_obj.gen_scores):,}$, $\mu={stats_obj.gmean:.3f}$)")
        ax.axvline(stats_obj.eer_th, color="#1e293b", linestyle="--", lw=2.2,
                   label=rf"Umbral EER ($\tau={stats_obj.eer_th:.3f}$)")
        ax.axvline(0.45, color="#2563eb", linestyle=":", lw=2.2,
                   label=r"Umbral operativo ($\tau=0.450$)")
        ax.set_xlabel(r"Similitud coseno ($s = \mathbf{x}_i \cdot \mathbf{x}_j^{\mathsf{T}}$)")
        ax.set_ylabel("Densidad empírica")
        ax.set_title(f"Distribuciones de Scores — {dataset_name} ($d' = {stats_obj.decidability:.2f}$)")
        ax.grid(True, linestyle="--", alpha=0.30)
        ax.legend(loc="upper right", frameon=True)
        fig.tight_layout()
        save_single_figure(fig, stem)

    def plot_single_fmr_fnmr(stats_obj, dataset_name: str, stem: str) -> None:
        idx = subsample_curve_indices(stats_obj.fmr, stats_obj.fnmr)
        th_s, fmr_s, fnmr_s = stats_obj.thrs[idx], stats_obj.fmr[idx], stats_obj.fnmr[idx]
        order = np.argsort(th_s)
        fig, ax = plt.subplots(figsize=(10.4, 6.6))
        ax.plot(th_s[order], fmr_s[order], color="#dc2626", lw=2.6, label="FMR (Falsa Aceptación)")
        ax.plot(th_s[order], fnmr_s[order], color="#0284c7", lw=2.6, label="FNMR (Falso Rechazo)")
        ax.scatter([stats_obj.eer_th], [stats_obj.eer], color="#111827", zorder=6, s=75,
                   label=rf"EER = {stats_obj.eer*100:.2f}% ($\tau={stats_obj.eer_th:.3f}$)")
        ax.set_xlim(-0.32, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(r"Umbral de decisión ($\tau$)")
        ax.set_ylabel("Tasa de error")
        ax.set_title(f"Curvas FMR y FNMR — {dataset_name}")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper center", frameon=True)
        fig.tight_layout()
        save_single_figure(fig, stem)

    def plot_single_det(stats_obj, dataset_name: str, stem: str) -> None:
        valid = (stats_obj.fmr > 0) & (stats_obj.fnmr > 0)
        legend_loc = "lower left" if np.any(valid) else "upper right"
        fig, ax = plt.subplots(figsize=(9.4, 7.0))
        if np.any(valid):
            fmr_v, fnmr_v = stats_obj.fmr[valid], stats_obj.fnmr[valid]
            idx = subsample_curve_indices(fmr_v, fnmr_v)
            fmr_p, fnmr_p = fmr_v[idx], fnmr_v[idx]
            order = np.argsort(fmr_p)
            ax.plot(fmr_p[order], fnmr_p[order], color="#7c3aed", lw=2.8,
                    label=f"Curva DET — {dataset_name}")
        else:
            min_fmr = 1.0 / max(1, len(stats_obj.imp_scores))
            min_fnmr = 1.0 / max(1, len(stats_obj.gen_scores))
            ax.scatter([min_fmr], [min_fnmr], color="#7c3aed", s=85,
                       label=f"{dataset_name} (separación perfecta: EER = {stats_obj.eer*100:.2f}%)")
        diag = np.logspace(-6, 0, 200)
        ax.plot(diag, diag, "k--", lw=1.3, alpha=0.55, label="Bisectriz FMR = FNMR")
        if stats_obj.eer > 0:
            ax.scatter([stats_obj.eer], [stats_obj.eer], color="#dc2626", zorder=6, s=75,
                       label=f"EER = {stats_obj.eer*100:.2f}%")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(max(1e-6, 0.5 / max(1, len(stats_obj.imp_scores))), 1.0)
        ax.set_ylim(max(1e-5, 0.5 / max(1, len(stats_obj.gen_scores))), 1.0)
        ax.set_xlabel("FMR — Falsa Aceptación (log)")
        ax.set_ylabel("FNMR — Falso Rechazo (log)")
        ax.set_title(f"Curva DET (Log-Log) — {dataset_name}")
        ax.grid(True, which="both", linestyle="--", alpha=0.32)
        ax.legend(loc=legend_loc, frameon=True)
        fig.tight_layout()
        save_single_figure(fig, stem)
    """)

    # =========================================================================
    # SECCIÓN 3: EJEMPLO BÁSICO 1:1 (MERYL STREEP VS. ARTURO VIDAL)
    # =========================================================================
    section(
        3,
        "Ejemplo Básico: Verificación 1:1 (Meryl Streep vs. Arturo Vidal)",
        r"Detección y recorte **MTCNN** sobre dos retratos de Meryl Streep ($A_1, A_2$) y uno de Arturo Vidal ($B_1$), visualizando cada imagen por separado en su proporción nativa.",
    )

    md("### Entrada $A_1$: Meryl Streep 1")
    code("""
    path_a1 = ensure_asset("merylstreep1.png")
    Ao_a1 = cv2.imread(str(path_a1))
    rgb_a1 = cv2.cvtColor(Ao_a1, cv2.COLOR_BGR2RGB)
    _, probs_a1 = detector.detect(Image.fromarray(rgb_a1))
    print(f"{path_a1.name} | {Ao_a1.shape[1]}x{Ao_a1.shape[0]} px | Confianza MTCNN: {probs_a1[0]:.4f}")
    plot_single_photo(rgb_a1, "Entrada A1 — Meryl Streep 1", "01_input_a1_meryl1", target_height=7.0)
    """, figure_stem="01_input_a1_meryl1")

    md("### Recorte MTCNN $A_1$: Meryl Streep 1")
    code("""
    A1 = facecrop(Ao_a1)
    assert A1 is not None
    print(f"Recorte A1: {A1.shape[1]}x{A1.shape[0]} px")
    plot_single_photo(cv2.cvtColor(A1, cv2.COLOR_BGR2RGB), "Recorte MTCNN — A1", "02_crop_a1_meryl1", target_height=6.2)
    """, figure_stem="02_crop_a1_meryl1")

    md("### Entrada $A_2$: Meryl Streep 2")
    code("""
    path_a2 = ensure_asset("merylstreep2.png")
    Ao_a2 = cv2.imread(str(path_a2))
    rgb_a2 = cv2.cvtColor(Ao_a2, cv2.COLOR_BGR2RGB)
    _, probs_a2 = detector.detect(Image.fromarray(rgb_a2))
    print(f"{path_a2.name} | {Ao_a2.shape[1]}x{Ao_a2.shape[0]} px | Confianza MTCNN: {probs_a2[0]:.4f}")
    plot_single_photo(rgb_a2, "Entrada A2 — Meryl Streep 2", "03_input_a2_meryl2", target_height=7.0)
    """, figure_stem="03_input_a2_meryl2")

    md("### Recorte MTCNN $A_2$: Meryl Streep 2")
    code("""
    A2 = facecrop(Ao_a2)
    assert A2 is not None
    print(f"Recorte A2: {A2.shape[1]}x{A2.shape[0]} px")
    plot_single_photo(cv2.cvtColor(A2, cv2.COLOR_BGR2RGB), "Recorte MTCNN — A2", "04_crop_a2_meryl2", target_height=6.2)
    """, figure_stem="04_crop_a2_meryl2")

    md("### Entrada $B_1$: Arturo Vidal")
    code("""
    path_b1 = ensure_asset("arturovidal.png")
    Ao_b1 = cv2.imread(str(path_b1))
    rgb_b1 = cv2.cvtColor(Ao_b1, cv2.COLOR_BGR2RGB)
    _, probs_b1 = detector.detect(Image.fromarray(rgb_b1))
    print(f"{path_b1.name} | {Ao_b1.shape[1]}x{Ao_b1.shape[0]} px | Confianza MTCNN: {probs_b1[0]:.4f}")
    plot_single_photo(rgb_b1, "Entrada B1 — Arturo Vidal", "05_input_b1_arturo", target_height=7.0)
    """, figure_stem="05_input_b1_arturo")

    md("### Recorte MTCNN $B_1$: Arturo Vidal")
    code("""
    B1 = facecrop(Ao_b1)
    assert B1 is not None
    print(f"Recorte B1: {B1.shape[1]}x{B1.shape[0]} px")
    plot_single_photo(cv2.cvtColor(B1, cv2.COLOR_BGR2RGB), "Recorte MTCNN — B1", "06_crop_b1_arturo", target_height=6.2)
    """, figure_stem="06_crop_b1_arturo")

    md(r"""
    ### Descriptores AdaFace y verificación 1:1 ($\tau = 0.45$)
    Extracción de $\mathbf{x} \in \mathbb{R}^{512}$ ($\|\mathbf{x}\|_2 = 1$), norma de calidad $\|\mathbf{f}\|_2$ y decisión $s = \mathbf{x}_i \cdot \mathbf{x}_j^{\mathsf{T}} > 0.45$.
    """)

    code("""
    xA1, qnorm_a1 = fx_adaface(A1, return_norm=True)
    xA2, qnorm_a2 = fx_adaface(A2, return_norm=True)
    xB1, qnorm_b1 = fx_adaface(B1, return_norm=True)
    for vec in (xA1, xA2, xB1):
        assert np.isclose(float(np.linalg.norm(vec)), 1.0, atol=1e-5)

    th = 0.45
    s_basic_1 = float(np.dot(xA1, xA2.T).item())
    s_basic_2 = float(np.dot(xA1, xB1.T).item())
    s_basic_3 = float(np.dot(xA2, xB1.T).item())
    assert s_basic_1 > th and s_basic_2 < th and s_basic_3 < th

    print(f"Descriptores (1, 512), ||x||_2=1.0 | ||f||_2: A1={qnorm_a1:.2f}, A2={qnorm_a2:.2f}, B1={qnorm_b1:.2f}")
    print(f"A1 vs A2 (genuino)  -> score: {s_basic_1:+.4f} | > {th}: {s_basic_1 > th}")
    print(f"A1 vs B1 (impostor) -> score: {s_basic_2:+.4f} | > {th}: {s_basic_2 > th}")
    print(f"A2 vs B1 (impostor) -> score: {s_basic_3:+.4f} | > {th}: {s_basic_3 > th}")

    basic_results = {
        "threshold": th,
        "meryl1_vs_meryl2": s_basic_1,
        "meryl1_vs_arturo": s_basic_2,
        "meryl2_vs_arturo": s_basic_3,
        "quality_norms": {"meryl1": qnorm_a1, "meryl2": qnorm_a2, "arturo": qnorm_b1},
    }
    """)

    # =========================================================================
    # SECCIÓN 4: DATASET ORL (400 IMÁGENES, 40 SUJETOS x 10 MUESTRAS)
    # =========================================================================
    section(
        4,
        "Dataset ORL (400 imágenes: 40 sujetos × 10 muestras)",
        r"Evalúa rostros en gris ($80\times 80$ px): pares individuales de sujetos 18–19, matriz $\mathbf{Z}=\mathbf{X}\mathbf{X}^{\mathsf{T}}$ y estadísticas **PyEER** (`4,000` genuinos y `156,000` impostores).",
    )

    code("""
    orl_dir = extract_clean_zip("ORL.zip", "ORL", expected_pngs=400)
    fpath_orl = str(orl_dir) + os.sep
    img_names_orl = dirfiles(fpath_orl, "face*.png")
    assert len(img_names_orl) == 400

    orl_modes, orl_sizes, orl_subjects = set(), set(), set()
    for fname in img_names_orl:
        orl_subjects.add(int(Path(fname).stem.split("_")[1]))
        with Image.open(orl_dir / fname) as im:
            orl_modes.add(im.mode)
            orl_sizes.add(f"{im.width}x{im.height}")

    assert len(orl_subjects) == 40 and orl_sizes == {"80x80"}
    print(f"ORL: {len(img_names_orl)} imágenes ({len(orl_subjects)} sujetos × 10) | Res: {sorted(orl_sizes)[0]} | Modo: {sorted(orl_modes)[0]}")
    """)

    md("### Comparaciones individuales 1:1 en ORL (Sujetos 18 y 19)")
    code("""
    A18 = image2embedding(orl_dir / "face_18_01.png")
    A19 = image2embedding(orl_dir / "face_19_01.png")
    B18 = image2embedding(orl_dir / "face_18_02.png")
    B19 = image2embedding(orl_dir / "face_19_02.png")

    th = 0.45
    s_orl_1 = float(np.dot(A18, B18.T).item())
    s_orl_2 = float(np.dot(A19, B19.T).item())
    s_orl_3 = float(np.dot(A18, B19.T).item())
    s_orl_4 = float(np.dot(A19, B18.T).item())
    assert s_orl_1 > th and s_orl_2 > th and s_orl_3 < th and s_orl_4 < th

    print(f"ORL 1:1 (th={th}) | Genuinos:   A18-B18={s_orl_1:+.4f} ({s_orl_1 > th}),  A19-B19={s_orl_2:+.4f} ({s_orl_2 > th})")
    print(f"ORL 1:1 (th={th}) | Impostores: A18-B19={s_orl_3:+.4f} ({s_orl_3 > th}), A19-B18={s_orl_4:+.4f} ({s_orl_4 > th})")
    orl_pair_checks = {"A18_B18": s_orl_1, "A19_B19": s_orl_2, "A18_B19": s_orl_3, "A19_B18": s_orl_4}
    """)

    md(r"### Embeddings y matriz de similitud $\mathbf{Z} = \mathbf{X}\mathbf{X}^{\mathsf{T}}$ en ORL")
    code("""
    t0_orl = time.perf_counter()
    X_orl, norms_orl = imagelist2adaface(fpath_orl, img_names_orl, return_norms=True)
    elapsed_orl = time.perf_counter() - t0_orl
    Z_orl = np.dot(X_orl, X_orl.T)

    print(f"X_orl: {X_orl.shape} | ||x||_2: {np.linalg.norm(X_orl, axis=1).mean():.4f} | ||f||_2 media: {norms_orl.mean():.2f} | Tiempo: {elapsed_orl:.1f} s")
    print(f"Z_orl: {Z_orl.shape} | Rango similitud: [{Z_orl.min():.4f}, {Z_orl.max():.4f}]")
    """)

    code(r"""
    plot_single_similarity_matrix(
        Z_orl,
        title=r"Matriz de Similitud $\mathbf{Z} = \mathbf{X}\mathbf{X}^{\mathsf{T}}$ — ORL ($400 \times 400$)",
        stem="07_orl_matriz_similitud",
    )
    """, figure_stem="07_orl_matriz_similitud")

    md("### Estadísticas biométricas en ORL")
    code("""
    y_orl = face_labels(Z_orl, 10)
    gscores_orl, iscores_orl = genuine_impostor_scores(Z_orl, y_orl)
    assert len(gscores_orl) == 4000 and len(iscores_orl) == 156000

    stats_orl = get_eer_stats(gscores_orl, iscores_orl)
    pyeer_orl_dir = OUTPUT / "pyeer_orl"
    pyeer_orl_dir.mkdir(parents=True, exist_ok=True)
    generate_eer_report([stats_orl], ["ORL"], str(pyeer_orl_dir / "pyeer_report_orl.csv"))

    rank_orl = compute_rank1_metrics(Z_orl, y_orl, m=10)
    summary_orl = print_biometric_summary("ORL (40 sujetos × 10 muestras)", stats_orl, rank_orl)
    summary_orl["mean_adaface_norm"] = float(norms_orl.mean())
    """)

    md("### Curva ROC — ORL")
    code("""
    plot_single_roc(stats_orl, dataset_name="ORL", stem="08_orl_curva_roc")
    """, figure_stem="08_orl_curva_roc")

    md("### Distribuciones de scores — ORL")
    code("""
    plot_single_distributions(stats_orl, dataset_name="ORL", stem="09_orl_distribuciones")
    """, figure_stem="09_orl_distribuciones")

    md("### Curvas FMR y FNMR — ORL")
    code("""
    plot_single_fmr_fnmr(stats_orl, dataset_name="ORL", stem="10_orl_fmr_fnmr")
    """, figure_stem="10_orl_fmr_fnmr")

    md("### Curva DET — ORL")
    code("""
    plot_single_det(stats_orl, dataset_name="ORL", stem="11_orl_curva_det")
    """, figure_stem="11_orl_curva_det")

    # =========================================================================
    # SECCIÓN 5: DATASET AR-LQ (3,600 IMÁGENES, 100 SUJETOS x 36 MUESTRAS)
    # =========================================================================
    section(
        5,
        "Dataset AR-LQ (3,600 imágenes: 100 sujetos × 36 muestras)",
        r"Evalúa **AR-LQ** (Heinsohn et al., 2019): originales `01–26` ($120\times 165$), baja resolución `L1–L5` (`27–31`, $48\times 66$ a $5\times 7$) y desenfoque `B1–B5` (`32–36`).",
    )

    code("""
    arlq_dir = extract_clean_zip("faces_ARLQ.zip", "faces_ARLQ", expected_pngs=3600)
    fpath_arlq = str(arlq_dir) + os.sep
    img_names_arlq = dirfiles(fpath_arlq, "face*.png")
    assert len(img_names_arlq) == 3600

    res_by_code = {}
    for code_yy in (1, 27, 28, 29, 30, 31, 32):
        sample_name = next(n for n in img_names_arlq if int(Path(n).stem.split("_")[2]) == code_yy)
        with Image.open(arlq_dir / sample_name) as im:
            res_by_code[code_yy] = f"{im.width}x{im.height}"

    print(f"AR-LQ: {len(img_names_arlq):,} imágenes (100 sujetos × 36, escala de grises)")
    print(f"Orig. 01-26: 2,600 ({res_by_code[1]}) | Blur B1-B5 (32-36): 500 ({res_by_code[32]})")
    print(f"Low-res (100 c/u): L1={res_by_code[27]}, L2={res_by_code[28]}, L3={res_by_code[29]}, L4={res_by_code[30]}, L5={res_by_code[31]}")
    """)

    md(r"### Embeddings y matriz de similitud $\mathbf{Z} = \mathbf{X}\mathbf{X}^{\mathsf{T}}$ en AR-LQ")
    code("""
    t0_arlq = time.perf_counter()
    X_arlq, norms_arlq = imagelist2adaface(fpath_arlq, img_names_arlq, return_norms=True)
    elapsed_arlq = time.perf_counter() - t0_arlq
    Z_arlq = np.dot(X_arlq, X_arlq.T)

    print(f"X_arlq: {X_arlq.shape} | ||x||_2: {np.linalg.norm(X_arlq, axis=1).mean():.4f} | ||f||_2 media: {norms_arlq.mean():.2f} | Tiempo: {elapsed_arlq:.1f} s ({len(img_names_arlq)/elapsed_arlq:.1f} img/s)")
    print(f"Z_arlq: {Z_arlq.shape} | Rango similitud: [{Z_arlq.min():.4f}, {Z_arlq.max():.4f}]")
    """)

    code(r"""
    plot_single_similarity_matrix(
        Z_arlq,
        title=r"Matriz de Similitud $\mathbf{Z} = \mathbf{X}\mathbf{X}^{\mathsf{T}}$ — AR-LQ ($3600 \times 3600$)",
        stem="12_arlq_matriz_similitud",
    )
    """, figure_stem="12_arlq_matriz_similitud")

    md("### Estadísticas biométricas en AR-LQ")
    code("""
    y_arlq = face_labels(Z_arlq, 36)
    gscores_arlq, iscores_arlq = genuine_impostor_scores(Z_arlq, y_arlq)
    assert len(gscores_arlq) == 129600 and len(iscores_arlq) == 12830400

    stats_arlq = get_eer_stats(gscores_arlq, iscores_arlq)
    pyeer_arlq_dir = OUTPUT / "pyeer_arlq"
    pyeer_arlq_dir.mkdir(parents=True, exist_ok=True)
    generate_eer_report([stats_arlq], ["ARLQ"], str(pyeer_arlq_dir / "pyeer_report_arlq.csv"))

    rank_arlq = compute_rank1_metrics(Z_arlq, y_arlq, m=36)
    summary_arlq = print_biometric_summary("AR-LQ (100 sujetos × 36 muestras)", stats_arlq, rank_arlq)
    summary_arlq["mean_adaface_norm"] = float(norms_arlq.mean())
    """)

    md("### Curva ROC — AR-LQ")
    code("""
    plot_single_roc(stats_arlq, dataset_name="AR-LQ", stem="13_arlq_curva_roc")
    """, figure_stem="13_arlq_curva_roc")

    md("### Distribuciones de scores — AR-LQ")
    code("""
    plot_single_distributions(stats_arlq, dataset_name="AR-LQ", stem="14_arlq_distribuciones")
    """, figure_stem="14_arlq_distribuciones")

    md("### Curvas FMR y FNMR — AR-LQ")
    code("""
    plot_single_fmr_fnmr(stats_arlq, dataset_name="AR-LQ", stem="15_arlq_fmr_fnmr")
    """, figure_stem="15_arlq_fmr_fnmr")

    md("### Curva DET — AR-LQ")
    code("""
    plot_single_det(stats_arlq, dataset_name="AR-LQ", stem="16_arlq_curva_det")
    """, figure_stem="16_arlq_curva_det")

    # =========================================================================
    # SECCIÓN 6: BÚSQUEDA 1:N (s = Y x^T) E IMPACTO DE BAJA CALIDAD EN AR-LQ
    # =========================================================================
    section(
        6,
        "Búsqueda 1:N (s = Y x^T) y sensibilidad a la degradación en AR-LQ",
        r"Con galería frontal neutra `yy = 01` ($\mathbf{Y}\in\mathbb{R}^{100\times 512}$) y `3,500` consultas (`02–36`), evalúa $\mathbf{s}=\mathbf{Y}\mathbf{x}^{\mathsf{T}}$, **Rank-1**, **TAR @ $\tau=0.45$** y la norma de calidad $\|\mathbf{f}\|_2$ por condición.",
    )

    code("""
    sample_codes_arlq = np.array([int(Path(name).stem.split("_")[2]) for name in img_names_arlq])
    gallery_mask = (sample_codes_arlq == 1)
    Y_gallery = X_arlq[gallery_mask]
    y_gallery = y_arlq[gallery_mask]
    assert Y_gallery.shape == (100, 512) and np.array_equal(y_gallery, np.arange(100))

    condition_specs = [
        ("Orig. 02-26", list(range(2, 27)), "120x165", "#2563eb"),
        ("B1", [32], "120x165", "#0d9488"),
        ("B2", [33], "120x165", "#0d9488"),
        ("B3", [34], "120x165", "#0d9488"),
        ("B4", [35], "120x165", "#0d9488"),
        ("B5", [36], "120x165", "#0d9488"),
        ("L1", [27], "48x66",   "#ea580c"),
        ("L2", [28], "24x33",   "#ea580c"),
        ("L3", [29], "15x22",   "#ea580c"),
        ("L4", [30], "8x11",    "#dc2626"),
        ("L5", [31], "5x7",     "#dc2626"),
    ]

    th_1n = 0.45
    condition_records = []
    print(f"{'Condición':12s} {'Res.':8s} {'N':>5s} {'||f||_2':>8s} {'Score':>8s} {'TAR@0.45':>9s} {'Rank-1':>8s}")

    total_probes_checked = 0
    total_rank1_hits = 0
    for cond_label, codes, res_text, bar_color in condition_specs:
        mask = np.isin(sample_codes_arlq, codes)
        X_probes, y_probes, norms_probes = X_arlq[mask], y_arlq[mask], norms_arlq[mask]

        S_matrix = np.dot(Y_gallery, X_probes.T)
        pred_idx = np.argmax(S_matrix, axis=0)
        genuine_scores_cond = S_matrix[y_probes, np.arange(len(y_probes))]

        rank1_pct = float(np.mean(pred_idx == y_probes) * 100.0)
        tar_045_pct = float(np.mean(genuine_scores_cond > th_1n) * 100.0)
        mean_gen_score = float(np.mean(genuine_scores_cond))
        mean_norm = float(np.mean(norms_probes))

        total_probes_checked += len(y_probes)
        total_rank1_hits += int(np.sum(pred_idx == y_probes))

        condition_records.append({
            "condition": cond_label,
            "resolution": res_text,
            "n_probes": int(len(y_probes)),
            "mean_adaface_norm": mean_norm,
            "mean_genuine_score": mean_gen_score,
            "tar_at_045_pct": tar_045_pct,
            "rank1_pct": rank1_pct,
            "color": bar_color,
        })
        print(f"{cond_label:12s} {res_text:8s} {len(y_probes):5d} {mean_norm:8.2f} {mean_gen_score:8.4f} {tar_045_pct:8.2f}% {rank1_pct:7.2f}%")

    assert total_probes_checked == 3500
    global_rank1_3500 = (total_rank1_hits / total_probes_checked) * 100.0
    print(f"Global 1:N ({total_probes_checked:,} consultas vs. yy=01): Rank-1 = {global_rank1_3500:.2f}%")
    """)

    md("### Exactitud Rank-1 1:N por condición en AR-LQ")
    code(r"""
    cond_names = [r["condition"] for r in condition_records]
    cond_rank1 = [r["rank1_pct"] for r in condition_records]
    cond_colors = [r["color"] for r in condition_records]

    fig, ax = plt.subplots(figsize=(11.6, 6.6))
    bars = ax.bar(cond_names, cond_rank1, color=cond_colors, alpha=0.90, edgecolor="#1e293b", linewidth=0.9)
    for bar, val in zip(bars, cond_rank1):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(103.5, val + 1.8),
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
        )
    ax.axhline(1.0, color="#64748b", linestyle="--", lw=1.4, label="Azar uniforme 1:100 (1.0%)")
    ax.set_ylim(0, 112)
    ax.set_xlabel("Condición en AR-LQ (consulta frente a galería frontal neutra yy=01)")
    ax.set_ylabel("Exactitud Rank-1 1:N (%)")
    ax.set_title(r"Impacto de Desenfoque (B1–B5) y Baja Resolución (L1–L5) en Búsqueda 1:N")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    save_single_figure(fig, "17_arlq_degradacion_condiciones")
    """, figure_stem="17_arlq_degradacion_condiciones")

    # =========================================================================
    # SECCIÓN 7: COMPROBACIONES Y ARCHIVOS DE SALIDA
    # =========================================================================
    section(
        7,
        "Comprobaciones y archivos de salida",
        "Valida dimensiones, normas unitarias, conteos biométricos y las 17 figuras individuales, empaquetando `resultados_adaface_colab.zip`.",
    )

    code("FIGURE_INDEX = " + repr(FIGURE_INDEX) + "\n" + textwrap.dedent("""
    assert X_orl.shape == (400, 512) and X_arlq.shape == (3600, 512)
    assert np.allclose(np.linalg.norm(X_orl, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(X_arlq, axis=1), 1.0, atol=1e-5)
    assert len(gscores_orl) == 4000 and len(iscores_orl) == 156000
    assert len(gscores_arlq) == 129600 and len(iscores_arlq) == 12830400

    assert len(FIGURE_INDEX) == 17
    for item in FIGURE_INDEX:
        for ext in ("png", "pdf"):
            fpath = FIG / f"{item['stem']}.{ext}"
            assert fpath.is_file() and fpath.stat().st_size > 0, f"Figura faltante: {fpath}"

    consolidated_metrics = {
        "model": {"arch": ARCH, "dataset": DATASET, "embedding_dim": 512, "use_flip": USE_FLIP},
        "basic_1to1": basic_results,
        "orl_pairs_18_19": orl_pair_checks,
        "orl_biometrics": summary_orl,
        "arlq_biometrics": summary_arlq,
        "arlq_1toN_conditions": condition_records,
        "arlq_1toN_global_rank1_pct": global_rank1_3500,
    }
    (OUTPUT / "metricas_adaface.json").write_text(
        json.dumps(consolidated_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUTPUT / "indice_figuras.json").write_text(
        json.dumps(FIGURE_INDEX, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    zip_export = OUTPUT / "resultados_adaface_colab.zip"
    with zipfile.ZipFile(zip_export, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(OUTPUT.rglob("*")):
            if not file_path.is_file() or file_path == zip_export:
                continue
            rel = file_path.relative_to(OUTPUT)
            if rel.parts[0] == "datos" or rel.name == "net.py":
                continue
            zf.write(file_path, rel.as_posix())

    print(f"Integridad OK | Figuras: 17 PNG + 17 PDF | ZIP: {zip_export.name} ({zip_export.stat().st_size / (1024*1024):.2f} MB)")
    """).strip())

    md(r"""
    ### Conclusiones
    - Los descriptores unitarios de AdaFace ($\|\mathbf{x}\|_2=1$) convierten el producto punto $\mathbf{x}_1\cdot\mathbf{x}_2^{\mathsf{T}}$ en similitud coseno exacta para verificación 1:1 y búsqueda matricial $\mathbf{s}=\mathbf{Y}\mathbf{x}^{\mathsf{T}}$.
    - Con $\tau=0.45$, la verificación 1:1 separa sin errores el caso básico ($0.7891$ frente a $0.0570$ y $0.1114$) y los pares 18–19 de ORL.
    - En ORL ($400$ imágenes, $160\,000$ pares), AdaFace logra separación completa: EER = $0.00\%$, AUC = $1.0000$, $d'=6.86$ y Rank-1 = $100\%$.
    - En AR-LQ ($3\,600$ imágenes, $12.96\times 10^6$ pares), el EER sube a $14.75\%$ (AUC = $0.8942$, $d'=2.01$) por el lóbulo genuino cercano a $0$ en muestras muy degradadas.
    - En identificación 1:N contra `yy=01` ($3\,500$ consultas, Rank-1 global $89.97\%$), sostiene $100\%$ en `B1–B4` y `L1`, cae en `L2–L3` ($65\%$ y $27\%$) y llega al azar ($1\%$) en `L4–L5` ($\le 8\times 11$ px).
    - La norma $\|\mathbf{f}\|_2$ desciende de $24.98$ (`L1`) a $11.28$ (`L5`), sirviendo como filtro intrínseco de calidad antes de consultar la galería.
    """)

    # =========================================================================
    # ENSAMBLADO Y VALIDACIÓN SINTÁCTICA AST DE TODAS LAS CELDAS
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
            "colab": {
                "name": "FaceRecognition_AdaFace_completo.ipynb",
                "provenance": [],
                "gpuType": "T4",
            },
            "authors": [{"name": "Noe Franklin Choquenaira Quispe"}],
            "adaface_layout": "secciones_1_a_7_imagenes_individuales",
        },
    )

    figure_cells = []
    for idx, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"celda_{idx}")
            compile(cell.source, f"celda_{idx}", "exec")
            stems = cell.metadata.get("figure_stems", [])
            assert len(stems) <= 1, f"La celda {idx} declara más de 1 figura: {stems}"
            if stems:
                figure_cells.append(stems[0])

    expected_stems = [item["stem"] for item in FIGURE_INDEX]
    assert figure_cells == expected_stems, f"Desajuste de figuras: {figure_cells} != {expected_stems}"
    nbf.validate(notebook)

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK_PATH)
    print(f"Cuaderno generado y validado (AST + nbformat v4): {NOTEBOOK_PATH}")
    print(f"Total celdas: {len(notebook.cells)} | Celdas de figuras individuales: {len(figure_cells)}")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    generate()
