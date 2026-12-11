# -*- coding: utf-8 -*-
"""
generar_informe.py
------------------
Lee las métricas reales desde `proceso/resultados/metricas.json`, formatea todas las
cifras con coma decimal española y separadores finos de miles LaTeX, genera los archivos
de macros y tablas en `proceso/latex/`:
  - datos_resultados.tex
  - tabla_datasets.tex
  - tabla_basico.tex
  - tabla_orl_pares.tex
  - tabla_biometrica.tex
  - tabla_condiciones_arlq.tex
sincroniza las 17 figuras individuales hacia `proceso/latex/img/`, ejecuta 2 pasadas de
`pdflatex -interaction=nonstopmode -halt-on-error main.tex` y empaqueta
`proceso/entrega_latex_overleaf.zip` listo para compilar en Overleaf.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List


DEFAULT_WORK = Path(__file__).resolve().parents[1]
MIKTEX_PDFLATEX = Path(
    r"C:\Users\madar\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe"
)

FIGURAS_REQUERIDAS = [
    "01_input_a1_meryl1.pdf",
    "02_crop_a1_meryl1.pdf",
    "03_input_a2_meryl2.pdf",
    "04_crop_a2_meryl2.pdf",
    "05_input_b1_arturo.pdf",
    "06_crop_b1_arturo.pdf",
    "07_orl_matriz_similitud.pdf",
    "08_orl_curva_roc.pdf",
    "09_orl_distribuciones.pdf",
    "10_orl_fmr_fnmr.pdf",
    "11_orl_curva_det.pdf",
    "12_arlq_matriz_similitud.pdf",
    "13_arlq_curva_roc.pdf",
    "14_arlq_distribuciones.pdf",
    "15_arlq_fmr_fnmr.pdf",
    "16_arlq_curva_det.pdf",
    "17_arlq_degradacion_condiciones.pdf",
]


def pick(mapping: Dict[str, Any] | None, *keys: str, default: Any = None) -> Any:
    """Devuelve el primer valor no nulo encontrado entre múltiples claves candidatas."""
    if not isinstance(mapping, dict):
        return default
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return default


def escape_tex(texto: Any) -> str:
    """Escapa caracteres especiales de LaTeX en cadenas de texto libre."""
    s = str(texto)
    reemplazos = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for viejo, nuevo in reemplazos:
        s = s.replace(viejo, nuevo)
    return s


def fmt_dec(valor: Any, digits: int = 4) -> str:
    """Formatea un número flotante con coma decimal española sin espacio espurio en modo matemático."""
    if valor is None:
        return "--"
    v = float(valor)
    if math.isnan(v) or math.isinf(v):
        return "--"
    return f"{v:.{digits}f}".replace(".", "{,}")


def fmt_int_tex(valor: Any) -> str:
    """Formatea un entero con espacio fino de miles LaTeX (p. ej., 12\\,960\\,000)."""
    if valor is None:
        return "--"
    s = f"{int(round(float(valor))):,}"
    return s.replace(",", r"\,")


def fmt_res_tex(res_str: str) -> str:
    """Convierte '120x165' en '$120\\times165$'."""
    limpio = str(res_str).lower().replace(" ", "")
    if "x" in limpio:
        partes = limpio.split("x", 1)
        return rf"${partes[0]}\times{partes[1]}$"
    return escape_tex(res_str)


def angulo_grados(score_coseno: float) -> float:
    """Calcula arccos(clamp(s, -1, 1)) en grados sexagesimales."""
    s_clamp = max(-1.0, min(1.0, float(score_coseno)))
    return math.degrees(math.acos(s_clamp))


def leer_pct(bloque: Dict[str, Any], key_pct: str, *keys_frac: str, default: float = 0.0) -> float:
    """
    Obtiene un valor en escala porcentual [0, 100].
    Prioriza claves explícitas `*_pct`; si solo existe fracción en [0, 1], multiplica por 100.
    """
    if isinstance(bloque, dict) and key_pct in bloque and bloque[key_pct] is not None:
        return float(bloque[key_pct])
    raw = pick(bloque, *keys_frac, default=None)
    if raw is None:
        return default
    val = float(raw)
    return val * 100.0 if val <= 1.0 else val


def fmt_eer_pct(val_pct: float) -> str:
    """Usa 3 decimales cuando la tasa es menor a 0,10 % para no ocultar valores pequeños."""
    digits = 3 if (0.0 < abs(val_pct) < 0.1) else 2
    return fmt_dec(val_pct, digits)


def resolver_pdflatex() -> str:
    """Localiza el ejecutable pdflatex (priorizando MiKTeX local en Windows)."""
    if MIKTEX_PDFLATEX.exists():
        return str(MIKTEX_PDFLATEX)
    encontrado = shutil.which("pdflatex")
    if encontrado:
        return encontrado
    raise FileNotFoundError(
        f"No se encontró pdflatex en {MIKTEX_PDFLATEX} ni en la variable PATH."
    )


def extraer_info_imagen_basica(basic: Dict[str, Any], codigo: str) -> Dict[str, Any]:
    """Extrae probabilidad MTCNN, bbox, tamaño de recorte y norma AdaFace de A1, A2 o B1."""
    imagenes = pick(basic, "imagenes", "images", default={})
    nodo = imagenes.get(codigo, {}) if isinstance(imagenes, dict) else {}
    flujo = pick(nodo, "flujo_docente", "mtcnn", default=nodo)
    prob = float(pick(flujo, "prob_mtcnn", "prob", default=1.0))
    bbox = pick(flujo, "bbox_xyxy", "box", "bbox", default=[0, 0, 0, 0])
    crop_wh = pick(flujo, "crop_dimensiones_wh", "crop_size", default=[112, 112])
    norma = float(pick(flujo, "adaface_norm", "norm", default=0.0))

    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        bbox_str = f"[{int(round(bbox[0]))}, {int(round(bbox[1]))}, {int(round(bbox[2]))}, {int(round(bbox[3]))}]"
    else:
        bbox_str = "[--]"

    if isinstance(crop_wh, (list, tuple)) and len(crop_wh) == 2:
        crop_str = rf"{int(crop_wh[0])}\times{int(crop_wh[1])}"
    else:
        crop_str = r"112\times112"

    return {
        "prob": fmt_dec(prob, 4),
        "bbox": bbox_str,
        "crop_dim": crop_str,
        "norma": fmt_dec(norma, 2),
        "norma_num": norma,
    }


def normalizar_comparaciones_basico(basic: Dict[str, Any], umbral_def: float) -> List[Dict[str, Any]]:
    """Obtiene la lista ordenada de las 3 comparaciones 1:1 del caso básico."""
    comps = pick(basic, "comparaciones", "comparisons", "pairs", default=[])
    if isinstance(comps, list) and len(comps) >= 3:
        return comps[:3]

    sr = pick(basic, "scores_resumen", "scores", default={})
    s1 = float(pick(sr, "s1_meryl1_meryl2", "A1_A2", "s1", default=0.0))
    s2 = float(pick(sr, "s2_meryl1_arturo", "A1_B1", "s2", default=0.0))
    s3 = float(pick(sr, "s3_meryl2_arturo", "A2_B1", "s3", default=0.0))
    return [
        {"par_id": "A1_vs_A2", "misma_persona_gt": True, "score": s1, "umbral": umbral_def},
        {"par_id": "A1_vs_B1", "misma_persona_gt": False, "score": s2, "umbral": umbral_def},
        {"par_id": "A2_vs_B1", "misma_persona_gt": False, "score": s3, "umbral": umbral_def},
    ]


def normalizar_condiciones(metricas: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normaliza la lista de 11 condiciones evaluadas en AR-LQ."""
    arlq = pick(metricas, "arlq", default={})
    raw = pick(metricas, "condiciones", default=None)
    if not raw:
        raw = pick(arlq, "condiciones", "conditions", default=[])

    if isinstance(raw, dict):
        lista = []
        for k, v in raw.items():
            if isinstance(v, dict):
                d = dict(v)
                d.setdefault("condicion", k)
                lista.append(d)
        return lista
    return list(raw) if isinstance(raw, Iterable) else []


def construir_tabla_datasets(auditoria: Dict[str, Any]) -> str:
    """Construye tabla_datasets.tex con las cifras exactas de auditoría."""
    ext = pick(auditoria, "extraccion_zip", default={})
    orl_zip = pick(ext, "ORL", default={})
    arlq_zip = pick(ext, "faces_ARLQ", default={})
    orl_aud = pick(auditoria, "orl", default={})
    arlq_aud = pick(auditoria, "arlq", default={})
    bas_aud = pick(auditoria, "basico", default={})

    n_bas = int(pick(bas_aud, "total_imagenes", default=3))
    n_orl = int(pick(orl_aud, "total_imagenes_png", default=400))
    excl_orl = int(pick(orl_zip, "entradas_basura_excluidas", default=403))
    n_arlq = int(pick(arlq_aud, "total_imagenes_png", default=3600))
    excl_arlq = int(pick(arlq_zip, "entradas_basura_excluidas", default=3602))

    filas = [
        r"{\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{lrrrrll}\toprule",
        r"Conjunto / partición & Suj. & Muest./suj. & Válidas & Excl.\ ZIP & Modo origen & Resolución (px)\\\midrule",
        rf"Caso básico ($A_1, A_2, B_1$) & 2 & 2 / 1 & {fmt_int_tex(n_bas)} & 0 & \texttt{{RGBA}}$\to$\texttt{{RGB}} & $458\times586$--$514\times724$\\",
        rf"\texttt{{ORL}} completo & 40 & 10 & {fmt_int_tex(n_orl)} & {fmt_int_tex(excl_orl)} & Gris (\texttt{{L}}, 8-bit) & $80\times80$\\",
        r"\texttt{AR-LQ} orig.\ (\texttt{01--26}) & 100 & 26 & 2\,600 & -- & Gris (\texttt{L}, 8-bit) & $120\times165$\\",
        r"\texttt{AR-LQ} \emph{low-res} (\texttt{L1--L5}) & 100 & 5 & 500 & -- & Gris (\texttt{L}, 8-bit) & $48\times66$ a $5\times7$\\",
        r"\texttt{AR-LQ} \emph{blur} (\texttt{B1--B5}) & 100 & 5 & 500 & -- & Gris (\texttt{L}, 8-bit) & $120\times165$\\\midrule",
        rf"\textbf{{Subtotal \texttt{{AR-LQ}}}} & \textbf{{100}} & \textbf{{36}} & \textbf{{{fmt_int_tex(n_arlq)}}} & \textbf{{{fmt_int_tex(excl_arlq)}}} & \textbf{{Gris (\texttt{{L}})}} & $120\times165$ a $5\times7$\\\bottomrule",
        r"\end{tabular}}",
    ]
    return "\n".join(filas) + "\n"


def construir_tabla_basico(
    comps: List[Dict[str, Any]],
    info_imgs: Dict[str, Dict[str, Any]],
    umbral_def: float,
) -> str:
    """Construye tabla_basico.tex con scores, ángulos, normas AdaFace y decisión."""
    etiquetas_par = [
        (r"$A_1$ vs.\ $A_2$ (Streep 1 vs.\ Streep 2)", "A1", "A2"),
        (r"$A_1$ vs.\ $B_1$ (Streep 1 vs.\ A.\ Vidal)", "A1", "B1"),
        (r"$A_2$ vs.\ $B_1$ (Streep 2 vs.\ A.\ Vidal)", "A2", "B1"),
    ]
    lineas = [
        r"{\setlength{\tabcolsep}{4.8pt}",
        r"\begin{tabular}{llrrrl}\toprule",
        r"Par comparado & Relación real & $\|\mathbf{f}_1\|_2$ / $\|\mathbf{f}_2\|_2$ & Score $s$ & Ángulo $\alpha$ & Decisión ($s > \theta$)\\\midrule",
    ]
    for idx, (nombre_tex, c1, c2) in enumerate(etiquetas_par):
        c = comps[idx] if idx < len(comps) else {}
        sc = float(pick(c, "score", "score_flujo_docente", "score_coseno", default=0.0))
        th = float(pick(c, "umbral", "threshold", default=umbral_def))
        gt = bool(pick(c, "misma_persona_gt", "same_person", default=(idx == 0)))
        pred = bool(pick(c, "prediccion_misma_persona", default=(sc > th)))
        ang = angulo_grados(sc)
        n1 = info_imgs[c1]["norma"]
        n2 = info_imgs[c2]["norma"]
        rel_txt = "Misma persona" if gt else "Distinta persona"
        if pred and gt:
            dec_txt = "Aceptado (VP)"
        elif (not pred) and (not gt):
            dec_txt = "Rechazado (VN)"
        elif pred and (not gt):
            dec_txt = "Falsa aceptación (FP)"
        else:
            dec_txt = "Falso rechazo (FN)"

        lineas.append(
            rf"{nombre_tex} & {rel_txt} & {n1} / {n2} & ${fmt_dec(sc, 4)}$ & ${fmt_dec(ang, 2)}^{{\circ}}$ & {dec_txt}\\"
        )
    lineas.append(r"\bottomrule\end{tabular}}")
    return "\n".join(lineas) + "\n"


def construir_tabla_orl_pares(comps_orl: List[Dict[str, Any]], umbral_def: float) -> str:
    """Construye tabla_orl_pares.tex para las 4 comparaciones entre sujetos 18 y 19."""
    nombres_pares = [
        r"$A_{18}$ vs.\ $B_{18}$ (\texttt{18\_01}, \texttt{18\_02})",
        r"$A_{19}$ vs.\ $B_{19}$ (\texttt{19\_01}, \texttt{19\_02})",
        r"$A_{18}$ vs.\ $B_{19}$ (\texttt{18\_01}, \texttt{19\_02})",
        r"$A_{19}$ vs.\ $B_{18}$ (\texttt{19\_01}, \texttt{18\_02})",
    ]
    lineas = [
        r"{\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{llrrrl}\toprule",
        r"Par evaluado (\texttt{ORL}) & Tipo de par & Score $s$ & Ángulo $\alpha$ & Umbral $\theta$ & Decisión ($s > \theta$)\\\midrule",
    ]
    for idx, etiqueta in enumerate(nombres_pares):
        c = comps_orl[idx] if idx < len(comps_orl) else {}
        sc = float(pick(c, "score", "score_coseno", default=0.0))
        th = float(pick(c, "umbral", "threshold", default=umbral_def))
        gt = bool(pick(c, "misma_persona_gt", default=(idx < 2)))
        pred = bool(pick(c, "prediccion_misma_persona", default=(sc > th)))
        ang = angulo_grados(sc)
        tipo = "Genuino" if gt else "Impostor"
        dec = "Aceptado (VP)" if (pred and gt) else ("Rechazado (VN)" if (not pred and not gt) else "Error")
        lineas.append(
            rf"{etiqueta} & {tipo} & ${fmt_dec(sc, 4)}$ & ${fmt_dec(ang, 2)}^{{\circ}}$ & ${fmt_dec(th, 2)}$ & {dec}\\"
        )
    lineas.append(r"\bottomrule\end{tabular}}")
    return "\n".join(lineas) + "\n"


def construir_tabla_biometrica(orl: Dict[str, Any], arlq: Dict[str, Any]) -> str:
    """Construye tabla_biometrica.tex comparando ORL frente a AR-LQ."""
    v_orl = pick(orl, "verificacion_1a1", "stats", default=orl)
    v_orl_off = pick(orl, "verificacion_1a1_sin_diagonal", default={})
    id_orl = pick(orl, "identificacion_1aN", "identificacion_1n", default={})

    v_arlq = pick(arlq, "verificacion_1a1", "stats", default=arlq)
    v_arlq_off = pick(arlq, "verificacion_1a1_sin_diagonal", default={})
    id_arlq = pick(arlq, "identificacion_1aN_global", "identificacion_1aN", "identificacion_1n", default={})

    orl_gen = int(pick(v_orl, "n_genuine", default=4000))
    orl_gen_off = int(pick(v_orl_off, "n_genuine", default=3600))
    orl_imp = int(pick(v_orl, "n_impostor", default=156000))

    arlq_gen = int(pick(v_arlq, "n_genuine", default=129600))
    arlq_gen_off = int(pick(v_arlq_off, "n_genuine", default=126000))
    arlq_imp = int(pick(v_arlq, "n_impostor", default=12830400))

    orl_eer = leer_pct(v_orl, "eer_pct", "eer")
    arlq_eer = leer_pct(v_arlq, "eer_pct", "eer")
    orl_eer_off = leer_pct(v_orl_off, "eer_pct", "eer", default=orl_eer)
    arlq_eer_off = leer_pct(v_arlq_off, "eer_pct", "eer", default=arlq_eer)

    orl_fmr100 = leer_pct(v_orl, "fmr100_pct", "fmr100")
    arlq_fmr100 = leer_pct(v_arlq, "fmr100_pct", "fmr100")
    orl_fmr1000 = leer_pct(v_orl, "fmr1000_pct", "fmr1000")
    arlq_fmr1000 = leer_pct(v_arlq, "fmr1000_pct", "fmr1000")
    orl_zfmr = leer_pct(v_orl, "zerofmr_pct", "zerofmr", "zero_fmr", "fmr0")
    arlq_zfmr = leer_pct(v_arlq, "zerofmr_pct", "zerofmr", "zero_fmr", "fmr0")

    orl_r1 = float(pick(id_orl, "rank1_acc", "rank1_pct", "rank1", default=100.0))
    if orl_r1 <= 1.0:
        orl_r1 *= 100.0
    arlq_r1 = float(pick(id_arlq, "rank1_acc", "rank1_pct", "rank1", default=0.0))
    if arlq_r1 <= 1.0 and arlq_r1 > 0.0:
        arlq_r1 *= 100.0

    filas = [
        r"\begin{tabular}{lrr}\toprule",
        r"Indicador biométrico & Dataset \texttt{ORL} & Dataset \texttt{AR-LQ}\\\midrule",
        r"Sujetos $\times$ muestras ($N$ imágenes) & $40 \times 10$ ($400$) & $100 \times 36$ ($3\,600$)\\",
        rf"Comparaciones totales en $Z = XX^{{\mathsf{{T}}}}$ & {fmt_int_tex(orl_gen + orl_imp)} & {fmt_int_tex(arlq_gen + arlq_imp)}\\",
        rf"Pares genuinos (con diag.\ / sin diag.) & {fmt_int_tex(orl_gen)} / {fmt_int_tex(orl_gen_off)} & {fmt_int_tex(arlq_gen)} / {fmt_int_tex(arlq_gen_off)}\\",
        rf"Pares impostores ($y_i \neq y_j$) & {fmt_int_tex(orl_imp)} & {fmt_int_tex(arlq_imp)}\\",
        rf"Media y desv.\ est.\ genuina ($\mu_G \pm \sigma_G$) & ${fmt_dec(pick(v_orl, 'gmean'), 4)} \pm {fmt_dec(pick(v_orl, 'gstd'), 4)}$ & ${fmt_dec(pick(v_arlq, 'gmean'), 4)} \pm {fmt_dec(pick(v_arlq, 'gstd'), 4)}$\\",
        rf"Media y desv.\ est.\ impostora ($\mu_I \pm \sigma_I$) & ${fmt_dec(pick(v_orl, 'imean'), 4)} \pm {fmt_dec(pick(v_orl, 'istd'), 4)}$ & ${fmt_dec(pick(v_arlq, 'imean'), 4)} \pm {fmt_dec(pick(v_arlq, 'istd'), 4)}$\\",
        rf"Índice de decidibilidad ($d'$) & {fmt_dec(pick(v_orl, 'dprime', 'decidability'), 2)} & {fmt_dec(pick(v_arlq, 'dprime', 'decidability'), 2)}\\",
        rf"\emph{{Equal Error Rate}} ($\text{{EER}}$, \%) & {fmt_eer_pct(orl_eer)}\,\% & {fmt_eer_pct(arlq_eer)}\,\%\\",
        rf"$\text{{EER}}$ excluyendo diagonal $i \neq j$ (\%) & {fmt_eer_pct(orl_eer_off)}\,\% & {fmt_eer_pct(arlq_eer_off)}\,\%\\",
        rf"Umbral óptimo en el EER ($\theta_{{\text{{EER}}}}$) & {fmt_dec(pick(v_orl, 'eer_th', 'theta_eer'), 4)} & {fmt_dec(pick(v_arlq, 'eer_th', 'theta_eer'), 4)}\\",
        rf"$\text{{FMR100}}$ ($\text{{FNMR}}$ @ $\text{{FMR}}=1$\,\%) & {fmt_eer_pct(orl_fmr100)}\,\% & {fmt_dec(arlq_fmr100, 2)}\,\%\\",
        rf"$\text{{FMR1000}}$ ($\text{{FNMR}}$ @ $\text{{FMR}}=0{{,}}1$\,\%) & {fmt_eer_pct(orl_fmr1000)}\,\% & {fmt_dec(arlq_fmr1000, 2)}\,\%\\",
        rf"$\text{{ZeroFMR}}$ ($\text{{FNMR}}$ @ $\text{{FMR}}=0$\,\%) & {fmt_eer_pct(orl_zfmr)}\,\% & {fmt_dec(arlq_zfmr, 2)}\,\%\\",
        rf"Área bajo la curva ROC ($\text{{AUC}}$) & {fmt_dec(pick(v_orl, 'auc'), 5)} & {fmt_dec(pick(v_arlq, 'auc'), 4)}\\",
        rf"Norma media de calidad AdaFace ($\overline{{\|\mathbf{{f}}\|_2}}$) & {fmt_dec(pick(orl, 'adaface_norm_mean'), 2)} & {fmt_dec(pick(arlq, 'adaface_norm_mean'), 2)}\\",
        rf"Identificación 1:N cerrada (\emph{{Rank-1}}, galería \texttt{{01}}) & {fmt_dec(orl_r1, 2)}\,\% & {fmt_dec(arlq_r1, 2)}\,\%\\\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(filas) + "\n"


def construir_tabla_condiciones(
    condiciones: List[Dict[str, Any]],
    id_arlq_global: Dict[str, Any],
) -> str:
    """Construye tabla_condiciones_arlq.tex con las 11 condiciones de AR-LQ y resumen global."""
    max_r1 = max((float(pick(c, "rank1_acc", "rank1", default=0.0)) for c in condiciones), default=100.0)
    escala_r1 = 100.0 if max_r1 <= 1.000001 else 1.0
    max_tar = max((float(pick(c, "tar_at_045", "tar", default=0.0)) for c in condiciones), default=100.0)
    escala_tar = 100.0 if max_tar <= 1.000001 else 1.0

    lineas = [
        r"{\setlength{\tabcolsep}{4.8pt}",
        r"\begin{tabular}{llrrrrrr}\toprule",
        r"Condición & Índ.\ \texttt{yy} & Resolución & Consultas & Sim.\ $\bar{s}$ & Norma $\overline{\|\mathbf{f}\|_2}$ & $\text{TAR}_{0{,}45}$ (\%) & \emph{Rank-1} (\%)\\\midrule",
    ]
    for c in condiciones:
        nombre = escape_tex(pick(c, "condicion", "etiqueta_corta", "name", default="--"))
        yy = escape_tex(pick(c, "yy_indices", "yy", default="--"))
        res_tex = fmt_res_tex(str(pick(c, "resolucion", "resolution", default="--")))
        n_q = fmt_int_tex(pick(c, "n_queries", "queries", default=100))
        sim = fmt_dec(pick(c, "mean_score_vs_01", "mean_similarity", "mean_score"), 4)
        norma = fmt_dec(pick(c, "mean_adaface_norm", "mean_norm", "norm"), 2)
        tar_val = float(pick(c, "tar_at_045", "tar_pct", "tar", default=0.0)) * escala_tar
        r1_val = float(pick(c, "rank1_acc", "rank1_pct", "rank1", default=0.0)) * escala_r1
        lineas.append(
            rf"{nombre} & \texttt{{{yy}}} & {res_tex} & {n_q} & ${sim}$ & {norma} & {fmt_dec(tar_val, 2)} & {fmt_dec(r1_val, 2)}\\"
        )

    if id_arlq_global:
        n_tot = fmt_int_tex(pick(id_arlq_global, "n_queries", default=3500))
        sim_tot = fmt_dec(pick(id_arlq_global, "mean_score_vs_01"), 4)
        norm_tot = fmt_dec(pick(id_arlq_global, "mean_adaface_norm_all_queries"), 2)
        tar_tot = float(pick(id_arlq_global, "tar_at_045", default=0.0))
        if tar_tot <= 1.0 and max_tar <= 1.000001:
            tar_tot *= 100.0
        r1_tot = float(pick(id_arlq_global, "rank1_acc", default=0.0))
        if r1_tot <= 1.0 and max_r1 <= 1.000001:
            r1_tot *= 100.0
        lineas.append(r"\midrule")
        lineas.append(
            rf"\textbf{{Global consultas}} & \texttt{{02--36}} & Mixta & \textbf{{{n_tot}}} & \textbf{{{sim_tot}}} & \textbf{{{norm_tot}}} & \textbf{{{fmt_dec(tar_tot, 2)}}} & \textbf{{{fmt_dec(r1_tot, 2)}}}\\"
        )

    lineas.append(r"\bottomrule\end{tabular}}")
    return "\n".join(lineas) + "\n"


def buscar_condicion(condiciones: List[Dict[str, Any]], prefijo: str) -> Dict[str, Any]:
    """Busca una condición por prefijo ('Orig', 'B5', 'L2', 'L3', 'L4', 'L5')."""
    pref = prefijo.lower()
    for c in condiciones:
        etq = str(pick(c, "etiqueta_corta", "condicion", default="")).lower()
        nom = str(pick(c, "condicion", default="")).lower()
        if etq.startswith(pref) or nom.startswith(pref):
            return c
    return {}


def empaquetar_zip_overleaf(latex_dir: Path, zip_destino: Path) -> None:
    """Crea el paquete ZIP limpio y autocontenido para compilar directamente en Overleaf."""
    archivos_tex = [
        "main.tex",
        "autor.tex",
        "datos_resultados.tex",
        "tabla_datasets.tex",
        "tabla_basico.tex",
        "tabla_orl_pares.tex",
        "tabla_biometrica.tex",
        "tabla_condiciones_arlq.tex",
    ]
    zip_destino.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_destino, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for nombre in archivos_tex:
            ruta = latex_dir / nombre
            if not ruta.exists():
                raise FileNotFoundError(f"Falta archivo LaTeX requerido para Overleaf: {ruta}")
            zf.write(ruta, arcname=nombre)

        escudo = latex_dir / "img" / "escudo.png"
        if escudo.exists():
            zf.write(escudo, arcname="img/escudo.png")

        for fig_name in FIGURAS_REQUERIDAS:
            fig_path = latex_dir / "img" / fig_name
            if not fig_path.exists():
                raise FileNotFoundError(f"Falta figura individual requerida en LaTeX: {fig_path}")
            zf.write(fig_path, arcname=f"img/{fig_name}")


def generate(work_dir: Path = DEFAULT_WORK, compile_pdf: bool = True) -> Path:
    """Genera macros y tablas .tex desde metricas.json, compila main.pdf y crea el ZIP Overleaf."""
    results_dir = work_dir / "resultados"
    latex_dir = work_dir / "latex"
    img_src_dir = work_dir / "img"
    latex_img_dir = latex_dir / "img"
    latex_img_dir.mkdir(parents=True, exist_ok=True)

    metricas_path = results_dir / "metricas.json"
    if not metricas_path.exists():
        raise FileNotFoundError(
            f"No existe {metricas_path}. Ejecute primero ejecutar_experimentos.py."
        )
    metricas = json.loads(metricas_path.read_text(encoding="utf-8"))

    auditoria = pick(metricas, "auditoria", default=None)
    if not auditoria:
        aud_path = results_dir / "auditoria_datasets.json"
        auditoria = json.loads(aud_path.read_text(encoding="utf-8")) if aud_path.exists() else {}

    entorno = pick(metricas, "entorno", "environment", default={})
    basic = pick(metricas, "basic_example", "basico", default={})
    orl = pick(metricas, "orl", default={})
    arlq = pick(metricas, "arlq", default={})
    condiciones = normalizar_condiciones(metricas)

    umbral_def = float(pick(entorno, "umbral_referencia", "threshold", default=pick(basic, "threshold", default=0.45)))
    cuda_ok = bool(pick(entorno, "cuda_disponible", default=False))
    gpu_nom = str(pick(entorno, "gpu_nombre", default="GPU CUDA" if cuda_ok else "CPU"))
    disp_str = f"CUDA ({gpu_nom})" if (cuda_ok and "cpu" not in gpu_nom.lower()) else gpu_nom

    # Caso básico
    info_imgs = {cod: extraer_info_imagen_basica(basic, cod) for cod in ("A1", "A2", "B1")}
    comps_bas = normalizar_comparaciones_basico(basic, umbral_def)
    s_mm = float(pick(comps_bas[0], "score", "score_flujo_docente", default=0.0))
    s_m1a = float(pick(comps_bas[1], "score", "score_flujo_docente", default=0.0))
    s_m2a = float(pick(comps_bas[2], "score", "score_flujo_docente", default=0.0))

    # Pares ORL 18 y 19
    comps_orl = pick(orl, "comparaciones_individuales", "individual_comparisons", default=[])
    sc_orl = [float(pick(comps_orl[i], "score", default=0.0)) if i < len(comps_orl) else 0.0 for i in range(4)]

    # Estadísticas ORL y AR-LQ
    v_orl = pick(orl, "verificacion_1a1", "stats", default=orl)
    v_orl_off = pick(orl, "verificacion_1a1_sin_diagonal", default={})
    id_orl = pick(orl, "identificacion_1aN", "identificacion_1n", default={})

    v_arlq = pick(arlq, "verificacion_1a1", "stats", default=arlq)
    v_arlq_off = pick(arlq, "verificacion_1a1_sin_diagonal", default={})
    id_arlq = pick(arlq, "identificacion_1aN_global", "identificacion_1aN", "identificacion_1n", default={})

    orl_r1 = float(pick(id_orl, "rank1_acc", "rank1_pct", "rank1", default=100.0))
    if orl_r1 <= 1.0:
        orl_r1 *= 100.0
    arlq_r1 = float(pick(id_arlq, "rank1_acc", "rank1_pct", "rank1", default=0.0))
    if 0.0 < arlq_r1 <= 1.0:
        arlq_r1 *= 100.0
    arlq_tar = float(pick(id_arlq, "tar_at_045", "tar_pct", "tar", default=0.0))
    if 0.0 < arlq_tar <= 1.0:
        arlq_tar *= 100.0

    max_r1_c = max((float(pick(c, "rank1_acc", "rank1", default=0.0)) for c in condiciones), default=100.0)
    esc_r1_c = 100.0 if max_r1_c <= 1.000001 else 1.0
    max_tar_c = max((float(pick(c, "tar_at_045", "tar", default=0.0)) for c in condiciones), default=100.0)
    esc_tar_c = 100.0 if max_tar_c <= 1.000001 else 1.0

    def macros_cond(prefijo_busqueda: str) -> Dict[str, str]:
        c = buscar_condicion(condiciones, prefijo_busqueda)
        return {
            "Sim": fmt_dec(pick(c, "mean_score_vs_01", "mean_similarity"), 4),
            "Norma": fmt_dec(pick(c, "mean_adaface_norm", "mean_norm"), 2),
            "TarPct": fmt_dec(float(pick(c, "tar_at_045", "tar", default=0.0)) * esc_tar_c, 2),
            "RankUnoPct": fmt_dec(float(pick(c, "rank1_acc", "rank1", default=0.0)) * esc_r1_c, 2),
        }

    c_orig = macros_cond("orig")
    c_b1 = macros_cond("b1")
    c_b4 = macros_cond("b4")
    c_b5 = macros_cond("b5")
    c_l1 = macros_cond("l1")
    c_l2 = macros_cond("l2")
    c_l3 = macros_cond("l3")
    c_l4 = macros_cond("l4")
    c_l5 = macros_cond("l5")

    macros: Dict[str, str] = {
        "DispositivoEjecucion": escape_tex(disp_str),
        "VersionPython": escape_tex(pick(entorno, "python_version", "python", default="3.11")),
        "VersionTorch": escape_tex(pick(entorno, "pytorch_version", "torch", default="2.x")),
        "UmbralDecision": fmt_dec(umbral_def, 2),
        # Caso básico
        "ProbAuno": info_imgs["A1"]["prob"],
        "BoxAuno": info_imgs["A1"]["bbox"],
        "CropDimAuno": info_imgs["A1"]["crop_dim"],
        "NormaAuno": info_imgs["A1"]["norma"],
        "ProbAdos": info_imgs["A2"]["prob"],
        "BoxAdos": info_imgs["A2"]["bbox"],
        "CropDimAdos": info_imgs["A2"]["crop_dim"],
        "NormaAdos": info_imgs["A2"]["norma"],
        "ProbBuno": info_imgs["B1"]["prob"],
        "BoxBuno": info_imgs["B1"]["bbox"],
        "CropDimBuno": info_imgs["B1"]["crop_dim"],
        "NormaBuno": info_imgs["B1"]["norma"],
        "ScoreMerylMeryl": fmt_dec(s_mm, 4),
        "AnguloMerylMeryl": fmt_dec(angulo_grados(s_mm), 2),
        "ScoreMerylUnoArturo": fmt_dec(s_m1a, 4),
        "AnguloMerylUnoArturo": fmt_dec(angulo_grados(s_m1a), 2),
        "ScoreMerylDosArturo": fmt_dec(s_m2a, 4),
        "AnguloMerylDosArturo": fmt_dec(angulo_grados(s_m2a), 2),
        # ORL individual
        "ScoreOrlDieciocho": fmt_dec(sc_orl[0], 4),
        "ScoreOrlDiecinueve": fmt_dec(sc_orl[1], 4),
        "ScoreOrlCruzadoUno": fmt_dec(sc_orl[2], 4),
        "ScoreOrlCruzadoDos": fmt_dec(sc_orl[3], 4),
        # ORL biométrico
        "OrlParesGenuinos": fmt_int_tex(pick(v_orl, "n_genuine", default=4000)),
        "OrlParesGenuinosSinDiag": fmt_int_tex(pick(v_orl_off, "n_genuine", default=3600)),
        "OrlParesImpostores": fmt_int_tex(pick(v_orl, "n_impostor", default=156000)),
        "OrlMediaGenuina": fmt_dec(pick(v_orl, "gmean"), 4),
        "OrlStdGenuina": fmt_dec(pick(v_orl, "gstd"), 4),
        "OrlMediaImpostora": fmt_dec(pick(v_orl, "imean"), 4),
        "OrlStdImpostora": fmt_dec(pick(v_orl, "istd"), 4),
        "OrlDPrime": fmt_dec(pick(v_orl, "dprime", "decidability"), 2),
        "OrlEerPct": fmt_eer_pct(leer_pct(v_orl, "eer_pct", "eer")),
        "OrlEerSinDiagPct": fmt_eer_pct(leer_pct(v_orl_off, "eer_pct", "eer")),
        "OrlThetaEer": fmt_dec(pick(v_orl, "eer_th", "theta_eer"), 4),
        "OrlFmrCienPct": fmt_eer_pct(leer_pct(v_orl, "fmr100_pct", "fmr100")),
        "OrlFmrMilPct": fmt_eer_pct(leer_pct(v_orl, "fmr1000_pct", "fmr1000")),
        "OrlZeroFmrPct": fmt_eer_pct(leer_pct(v_orl, "zerofmr_pct", "zerofmr", "zero_fmr", "fmr0")),
        "OrlAuc": fmt_dec(pick(v_orl, "auc"), 5),
        "OrlRankUnoPct": fmt_dec(orl_r1, 2),
        # AR-LQ biométrico
        "ArlqParesGenuinos": fmt_int_tex(pick(v_arlq, "n_genuine", default=129600)),
        "ArlqParesGenuinosSinDiag": fmt_int_tex(pick(v_arlq_off, "n_genuine", default=126000)),
        "ArlqParesImpostores": fmt_int_tex(pick(v_arlq, "n_impostor", default=12830400)),
        "ArlqMediaGenuina": fmt_dec(pick(v_arlq, "gmean"), 4),
        "ArlqStdGenuina": fmt_dec(pick(v_arlq, "gstd"), 4),
        "ArlqMediaImpostora": fmt_dec(pick(v_arlq, "imean"), 4),
        "ArlqStdImpostora": fmt_dec(pick(v_arlq, "istd"), 4),
        "ArlqDPrime": fmt_dec(pick(v_arlq, "dprime", "decidability"), 2),
        "ArlqEerPct": fmt_dec(leer_pct(v_arlq, "eer_pct", "eer"), 2),
        "ArlqEerSinDiagPct": fmt_dec(leer_pct(v_arlq_off, "eer_pct", "eer"), 2),
        "ArlqThetaEer": fmt_dec(pick(v_arlq, "eer_th", "theta_eer"), 4),
        "ArlqFmrCienPct": fmt_dec(leer_pct(v_arlq, "fmr100_pct", "fmr100"), 2),
        "ArlqFmrMilPct": fmt_dec(leer_pct(v_arlq, "fmr1000_pct", "fmr1000"), 2),
        "ArlqZeroFmrPct": fmt_dec(leer_pct(v_arlq, "zerofmr_pct", "zerofmr", "zero_fmr", "fmr0"), 2),
        "ArlqAuc": fmt_dec(pick(v_arlq, "auc"), 4),
        "ArlqRankUnoGlobalPct": fmt_dec(arlq_r1, 2),
        "ArlqTarGlobalPct": fmt_dec(arlq_tar, 2),
        # Condiciones destacadas AR-LQ
        "CondOrigSim": c_orig["Sim"],
        "CondOrigNorma": c_orig["Norma"],
        "CondOrigTarPct": c_orig["TarPct"],
        "CondOrigRankUnoPct": c_orig["RankUnoPct"],
        "CondBunoNorma": c_b1["Norma"],
        "CondBcuatroSim": c_b4["Sim"],
        "CondBcuatroTarPct": c_b4["TarPct"],
        "CondBcuatroRankUnoPct": c_b4["RankUnoPct"],
        "CondBcincoSim": c_b5["Sim"],
        "CondBcincoNorma": c_b5["Norma"],
        "CondBcincoTarPct": c_b5["TarPct"],
        "CondBcincoRankUnoPct": c_b5["RankUnoPct"],
        "CondLunoSim": c_l1["Sim"],
        "CondLunoNorma": c_l1["Norma"],
        "CondLunoTarPct": c_l1["TarPct"],
        "CondLunoRankUnoPct": c_l1["RankUnoPct"],
        "CondLdosSim": c_l2["Sim"],
        "CondLdosNorma": c_l2["Norma"],
        "CondLdosTarPct": c_l2["TarPct"],
        "CondLdosRankUnoPct": c_l2["RankUnoPct"],
        "CondLtresSim": c_l3["Sim"],
        "CondLtresNorma": c_l3["Norma"],
        "CondLtresTarPct": c_l3["TarPct"],
        "CondLtresRankUnoPct": c_l3["RankUnoPct"],
        "CondLcuatroSim": c_l4["Sim"],
        "CondLcuatroNorma": c_l4["Norma"],
        "CondLcuatroTarPct": c_l4["TarPct"],
        "CondLcuatroRankUnoPct": c_l4["RankUnoPct"],
        "CondLcincoSim": c_l5["Sim"],
        "CondLcincoNorma": c_l5["Norma"],
        "CondLcincoTarPct": c_l5["TarPct"],
        "CondLcincoRankUnoPct": c_l5["RankUnoPct"],
    }

    (latex_dir / "datos_resultados.tex").write_text(
        "% Generado automáticamente desde proceso/resultados/metricas.json. No editar manualmente.\n"
        + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
        + "\n",
        encoding="utf-8",
    )

    (latex_dir / "tabla_datasets.tex").write_text(
        construir_tabla_datasets(auditoria), encoding="utf-8"
    )
    (latex_dir / "tabla_basico.tex").write_text(
        construir_tabla_basico(comps_bas, info_imgs, umbral_def), encoding="utf-8"
    )
    (latex_dir / "tabla_orl_pares.tex").write_text(
        construir_tabla_orl_pares(comps_orl, umbral_def), encoding="utf-8"
    )
    (latex_dir / "tabla_biometrica.tex").write_text(
        construir_tabla_biometrica(orl, arlq), encoding="utf-8"
    )
    (latex_dir / "tabla_condiciones_arlq.tex").write_text(
        construir_tabla_condiciones(condiciones, id_arlq), encoding="utf-8"
    )

    # Sincronizar figuras desde proceso/img/ hacia proceso/latex/img/ si existen
    if img_src_dir.exists():
        for archivo in sorted(img_src_dir.glob("*")):
            if archivo.suffix.lower() in {".pdf", ".png"}:
                destino = latex_img_dir / archivo.name
                if archivo.resolve() != destino.resolve():
                    shutil.copy2(archivo, destino)

    pdf_out = latex_dir / "main.pdf"
    if compile_pdf:
        faltantes = [f for f in FIGURAS_REQUERIDAS if not (latex_img_dir / f).exists()]
        if faltantes:
            raise FileNotFoundError(
                f"Faltan {len(faltantes)} figuras en {latex_img_dir}: {faltantes}. "
                "Ejecute primero generar_figuras.py."
            )
        pdflatex_bin = resolver_pdflatex()
        for pasada in (1, 2):
            proc = subprocess.run(
                [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                cwd=latex_dir,
                capture_output=True,
            )
            (latex_dir / f"compilacion_{pasada}.log").write_bytes(proc.stdout + proc.stderr)
            if proc.returncode != 0:
                cola = proc.stdout.decode("utf-8", errors="replace")[-6500:]
                print(cola)
                raise RuntimeError(
                    f"Fallo en pdflatex (pasada {pasada}); revise {latex_dir / 'main.log'}"
                )

        zip_path = work_dir / "entrega_latex_overleaf.zip"
        empaquetar_zip_overleaf(latex_dir, zip_path)
        print(f"[OK] Informe compilado exitosamente: {pdf_out} ({pdf_out.stat().st_size:,} bytes)")
        print(f"[OK] Paquete Overleaf generado: {zip_path} ({zip_path.stat().st_size:,} bytes)")

    return pdf_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera tablas LaTeX y compila main.pdf.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK,
        help="Directorio base `proceso/` (por defecto se infiere automáticamente).",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Solo escribe los archivos .tex de macros y tablas sin invocar pdflatex.",
    )
    args = parser.parse_args()
    generate(work_dir=args.work_dir.resolve(), compile_pdf=not args.no_compile)


if __name__ == "__main__":
    main()
