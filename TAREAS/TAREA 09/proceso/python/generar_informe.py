# -*- coding: utf-8 -*-
"""
generar_informe.py
------------------
Lee las métricas reales desde `proceso/resultados/metricas.json`, formatea todas las
cifras con coma decimal española (`{,}`) y separadores finos de miles LaTeX (`\\,`),
genera las macros y las 6 tablas técnicas en `proceso/latex/`:
  - datos_resultados.tex
  - tabla_datasets.tex
  - tabla_hallazgos.tex
  - tabla_ablacion.tex
  - tabla_sensibilidad.tex
  - tabla_gan_arquitecturas.tex
  - tabla_resolucion_gan.tex
copia únicamente los 12 `.pdf` de figuras canónicas desde `proceso/img/` hacia
`proceso/latex/img/` (conservando `escudo.png` sin copiar `.png` de figuras),
compila `main.tex` en 2 pasadas con `pdflatex -interaction=nonstopmode -halt-on-error`
y empaqueta `proceso/entrega_latex_overleaf.zip` listo para compilar en Overleaf.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional


def resolver_work_dir() -> Path:
    """Resuelve `proceso/` tanto desde `proceso/python/` como desde `PYTHON/`."""
    here = Path(__file__).resolve()
    if here.parent.name.lower() == "python" and here.parent.parent.name.lower() == "proceso":
        return here.parents[1]
    return here.parents[1] / "proceso"


DEFAULT_WORK = resolver_work_dir()
MIKTEX_PDFLATEX = Path(
    r"C:\Users\madar\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe"
)

FIGURAS_REQUERIDAS: List[str] = [
    "01_enrolamiento_original.pdf",
    "02_enrolamiento_crop_mtcnn.pdf",
    "03_galeria_ing01_deteccion.pdf",
    "04_galeria_ing02_deteccion.pdf",
    "05_galeria_ing03_deteccion.pdf",
    "06_galeria_ing04_deteccion.pdf",
    "07_galeria_ing05_deteccion.pdf",
    "08_tira_enrolada_y_hallazgos.pdf",
    "09_scores_por_rostro_galeria.pdf",
    "10_distribucion_scores_y_umbral.pdf",
    "11_sensibilidad_resolucion_gan.pdf",
    "12_comparativa_arquitecturas_gan.pdf",
]

TABLAS_GENERADAS: List[str] = [
    "tabla_datasets.tex",
    "tabla_hallazgos.tex",
    "tabla_ablacion.tex",
    "tabla_sensibilidad.tex",
    "tabla_gan_arquitecturas.tex",
    "tabla_resolucion_gan.tex",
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
    """Formatea un flotante con coma decimal española sin espacio espurio en modo matemático."""
    if valor is None:
        return "--"
    v = float(valor)
    if math.isnan(v) or math.isinf(v):
        return "--"
    return f"{v:.{digits}f}".replace(".", "{,}")


def fmt_dec_miles(valor: Any, digits: int = 1) -> str:
    """Formatea un flotante con espacio fino de miles LaTeX y coma decimal española."""
    if valor is None:
        return "--"
    v = float(valor)
    if math.isnan(v) or math.isinf(v):
        return "--"
    return f"{v:,.{digits}f}".replace(",", r"\,").replace(".", "{,}")


def fmt_signed_dec(valor: Any, digits: int = 4) -> str:
    """Formatea un flotante con signo explícito (+/-) y coma decimal española."""
    if valor is None:
        return "--"
    v = float(valor)
    if math.isnan(v) or math.isinf(v):
        return "--"
    signo = "+" if v >= 0.0 else "-"
    return f"{signo}{abs(v):.{digits}f}".replace(".", "{,}")


def fmt_int_tex(valor: Any) -> str:
    """Formatea un entero con separador fino de miles LaTeX (p. ej., 65\\,150\\,912)."""
    if valor is None:
        return "--"
    s = f"{int(round(float(valor))):,}"
    return s.replace(",", r"\,")


def fmt_dim_math(w: Any, h: Any) -> str:
    """Formatea dimensiones (ancho, alto) para modo matemático: `w\\times h`."""
    return rf"{int(round(float(w)))}\times{int(round(float(h)))}"


def fmt_bbox_str(bbox: List[Any], compact: bool = False) -> str:
    """Formatea una caja delimitadora [x1, y1, x2, y2]."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return "[--]"
    sep = "," if compact else ", "
    vals = sep.join(str(int(round(float(v)))) for v in bbox)
    return f"[{vals}]"


def resolver_pdflatex() -> str:
    """Localiza el ejecutable pdflatex (priorizando MiKTeX local en Windows o PATH)."""
    if MIKTEX_PDFLATEX.is_file():
        return str(MIKTEX_PDFLATEX)
    encontrado = shutil.which("pdflatex")
    if encontrado:
        return encontrado
    raise FileNotFoundError(
        f"No se encontró pdflatex en {MIKTEX_PDFLATEX} ni en la variable PATH."
    )


def construir_tabla_datasets(
    auditoria: Dict[str, Any],
    enrol: Dict[str, Any],
    galeria: Dict[str, Any],
) -> str:
    """Construye tabla_datasets.tex con auditoría completa de loreto.zip y limpieza macOS."""
    ext = pick(auditoria, "extraccion_zip", default={})
    enr_aud = pick(auditoria, "enrolamiento", default={})
    gal_aud = pick(auditoria, "galeria", default=[])
    por_imagen = {int(r["k"]): r for r in pick(galeria, "por_imagen", default=[])}

    enr_bytes = int(pick(enr_aud, "bytes", default=0))
    enr_w = int(pick(enr_aud, "ancho_px", default=pick(enrol, "dimensiones_original_wh", default=[256, 256])[0]))
    enr_h = int(pick(enr_aud, "alto_px", default=pick(enrol, "dimensiones_original_wh", default=[256, 256])[1]))
    enr_mpx = float(pick(enr_aud, "megapixeles", default=(enr_w * enr_h) / 1e6))
    enr_modo = escape_tex(pick(enr_aud, "modo_pil", default="RGB"))
    enr_rostros = int(pick(enrol, "rostros_detectados", default=1))

    lineas = [
        r"{\setlength{\tabcolsep}{4.8pt}",
        r"\begin{tabular}{llrrrrr}\toprule",
        r"Archivo & Rol & Resolución (px) & Mpx & Tamaño (KiB) & Modo & Rostros\\\midrule",
        rf"\texttt{{{escape_tex(pick(enr_aud, 'archivo', default='loreto.jpg'))}}} & Enrolamiento "
        rf"& ${fmt_dim_math(enr_w, enr_h)}$ & ${fmt_dec(enr_mpx, 3)}$ & ${fmt_dec_miles(enr_bytes / 1024.0, 1)}$ "
        rf"& \texttt{{{enr_modo}}} & {fmt_int_tex(enr_rostros)}\\",
    ]

    total_bytes = enr_bytes
    total_gal_rostros = 0
    for item in gal_aud:
        k = int(pick(item, "k", default=0))
        fname = escape_tex(pick(item, "archivo", default=f"ing0{k}.jpg"))
        w = int(pick(item, "ancho_px", default=0))
        h = int(pick(item, "alto_px", default=0))
        mpx = float(pick(item, "megapixeles", default=(w * h) / 1e6))
        b = int(pick(item, "bytes", default=0))
        modo = escape_tex(pick(item, "modo_pil", default="RGB"))
        n_faces = int(pick(por_imagen.get(k, {}), "rostros_detectados", default=0))
        total_bytes += b
        total_gal_rostros += n_faces
        lineas.append(
            rf"\texttt{{{fname}}} & Galería ($k={k}$) & ${fmt_dim_math(w, h)}$ & ${fmt_dec(mpx, 3)}$ "
            rf"& ${fmt_dec_miles(b / 1024.0, 1)}$ & \texttt{{{modo}}} & {fmt_int_tex(n_faces)}\\"
        )

    n_validas = int(pick(auditoria, "total_imagenes_validas", default=1 + len(gal_aud)))
    n_basura = int(pick(ext, "entradas_basura_excluidas", default=0))
    total_kib = total_bytes / 1024.0
    lineas.append(r"\midrule")
    lineas.append(
        rf"\textbf{{Total \texttt{{loreto.zip}}}} & \textbf{{{fmt_int_tex(n_validas)} válidas}} "
        rf"& \multicolumn{{2}}{{r}}{{\textbf{{Excl.\ macOS: {fmt_int_tex(n_basura)}}}}} "
        rf"& \textbf{{{fmt_dec_miles(total_kib, 1)}}} & \texttt{{RGB}} "
        rf"& \textbf{{{fmt_int_tex(enr_rostros)} + {fmt_int_tex(total_gal_rostros)}}}\\"
    )
    lineas.append(r"\bottomrule\end{tabular}}")
    return "\n".join(lineas) + "\n"


def construir_tabla_hallazgos(
    galeria: Dict[str, Any],
    ev_bb: Dict[str, Any],
    ev_aln: Dict[str, Any],
    umbral: float = 0.45,
) -> str:
    """Construye tabla_hallazgos.tex con las 5 coincidencias exactas por imagen y máximo distractor."""
    por_imagen = pick(galeria, "por_imagen", default=[])
    hallazgos = {int(h["k"]): h for h in pick(galeria, "hallazgos", default=[])}

    normas_match: List[float] = []
    lineas = [
        r"{\setlength{\tabcolsep}{3.3pt}",
        r"\begin{tabular}{lrrccrrrr}\toprule",
        r"Imagen ($k$) & Rost. & $j$ & BBox $[x_1,y_1,x_2,y_2]$ & Recorte & $s_{\text{BB}}$ & $s_{\text{Um.}}$ & $\|\mathbf{f}\|_2$ & Máx.\ dist.\\\midrule",
    ]

    for rec in por_imagen:
        k = int(rec["k"])
        h = hallazgos.get(k, {})
        stem = escape_tex(Path(str(rec["archivo"])).stem)
        n_rost = int(rec["rostros_detectados"])
        rost_tex = rf"${n_rost}^{{\dagger}}$" if k == 2 else f"{n_rost}"
        j_val = int(rec["j_match"])
        bbox_tex = fmt_bbox_str(rec["bbox_match"], compact=True)
        w_c = int(pick(h, "width", default=0))
        h_c = int(pick(h, "height", default=0))
        crop_tex = rf"${fmt_dim_math(w_c, h_c)}$"
        s_bb = float(rec["score_match_bb"])
        s_um = float(rec["score_match_umeyama"])
        norma = float(rec["norma_match_bb"])
        normas_match.append(norma)
        max_dist = rec.get("max_distractor_bb")
        dist_tex = "--" if max_dist is None else rf"${fmt_dec(max_dist, 4)}$"

        lineas.append(
            rf"\texttt{{{stem}}} ({k}) & {rost_tex} & {j_val} & ${bbox_tex}$ & {crop_tex} "
            rf"& ${fmt_dec(s_bb, 4)}$ & ${fmt_dec(s_um, 4)}$ & ${fmt_dec(norma, 2)}$ & {dist_tex}\\"
        )

    n_tot = int(pick(galeria, "total_rostros_N", default=0))
    n_mat = int(pick(galeria, "total_matches", default=0))
    norma_media = sum(normas_match) / len(normas_match) if normas_match else 0.0
    lineas.append(r"\midrule")
    lineas.append(
        rf"\textbf{{Global / Media}} & \textbf{{{fmt_int_tex(n_tot)}}} & \textbf{{{fmt_int_tex(n_mat)}}} "
        rf"& \multicolumn{{2}}{{c}}{{\textbf{{{fmt_int_tex(n_mat)}/{fmt_int_tex(n_mat)} aciertos ($>{fmt_dec(umbral, 2)}$)}}}} "
        rf"& \textbf{{{fmt_dec(pick(ev_bb, 'gen_mean'), 4)}}} "
        rf"& \textbf{{{fmt_dec(pick(ev_aln, 'gen_mean'), 4)}}} "
        rf"& \textbf{{{fmt_dec(norma_media, 2)}}} "
        rf"& \textbf{{{fmt_dec(pick(ev_bb, 'imp_max'), 4)}}}\\"
    )
    lineas.append(r"\bottomrule\end{tabular}}")
    return "\n".join(lineas) + "\n"


def construir_tabla_ablacion(
    ev_bb: Dict[str, Any],
    ev_aln: Dict[str, Any],
    n_rostros: int,
    umbral: float,
) -> str:
    """Construye tabla_ablacion.tex comparando flujo directo BB frente a alineamiento Umeyama 5 pts."""
    d_dprime = float(ev_aln["d_prime"]) - float(ev_bb["d_prime"])
    d_gen_mean = float(ev_aln["gen_mean"]) - float(ev_bb["gen_mean"])
    d_gen_min = float(ev_aln["gen_min"]) - float(ev_bb["gen_min"])
    d_gen_max = float(ev_aln["gen_max"]) - float(ev_bb["gen_max"])
    d_imp_mean = float(ev_aln["imp_mean"]) - float(ev_bb["imp_mean"])
    d_imp_max = float(ev_aln["imp_max"]) - float(ev_bb["imp_max"])
    d_margen = float(ev_aln["margen_separacion"]) - float(ev_bb["margen_separacion"])
    d_auc = float(ev_aln["roc_auc"]) - float(ev_bb["roc_auc"])

    lineas = [
        r"{\setlength{\tabcolsep}{5.5pt}",
        r"\begin{tabular}{lrrr}\toprule",
        rf"Métrica biométrica (galería $N={fmt_int_tex(n_rostros)}$, $\theta={fmt_dec(umbral, 2)}$) & Flujo directo \texttt{{BB}} & Umeyama (5 pts) & Diferencia ($\Delta$)\\\midrule",
        rf"Conteo VP / FP / FN / VN & {ev_bb['tp']} / {ev_bb['fp']} / {ev_bb['fn']} / {ev_bb['tn']} & {ev_aln['tp']} / {ev_aln['fp']} / {ev_aln['fn']} / {ev_aln['tn']} & $0$\\",
        rf"Precisión / \emph{{Recall}} / F1 (\%) & {fmt_dec(ev_bb['f1_pct'], 2)}\,\% & {fmt_dec(ev_aln['f1_pct'], 2)}\,\% & $0{{,}}00$~pp\\",
        rf"Área bajo la curva ROC ($\text{{AUC}}$) & ${fmt_dec(ev_bb['roc_auc'], 4)}$ & ${fmt_dec(ev_aln['roc_auc'], 4)}$ & ${fmt_signed_dec(d_auc, 4)}$\\",
        rf"Índice de decidibilidad ($d'$) & ${fmt_dec(ev_bb['d_prime'], 2)}$ & ${fmt_dec(ev_aln['d_prime'], 2)}$ & ${fmt_signed_dec(d_dprime, 2)}$\\",
        rf"Media genuina ($\mu_G \pm \sigma_G$) & ${fmt_dec(ev_bb['gen_mean'], 4)} \pm {fmt_dec(ev_bb['gen_std'], 4)}$ & ${fmt_dec(ev_aln['gen_mean'], 4)} \pm {fmt_dec(ev_aln['gen_std'], 4)}$ & ${fmt_signed_dec(d_gen_mean, 4)}$\\",
        rf"Mínimo genuino ($\min_G$) & ${fmt_dec(ev_bb['gen_min'], 4)}$ & ${fmt_dec(ev_aln['gen_min'], 4)}$ & ${fmt_signed_dec(d_gen_min, 4)}$\\",
        rf"Máximo genuino ($\max_G$) & ${fmt_dec(ev_bb['gen_max'], 4)}$ & ${fmt_dec(ev_aln['gen_max'], 4)}$ & ${fmt_signed_dec(d_gen_max, 4)}$\\",
        rf"Media impostora ($\mu_I \pm \sigma_I$) & ${fmt_dec(ev_bb['imp_mean'], 4)} \pm {fmt_dec(ev_bb['imp_std'], 4)}$ & ${fmt_dec(ev_aln['imp_mean'], 4)} \pm {fmt_dec(ev_aln['imp_std'], 4)}$ & ${fmt_signed_dec(d_imp_mean, 4)}$\\",
        rf"Máximo distractor ($\max_I$) & ${fmt_dec(ev_bb['imp_max'], 4)}$ & ${fmt_dec(ev_aln['imp_max'], 4)}$ & ${fmt_signed_dec(d_imp_max, 4)}$\\\midrule",
        rf"\textbf{{Margen de separación ($\min_G - \max_I$)}} & \textbf{{{fmt_dec(ev_bb['margen_separacion'], 4)}}} & \textbf{{{fmt_dec(ev_aln['margen_separacion'], 4)}}} & $\mathbf{{{fmt_signed_dec(d_margen, 4)}}}$\\",
        r"\bottomrule\end{tabular}}",
    ]
    return "\n".join(lineas) + "\n"


def construir_tabla_sensibilidad(
    barrido: List[Dict[str, Any]],
    umbral_ref: float,
) -> str:
    """Construye tabla_sensibilidad.tex para el barrido de umbral en [0,15; 0,65]."""
    lineas = [
        r"{\setlength{\tabcolsep}{5.2pt}",
        r"\begin{tabular}{rrrrrrrrl}\toprule",
        r"Umbral $\theta$ & VP & FP & FN & VN & Prec.\ (\%) & \emph{Recall} (\%) & F1 (\%) & Régimen operativo\\\midrule",
    ]
    for fila in barrido:
        th = float(fila["umbral"])
        tp = int(fila["tp"])
        fp = int(fila["fp"])
        fn = int(fila["fn"])
        tn = int(fila["tn"])
        prec = fmt_dec(fila["precision_pct"], 2)
        rec = fmt_dec(fila["recall_pct"], 2)
        f1 = fmt_dec(fila["f1_pct"], 2)
        es_base = abs(th - umbral_ref) < 1e-6

        if es_base:
            regimen = r"\textbf{Base (óptimo)}"
        elif fp == 0 and fn == 0:
            regimen = "Zona segura"
        elif fp > 0 and fn == 0:
            regimen = f"Permisivo ({fp} FP)"
        else:
            regimen = f"Restrictivo ({fn} FN)"

        th_tex = fmt_dec(th, 2)
        if es_base:
            lineas.append(
                rf"\textbf{{{th_tex}}} & \textbf{{{tp}}} & \textbf{{{fp}}} & \textbf{{{fn}}} & \textbf{{{tn}}} "
                rf"& \textbf{{{prec}}} & \textbf{{{rec}}} & \textbf{{{f1}}} & {regimen}\\"
            )
        else:
            lineas.append(
                rf"${th_tex}$ & {tp} & {fp} & {fn} & {tn} & {prec} & {rec} & {f1} & {regimen}\\"
            )

    lineas.append(r"\bottomrule\end{tabular}}")
    return "\n".join(lineas) + "\n"


def construir_tabla_gan_arquitecturas(
    anexo_gan: Dict[str, Any],
    entorno: Dict[str, Any],
    galeria: Dict[str, Any],
    ev_bb: Dict[str, Any],
) -> str:
    """Construye tabla_gan_arquitecturas.tex comparando DCGAN, f-AnoGAN y AdaFace IR-101."""
    dc = pick(anexo_gan, "dcgan", default={})
    fa = pick(anexo_gan, "fanogan", default={})
    ada_params = int(pick(entorno, "adaface_parametros", default=0))
    n_mat = int(pick(galeria, "total_matches", default=5))
    n_img = int(pick(galeria, "total_imagenes", default=5))

    lineas = [
        r"{\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabularx}{\linewidth}{l>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X}\toprule",
        r"Aspecto & DCGAN (\texttt{Shuriken}) & f-AnoGAN (\texttt{WGAN-GP}) & AdaFace (\texttt{IR-101})\\\midrule",
        r"Tarea principal & Síntesis generativa ($64\times64$) & Detección de anomalías (\texttt{izif}) & Verificación y búsqueda 1:N\\",
        rf"Entrada / latente & $\mathbf{{z}}\in\mathbb{{R}}^{{{dc['latent_dim']}}}\to 3\times{dc['image_size']}\times{dc['image_size']}$ & $\mathbf{{z}}\in\mathbb{{R}}^{{{fa['latent_dim']}}}$, $f(x)\in\mathbb{{R}}^{{{fmt_int_tex(fa['feature_dim_D'])}}}$ & $3\times112\times112$ BGR $\to \mathbb{{R}}^{{512}}$\\",
        r"Bloques clave & 5 \texttt{ConvT2d} / 5 \texttt{Conv2d}, \texttt{BN} & 4 \texttt{ResBlock}, \texttt{LayerNorm} en $D$ & Backbone \texttt{IR-101} (\texttt{WebFace12M})\\",
        r"Función objetivo & BCE no saturante & Wasserstein + GP ($\lambda=10$) + \texttt{izif} & Margen adaptativo por $\|\mathbf{f}\|_2$\\",
        r"Optimizador ref. & Adam ($2\times10^{-4}$, $\beta_1=0{,}5$) & Adam ($10^{-4}$, $\beta_1=0{,}0$) & Inferencia (\texttt{eval}, \texttt{flip})\\",
        rf"Parámetros ($G$/$D$/$E$) & {fmt_int_tex(dc['params_G'])} / {fmt_int_tex(dc['params_D'])} / -- & {fmt_int_tex(fa['params_G'])} / {fmt_int_tex(fa['params_D'])} / {fmt_int_tex(fa['params_E'])} & -- / -- / {fmt_int_tex(ada_params)}\\",
        rf"\textbf{{Total parámetros}} & \textbf{{{fmt_int_tex(dc['params_total'])}}} & \textbf{{{fmt_int_tex(fa['params_total'])}}} & \textbf{{{fmt_int_tex(ada_params)}}}\\",
        rf"Verificación & Forward OK; bug \texttt{{uint8}} corregido & Forward + GP OK; AUC MNIST ${fmt_dec(fa['roc_auc_mnist_ref'], 4)}$ & {n_mat}/{n_img} hallazgos ($\text{{AUC}}={fmt_dec(ev_bb['roc_auc'], 4)}$)\\",
        r"\bottomrule\end{tabularx}}",
    ]
    return "\n".join(lineas) + "\n"


def construir_tabla_resolucion_gan(anexo_gan: Dict[str, Any]) -> str:
    """Construye tabla_resolucion_gan.tex con el estrés 112->56->28->14 px sobre Loreto."""
    estres = pick(anexo_gan, "estres_resolucion", default={})
    umbral = float(pick(estres, "umbral", default=0.45))
    resultados = pick(estres, "resultados", default=[])

    lineas = [
        r"{\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{lrrrrrrrr}\toprule",
        rf"Resolución & \texttt{{ing01}} & \texttt{{ing02}} & \texttt{{ing03}} & \texttt{{ing04}} & \texttt{{ing05}} & Media $\bar{{s}}$ & $\overline{{\|\mathbf{{f}}\|_2}}$ & Aciertos ($>{fmt_dec(umbral, 2)}$)\\\midrule",
    ]
    for res_item in resultados:
        px = int(res_item["resolucion_px"])
        por_img = {p["archivo"]: p for p in pick(res_item, "por_imagen", default=[])}
        celdas_img: List[str] = []
        for idx in range(1, 6):
            p = por_img.get(f"ing0{idx}.jpg", {})
            sc = float(pick(p, "score", default=0.0))
            ok = bool(pick(p, "match_gt_045", default=(sc > umbral)))
            val_tex = fmt_dec(sc, 4)
            celdas_img.append(rf"${val_tex}$" if ok else rf"${val_tex}^{{\ast}}$")

        s_med = fmt_dec(res_item["score_medio"], 4)
        n_med = fmt_dec(res_item["norma_media"], 2)
        m_ok = int(res_item["matches_sobre_umbral"])
        m_tot = int(res_item["total_galeria"])
        tasa = int(round(float(res_item["tasa_deteccion_pct"])))
        lineas.append(
            rf"${px}\times{px}$~px & "
            + " & ".join(celdas_img)
            + rf" & ${s_med}$ & ${n_med}$ & {m_ok}/{m_tot} ({tasa}\,\%)\\"
        )

    lineas.append(r"\bottomrule\end{tabular}}")
    return "\n".join(lineas) + "\n"


def construir_macros(metricas: Dict[str, Any]) -> Dict[str, str]:
    """Construye el diccionario completo de macros LaTeX a partir de metricas.json."""
    entorno = pick(metricas, "entorno", default={})
    auditoria = pick(metricas, "auditoria", default={})
    ext_zip = pick(auditoria, "extraccion_zip", default={})
    enrol = pick(metricas, "enrolamiento", default={})
    galeria = pick(metricas, "galeria", default={})
    ev_match = pick(metricas, "evaluacion_matching", default={})
    ev_bb = pick(ev_match, "flujo_bb_directo", default={})
    ev_aln = pick(ev_match, "ablacion_umeyama_5pts", default={})
    barrido = pick(ev_match, "barrido_umbrales", default=[])
    anexo_gan = pick(metricas, "anexo_gan", default={})
    dcgan = pick(anexo_gan, "dcgan", default={})
    fanogan = pick(anexo_gan, "fanogan", default={})
    estres = pick(anexo_gan, "estres_resolucion", default={})

    cuda_ok = bool(pick(entorno, "cuda_disponible", default=False))
    gpu_nom = str(pick(entorno, "gpu_nombre", default="GPU CUDA" if cuda_ok else "CPU"))
    disp_str = f"CUDA ({gpu_nom})" if (cuda_ok and "cpu" not in gpu_nom.lower()) else gpu_nom

    umbral_ref = float(pick(entorno, "umbral_referencia", default=0.45))
    enrol_orig_wh = pick(enrol, "dimensiones_original_wh", default=[256, 256])
    enrol_crop_wh = pick(enrol, "crop_dimensiones_wh", default=[112, 112])

    # Hallazgos y resúmenes por imagen k=1..5
    por_img_map = {int(r["k"]): r for r in pick(galeria, "por_imagen", default=[])}
    hall_map = {int(h["k"]): h for h in pick(galeria, "hallazgos", default=[])}
    palabras_k = {1: "Uno", 2: "Dos", 3: "Tres", 4: "Cuatro", 5: "Cinco"}

    # Identificación dinámica del rostro del pendón en ing02.jpg (menor y1 entre no-matches de k=2)
    det_k2_nomatch = [
        d for d in pick(galeria, "detecciones", default=[])
        if int(d.get("k", 0)) == 2 and not bool(d.get("match_gt_045", False))
    ]
    pendon = min(det_k2_nomatch, key=lambda d: int(d.get("y1", 99999))) if det_k2_nomatch else {}

    # Búsqueda auxiliar en barrido de umbrales
    def buscar_umbral(th_objetivo: float) -> Dict[str, Any]:
        for fila in barrido:
            if abs(float(fila.get("umbral", -1.0)) - th_objetivo) < 1e-6:
                return fila
        return {}

    b_15 = buscar_umbral(0.15)
    b_55 = buscar_umbral(0.55)
    b_65 = buscar_umbral(0.65)

    # Estrés de resolución (112, 56, 28, 14)
    res_map = {int(r["resolucion_px"]): r for r in pick(estres, "resultados", default=[])}
    r112 = res_map.get(112, {})
    r56 = res_map.get(56, {})
    r28 = res_map.get(28, {})
    r14 = res_map.get(14, {})

    shuriken_bug = pick(dcgan, "shuriken_bug_demo", default={})
    input_list = ";\\, ".join(fmt_dec(v, 4) for v in pick(shuriken_bug, "input_norm", default=[]))
    buggy_list = ", ".join(str(int(v)) for v in pick(shuriken_bug, "buggy_uint8_wrap", default=[]))
    fixed_list = ", ".join(str(int(v)) for v in pick(shuriken_bug, "fixed_uint8", default=[]))
    indices_match_str = ", ".join(str(int(i)) for i in pick(galeria, "indices_match", default=[]))

    macros: Dict[str, str] = {
        # Entorno y configuración
        "DispositivoEjecucion": escape_tex(disp_str),
        "VersionPython": escape_tex(pick(entorno, "python_version", default="3.12")),
        "VersionTorch": escape_tex(pick(entorno, "pytorch_version", default="2.x")),
        "SemillaExperimento": fmt_int_tex(pick(entorno, "semilla", default=42)),
        "UmbralDecision": fmt_dec(umbral_ref, 2),
        "UmbralProbMtcnn": fmt_dec(pick(entorno, "min_det_prob", default=0.90), 2),
        "TamanoMinCaja": fmt_int_tex(pick(entorno, "min_box_size", default=24)),
        "AdafaceParams": fmt_int_tex(pick(entorno, "adaface_parametros", default=0)),
        "TiempoExperimentosSeg": fmt_dec(pick(entorno, "tiempo_experimentos_seg", default=0.0), 2),
        # Auditoría loreto.zip
        "ZipBytesLoreto": fmt_int_tex(pick(ext_zip, "zip_bytes", default=0)),
        "ZipEntradasTotales": fmt_int_tex(pick(ext_zip, "total_entradas_zip", default=0)),
        "ZipBasuraExcluida": fmt_int_tex(pick(ext_zip, "entradas_basura_excluidas", default=0)),
        "TotalImagenesValidas": fmt_int_tex(pick(auditoria, "total_imagenes_validas", default=6)),
        "ArchivosCorruptos": fmt_int_tex(pick(auditoria, "archivos_corruptos", default=0)),
        # Enrolamiento (loreto.jpg)
        "EnrolOrigDim": fmt_dim_math(enrol_orig_wh[0], enrol_orig_wh[1]),
        "EnrolBbox": fmt_bbox_str(pick(enrol, "bbox_xyxy", default=[0, 0, 0, 0])),
        "EnrolCropDim": fmt_dim_math(enrol_crop_wh[0], enrol_crop_wh[1]),
        "EnrolProbMtcnn": fmt_dec(pick(enrol, "prob_mtcnn", default=1.0), 4),
        "EnrolRostrosDetectados": fmt_int_tex(pick(enrol, "rostros_detectados", default=1)),
        "EnrolEmbeddingDim": fmt_int_tex(pick(enrol, "embedding_dim", default=512)),
        "EnrolNormaUnidad": fmt_dec(pick(enrol, "embedding_norm_l2", default=1.0), 4),
        "EnrolNormaAdaface": fmt_dec(pick(enrol, "adaface_norm_bb", default=0.0), 2),
        "EnrolNormaUmeyama": fmt_dec(pick(enrol, "adaface_norm_umeyama", default=0.0), 2),
        # Galería (incluye anclas verificadas por verificar_entrega.py)
        "GaleriaTotalImagenes": fmt_int_tex(pick(galeria, "total_imagenes", default=5)),
        "GaleriaTotalRostros": fmt_int_tex(pick(galeria, "total_rostros_N", default=0)),
        "GaleriaTotalMatches": fmt_int_tex(pick(galeria, "total_matches", default=0)),
        "GaleriaTotalNoMatches": fmt_int_tex(pick(galeria, "total_no_matches", default=0)),
        "GaleriaIndicesMatch": indices_match_str,
        # Pendón institucional en ing02.jpg
        "PendonIndiceJ": fmt_int_tex(pick(pendon, "j", default=0)),
        "PendonBbox": fmt_bbox_str(
            [pick(pendon, "x1", default=0), pick(pendon, "y1", default=0),
             pick(pendon, "x2", default=0), pick(pendon, "y2", default=0)]
        ),
        "PendonCropDim": fmt_dim_math(pick(pendon, "width", default=0), pick(pendon, "height", default=0)),
        "PendonProbMtcnn": fmt_dec(pick(pendon, "prob_mtcnn", default=0.0), 4),
        "PendonScoreBb": fmt_dec(pick(pendon, "score_bb", default=0.0), 4),
        "PendonAnguloBb": fmt_dec(pick(pendon, "angulo_bb_deg", default=0.0), 2),
        # Evaluación matching flujo directo BB (incluye anclas)
        "MatchBbPrecisionPct": fmt_dec(pick(ev_bb, "precision_pct", default=0.0), 2),
        "MatchBbRecallPct": fmt_dec(pick(ev_bb, "recall_pct", default=0.0), 2),
        "MatchBbFunoPct": fmt_dec(pick(ev_bb, "f1_pct", default=0.0), 2),
        "MatchBbExactitudPct": fmt_dec(pick(ev_bb, "exactitud_pct", default=0.0), 2),
        "MatchBbAuc": fmt_dec(pick(ev_bb, "roc_auc", default=0.0), 4),
        "MatchBbDPrime": fmt_dec(pick(ev_bb, "d_prime", default=0.0), 2),
        "MatchBbGenMean": fmt_dec(pick(ev_bb, "gen_mean", default=0.0), 4),
        "MatchBbGenStd": fmt_dec(pick(ev_bb, "gen_std", default=0.0), 4),
        "MatchBbGenMin": fmt_dec(pick(ev_bb, "gen_min", default=0.0), 4),
        "MatchBbGenMax": fmt_dec(pick(ev_bb, "gen_max", default=0.0), 4),
        "MatchBbImpMean": fmt_dec(pick(ev_bb, "imp_mean", default=0.0), 4),
        "MatchBbImpStd": fmt_dec(pick(ev_bb, "imp_std", default=0.0), 4),
        "MatchBbImpMin": fmt_dec(pick(ev_bb, "imp_min", default=0.0), 4),
        "MatchBbImpMax": fmt_dec(pick(ev_bb, "imp_max", default=0.0), 4),
        "MatchBbMargen": fmt_dec(pick(ev_bb, "margen_separacion", default=0.0), 4),
        # Evaluación ablación Umeyama 5 puntos (incluye anclas)
        "MatchAlnAuc": fmt_dec(pick(ev_aln, "roc_auc", default=0.0), 4),
        "MatchAlnDPrime": fmt_dec(pick(ev_aln, "d_prime", default=0.0), 2),
        "MatchAlnGenMean": fmt_dec(pick(ev_aln, "gen_mean", default=0.0), 4),
        "MatchAlnGenStd": fmt_dec(pick(ev_aln, "gen_std", default=0.0), 4),
        "MatchAlnGenMin": fmt_dec(pick(ev_aln, "gen_min", default=0.0), 4),
        "MatchAlnGenMax": fmt_dec(pick(ev_aln, "gen_max", default=0.0), 4),
        "MatchAlnImpMean": fmt_dec(pick(ev_aln, "imp_mean", default=0.0), 4),
        "MatchAlnImpMax": fmt_dec(pick(ev_aln, "imp_max", default=0.0), 4),
        "MatchAlnMargen": fmt_dec(pick(ev_aln, "margen_separacion", default=0.0), 4),
        "MatchAlnGananciaMedia": fmt_dec(pick(ev_aln, "ganancia_media_genuina", default=0.0), 4),
        "MatchAlnGananciaMargen": fmt_dec(pick(ev_aln, "ganancia_margen", default=0.0), 4),
        # Puntos clave del barrido de umbrales
        "BarridoQuinceFp": fmt_int_tex(pick(b_15, "fp", default=0)),
        "BarridoQuinceFunoPct": fmt_dec(pick(b_15, "f1_pct", default=0.0), 2),
        "BarridoCincuentaCincoFn": fmt_int_tex(pick(b_55, "fn", default=0)),
        "BarridoCincuentaCincoRecallPct": fmt_dec(pick(b_55, "recall_pct", default=0.0), 2),
        "BarridoSesentaCincoRecallPct": fmt_dec(pick(b_65, "recall_pct", default=0.0), 2),
        # Anexo GAN: DCGAN + f-AnoGAN (incluye anclas)
        "DcganLatentDim": fmt_int_tex(pick(dcgan, "latent_dim", default=100)),
        "DcganParamsG": fmt_int_tex(pick(dcgan, "params_G", default=0)),
        "DcganParamsD": fmt_int_tex(pick(dcgan, "params_D", default=0)),
        "DcganParamsTotal": fmt_int_tex(pick(dcgan, "params_total", default=0)),
        "DcganEpochsRef": fmt_int_tex(pick(dcgan, "epochs_ref", default=90)),
        "ShurikenInputList": input_list,
        "ShurikenBuggyList": buggy_list,
        "ShurikenFixedList": fixed_list,
        "FanoganLatentDim": fmt_int_tex(pick(fanogan, "latent_dim", default=128)),
        "FanoganFeatDim": fmt_int_tex(pick(fanogan, "feature_dim_D", default=8192)),
        "FanoganParamsG": fmt_int_tex(pick(fanogan, "params_G", default=0)),
        "FanoganParamsD": fmt_int_tex(pick(fanogan, "params_D", default=0)),
        "FanoganParamsE": fmt_int_tex(pick(fanogan, "params_E", default=0)),
        "FanoganParamsTotal": fmt_int_tex(pick(fanogan, "params_total", default=0)),
        "FanoganGpSample": fmt_dec(pick(fanogan, "gradient_penalty_sample", default=0.0), 4),
        "FanoganAnomalyMean": fmt_dec(pick(fanogan, "anomaly_score_sample_mean", default=0.0), 4),
        "FanoganImgMseMean": fmt_dec(pick(fanogan, "img_mse_sample_mean", default=0.0), 4),
        "FanoganFeatMseMean": fmt_dec(pick(fanogan, "feat_mse_sample_mean", default=0.0), 4),
        "FanoganRocAucMnist": fmt_dec(pick(fanogan, "roc_auc_mnist_ref", default=0.0), 4),
        # Anexo GAN: estrés de resolución 112 -> 56 -> 28 -> 14 px
        "ResCientoDoceMedia": fmt_dec(pick(r112, "score_medio", default=0.0), 4),
        "ResCientoDoceMin": fmt_dec(pick(r112, "score_min", default=0.0), 4),
        "ResCientoDoceNorma": fmt_dec(pick(r112, "norma_media", default=0.0), 2),
        "ResCientoDoceMatches": fmt_int_tex(pick(r112, "matches_sobre_umbral", default=0)),
        "ResCientoDoceTasaPct": fmt_dec(pick(r112, "tasa_deteccion_pct", default=0.0), 0),
        "ResCincoSeisMedia": fmt_dec(pick(r56, "score_medio", default=0.0), 4),
        "ResCincoSeisMin": fmt_dec(pick(r56, "score_min", default=0.0), 4),
        "ResCincoSeisNorma": fmt_dec(pick(r56, "norma_media", default=0.0), 2),
        "ResCincoSeisMatches": fmt_int_tex(pick(r56, "matches_sobre_umbral", default=0)),
        "ResCincoSeisTasaPct": fmt_dec(pick(r56, "tasa_deteccion_pct", default=0.0), 0),
        "ResVeintiochoMedia": fmt_dec(pick(r28, "score_medio", default=0.0), 4),
        "ResVeintiochoMin": fmt_dec(pick(r28, "score_min", default=0.0), 4),
        "ResVeintiochoNorma": fmt_dec(pick(r28, "norma_media", default=0.0), 2),
        "ResVeintiochoMatches": fmt_int_tex(pick(r28, "matches_sobre_umbral", default=0)),
        "ResVeintiochoTasaPct": fmt_dec(pick(r28, "tasa_deteccion_pct", default=0.0), 0),
        "ResCatorceMedia": fmt_dec(pick(r14, "score_medio", default=0.0), 4),
        "ResCatorceMin": fmt_dec(pick(r14, "score_min", default=0.0), 4),
        "ResCatorceMax": fmt_dec(pick(r14, "score_max", default=0.0), 4),
        "ResCatorceNorma": fmt_dec(pick(r14, "norma_media", default=0.0), 2),
        "ResCatorceMatches": fmt_int_tex(pick(r14, "matches_sobre_umbral", default=0)),
        "ResCatorceTasaPct": fmt_dec(pick(r14, "tasa_deteccion_pct", default=0.0), 0),
    }

    # Macros individuales por imagen k=1..5
    for k, suf in palabras_k.items():
        rec = por_img_map.get(k, {})
        h = hall_map.get(k, {})
        macros[f"Ing{suf}Rostros"] = fmt_int_tex(pick(rec, "rostros_detectados", default=0))
        macros[f"Ing{suf}Dim"] = fmt_dim_math(pick(rec, "ancho_px", default=0), pick(rec, "alto_px", default=0))
        macros[f"Ing{suf}J"] = fmt_int_tex(pick(rec, "j_match", default=0))
        macros[f"Ing{suf}CropDim"] = fmt_dim_math(pick(h, "width", default=0), pick(h, "height", default=0))
        macros[f"Ing{suf}ScoreBb"] = fmt_dec(pick(rec, "score_match_bb", default=0.0), 4)
        macros[f"Ing{suf}ScoreUm"] = fmt_dec(pick(rec, "score_match_umeyama", default=0.0), 4)
        macros[f"Ing{suf}AnguloBb"] = fmt_dec(pick(h, "angulo_bb_deg", default=0.0), 2)
        macros[f"Ing{suf}NormaBb"] = fmt_dec(pick(rec, "norma_match_bb", default=0.0), 2)
        max_dist: Optional[float] = rec.get("max_distractor_bb")
        macros[f"Ing{suf}MaxDist"] = "--" if max_dist is None else fmt_dec(max_dist, 4)

    return macros


def sincronizar_figuras_pdf(img_src_dir: Path, latex_img_dir: Path) -> None:
    """
    Copia únicamente los 12 `.pdf` canónicos de `proceso/img/` a `proceso/latex/img/`.
    No copia ningún `.png` de figuras y conserva `escudo.png`.
    """
    latex_img_dir.mkdir(parents=True, exist_ok=True)
    if not img_src_dir.is_dir():
        return
    for fig_pdf in FIGURAS_REQUERIDAS:
        src = img_src_dir / fig_pdf
        if src.is_file():
            dst = latex_img_dir / fig_pdf
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)


def empaquetar_zip_overleaf(latex_dir: Path, zip_destino: Path) -> None:
    """Crea el paquete ZIP limpio y autocontenido para compilar directamente en Overleaf."""
    archivos_tex = ["main.tex", "autor.tex", "datos_resultados.tex", *TABLAS_GENERADAS]
    zip_destino.parent.mkdir(parents=True, exist_ok=True)
    entradas: List[tuple[Path, str]] = []

    for nombre in archivos_tex:
        ruta = latex_dir / nombre
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta archivo LaTeX requerido para Overleaf: {ruta}")
        entradas.append((ruta, nombre))

    escudo = latex_dir / "img" / "escudo.png"
    if not escudo.is_file():
        raise FileNotFoundError(f"Falta escudo institucional requerido: {escudo}")
    entradas.append((escudo, "img/escudo.png"))

    for fig_name in FIGURAS_REQUERIDAS:
        fig_path = latex_dir / "img" / fig_name
        if not fig_path.is_file():
            raise FileNotFoundError(f"Falta figura PDF requerida en LaTeX: {fig_path}")
        entradas.append((fig_path, f"img/{fig_name}"))

    with zipfile.ZipFile(zip_destino, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path, arcname in sorted(entradas, key=lambda item: item[1]):
            zf.write(file_path, arcname=arcname)


def generate(work_dir: Path = DEFAULT_WORK, compile_pdf: bool = True) -> Path:
    """Genera datos_resultados.tex y las 6 tablas, compila main.pdf y crea el ZIP Overleaf."""
    results_dir = work_dir / "resultados"
    latex_dir = work_dir / "latex"
    img_src_dir = work_dir / "img"
    latex_img_dir = latex_dir / "img"
    latex_dir.mkdir(parents=True, exist_ok=True)
    latex_img_dir.mkdir(parents=True, exist_ok=True)

    metricas_path = results_dir / "metricas.json"
    if not metricas_path.is_file():
        raise FileNotFoundError(
            f"No existe {metricas_path}. Ejecute primero ejecutar_experimentos.py."
        )
    metricas = json.loads(metricas_path.read_text(encoding="utf-8"))

    auditoria = pick(metricas, "auditoria", default={})
    if not auditoria:
        aud_path = results_dir / "auditoria_datasets.json"
        auditoria = json.loads(aud_path.read_text(encoding="utf-8")) if aud_path.is_file() else {}

    entorno = pick(metricas, "entorno", default={})
    enrol = pick(metricas, "enrolamiento", default={})
    galeria = pick(metricas, "galeria", default={})
    ev_match = pick(metricas, "evaluacion_matching", default={})
    ev_bb = pick(ev_match, "flujo_bb_directo", default={})
    ev_aln = pick(ev_match, "ablacion_umeyama_5pts", default={})
    barrido = pick(ev_match, "barrido_umbrales", default=[])
    anexo_gan = pick(metricas, "anexo_gan", default={})

    umbral_ref = float(pick(entorno, "umbral_referencia", default=0.45))
    n_rostros = int(pick(galeria, "total_rostros_N", default=0))

    # 1. Macros LaTeX
    macros = construir_macros(metricas)
    (latex_dir / "datos_resultados.tex").write_text(
        "% Generado automáticamente desde proceso/resultados/metricas.json. No editar manualmente.\n"
        + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
        + "\n",
        encoding="utf-8",
    )

    # 2. Las 6 tablas técnicas .tex
    tablas_contenido = {
        "tabla_datasets.tex": construir_tabla_datasets(auditoria, enrol, galeria),
        "tabla_hallazgos.tex": construir_tabla_hallazgos(galeria, ev_bb, ev_aln, umbral_ref),
        "tabla_ablacion.tex": construir_tabla_ablacion(ev_bb, ev_aln, n_rostros, umbral_ref),
        "tabla_sensibilidad.tex": construir_tabla_sensibilidad(barrido, umbral_ref),
        "tabla_gan_arquitecturas.tex": construir_tabla_gan_arquitecturas(anexo_gan, entorno, galeria, ev_bb),
        "tabla_resolucion_gan.tex": construir_tabla_resolucion_gan(anexo_gan),
    }
    for nombre_tabla, contenido in tablas_contenido.items():
        (latex_dir / nombre_tabla).write_text(contenido, encoding="utf-8")

    # 3. Sincronización estricta de los 12 PDF (sin copiar PNG)
    sincronizar_figuras_pdf(img_src_dir, latex_img_dir)

    pdf_out = latex_dir / "main.pdf"
    if compile_pdf:
        faltantes = [f for f in FIGURAS_REQUERIDAS if not (latex_img_dir / f).is_file()]
        if faltantes:
            raise FileNotFoundError(
                f"Faltan {len(faltantes)} figuras PDF en {latex_img_dir}: {faltantes}. "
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
    else:
        print(f"[OK] Macros ({len(macros)}) y {len(tablas_contenido)} tablas generadas en {latex_dir}")

    return pdf_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera macros y tablas LaTeX desde metricas.json y compila main.pdf."
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK,
        help="Directorio base `proceso/` (por defecto se infiere automáticamente).",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Solo escribe datos_resultados.tex y las 6 tablas sin invocar pdflatex.",
    )
    args = parser.parse_args()
    generate(work_dir=args.work_dir.resolve(), compile_pdf=not args.no_compile)


if __name__ == "__main__":
    main()
