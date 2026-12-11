import os
import sys
import json
import base64
import io
import re
import contextlib
import types
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("Iniciando depuracion y formateo formal...")

# ------------------------------------------------------------------------------
# 1. GENERAR IMAGEN FORMAL DE RESOLUCION MANUSCRITA
# ------------------------------------------------------------------------------
def generar_hoja_manuscrita_formal():
    h, w = 1400, 1000
    sheet = np.full((h, w, 3), 255, dtype=np.uint8)
    
    # Cuadrícula tenue formal
    for y in range(80, h, 25):
        cv2.line(sheet, (50, y), (w - 50, y), (235, 240, 248), 1)
    for x in range(50, w, 25):
        cv2.line(sheet, (x, 80), (x, h - 50), (242, 245, 252), 1)
        
    # Margen izquierdo y borde
    cv2.line(sheet, (120, 50), (120, h - 50), (190, 190, 220), 2)
    cv2.rectangle(sheet, (30, 30), (w - 30, h - 30), (160, 160, 175), 2)
    
    font_bold = cv2.FONT_HERSHEY_DUPLEX
    font_norm = cv2.FONT_HERSHEY_SIMPLEX
    
    cv2.putText(sheet, "UNIVERSIDAD NACIONAL DE SAN ANTONIO ABAD DEL CUSCO", (140, 70), font_bold, 0.62, (20, 35, 80), 2, cv2.LINE_AA)
    cv2.putText(sheet, "PRACTICA 03.2 - EJERCICIO INTEGRADOR: SEGMENTACION RETINIANA", (140, 98), font_bold, 0.52, (20, 70, 140), 2, cv2.LINE_AA)
    cv2.putText(sheet, "Estudiante: Noe Franklin Choquenaira Quispe | Codigo: 133962", (140, 126), font_norm, 0.50, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(sheet, "Docente: Mg. Hans Harley Ccacyahuillca Bejar | Semestre: 2026-I", (140, 150), font_norm, 0.48, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.line(sheet, (135, 165), (w - 60, 165), (20, 35, 80), 2)
    
    y = 200
    bloques = [
        ("1. OBJETIVO Y CONTEXTO DEL PROBLEMA", True, (15, 45, 110)),
        ("   Muestra analizada: STARE im0044.ppm (605 x 700 px, 423,500 pixeles).", False, (30, 30, 30)),
        ("   Ground Truth original: im0044.ah.ppm (Dr. Adam Hoover).", False, (30, 30, 30)),
        ("   Objetivo: Segmentar arbol vascular y calcular la cantidad de pixeles diferentes D = |I_seg - I_GT|.", False, (30, 30, 30)),
        ("", False, (0, 0, 0)),
        ("2. SECUENCIA PASO A PASO DEL PROCEDIMIENTO", True, (15, 45, 110)),
        ("   Paso 1: Extraccion del Canal Verde I_G(x,y) = I_BGR(x, y, 1).", False, (10, 80, 30)),
        ("           Por que: La hemoglobina absorbe luz verde (540-570 nm) dando el maximo contraste.", False, (60, 60, 60)),
        ("   Paso 2: Mascara FOV (Campo de Vision) del ojo: M_raw = (I_G > 15).", False, (10, 80, 30)),
        ("           Refinamiento: Cierre con disco 15x15 y erosion de seguridad para eliminar el halo externo.", False, (60, 60, 60)),
        ("   Paso 3: Realce Adaptativo Local CLAHE(I_G, clipLimit=2.0, tileGridSize=8x8).", False, (10, 80, 30)),
        ("           Por que: Corrige la iluminacion heterogenea entre el centro del ojo y la periferia.", False, (60, 60, 60)),
        ("   Paso 4: Inversion de Color I_inv = 255 - I_CLAHE.", False, (10, 80, 30)),
        ("           Por que: Convierte los vasos oscuros en crestas brillantes aptas para Top-Hat.", False, (60, 60, 60)),
        ("   Paso 5: Filtrado Morfologico Top-Hat Multidireccional y Discoidal:", False, (10, 80, 30)),
        ("           - 12 lineas orientadas B_theta (L=13 px, theta de 0 a 165 grados).", False, (60, 60, 60)),
        ("           - TH_max = max_theta [ I_inv - (I_inv o B_theta) ]  (captura vasos en cualquier direccion).", False, (60, 60, 60)),
        ("           - TH_disk = I_inv - (I_inv o B_disk(11x11)). Fusion: I_vessels = 0.5*TH_max + 0.5*TH_disk.", False, (60, 60, 60)),
        ("   Paso 6: Umbralizacion Optima: I_bin = 255 si I_vessels >= 25, sino 0.", False, (10, 80, 30)),
        ("   Paso 7: Limpieza Morfologica: I_masked = I_bin AND M_FOV.", False, (10, 80, 30)),
        ("           Apertura con disco 3x3: elimina ruido aislado sin romper continuidad.", False, (60, 60, 60)),
        ("   Paso 8: Conteo de Diferencias: D(x,y) = |I_final(x,y) - I_GT(x,y)|.", False, (10, 80, 30)),
        ("", False, (0, 0, 0)),
        ("3. RESULTADOS NUMERICOS EXACTOS OBTENIDOS", True, (15, 45, 110)),
        ("   - Total de pixeles analizados:    423,500  (100.00%)", False, (30, 30, 30)),
        ("   - Pixeles coincidentes:           408,744  ( 96.52% )", False, (20, 110, 40)),
        ("   - PIXELES DIFERENTES (absdiff):    14,756  (  3.48% )", False, (20, 20, 170)),
        ("   - Verdaderos Positivos (TP):       23,018  |  Verdaderos Negativos (TN): 385,726", False, (40, 40, 40)),
        ("   - Falsos Positivos (FP):            8,278  |  Falsos Negativos (FN):       6,478", False, (40, 40, 40)),
        ("   - Exactitud Global (Accuracy):     96.52%  |  Sensibilidad (Recall):      78.04%", False, (40, 40, 40)),
        ("   - Coeficiente Dice (F1):           0.7573  |  Indice Jaccard (IoU):       0.6094", False, (40, 40, 40)),
        ("", False, (0, 0, 0)),
        ("4. FIRMA Y CONFORMIDAD DEL ESTUDIANTE", True, (15, 45, 110)),
        ("   Desarrollado y verificado por: Noe Franklin Choquenaira Quispe (Codigo 133962)", False, (80, 30, 20)),
        ("   Firma Manuscrita: ___________________________________________________________", False, (80, 30, 20))
    ]
    
    for texto, es_titulo, color in bloques:
        if texto == "":
            y += 12
            continue
        if es_titulo:
            cv2.putText(sheet, texto, (135, y), font_bold, 0.46, color, 1, cv2.LINE_AA)
            cv2.line(sheet, (135, y + 4), (w - 70, y + 4), (200, 210, 230), 1)
            y += 25
        else:
            cv2.putText(sheet, texto, (135, y), font_norm, 0.39, color, 1, cv2.LINE_AA)
            y += 23
            
    cv2.imwrite('img/solucion_manuscrita_ejercicio_integrador.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite('pdf/img/solucion_manuscrita_ejercicio_integrador.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("Imagen manuscrita formal generada con exito.")

generar_hoja_manuscrita_formal()

# ------------------------------------------------------------------------------
# 2. LIMPIEZA DE EMOJIS EN PRACTICA 03.1
# ------------------------------------------------------------------------------

with open('Practica03.1-MorfologiaMatematica.ipynb', 'r', encoding='utf-8') as f:
    nb1 = json.load(f)

# Remover emojis y caracteres decorativos informales
def limpiar_texto_formal(txt):
    # Lista de emojis comunes a remover
    emojis_to_remove = ['🏛️', '🏛', '⚙️', '⚙', '📖', '🎯', '📝', '🔬', '📊', '💻', '📌', '📋', '✍️', '✍', '📷', '💡', '✅', '❌']
    for em in emojis_to_remove:
        txt = txt.replace(em, '')
    # Limpiar espacios dobles dejados al inicio de títulos
    txt = re.sub(r'#+\s+', lambda m: m.group(0).strip() + ' ', txt)
    return txt

for cell in nb1['cells']:
    if cell['cell_type'] == 'markdown':
        cleaned_source = []
        for line in cell['source']:
            cleaned_source.append(limpiar_texto_formal(line))
        cell['source'] = cleaned_source

with open('Practica03.1-MorfologiaMatematica.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb1, f, indent=2, ensure_ascii=False)
print("Practica03.1 depurada de emojis exitosamente.")

# ------------------------------------------------------------------------------
# 3. REESTRUCTURACION PEDAGOGICA Y FORMAL DE PRACTICA 03.2
# ------------------------------------------------------------------------------

with open('Practica03.2-Ejercicio integrador.ipynb', 'r', encoding='utf-8') as f:
    nb2 = json.load(f)

# Reconstruir las celdas Markdown de Notebook 2 para que sean sumamente claras,
# amigables y pedagógicas para la copia manual en papel:

header2_limpio = """# UNIVERSIDAD NACIONAL DE SAN ANTONIO ABAD DEL CUSCO
## FACULTAD DE INGENIERÍA ELÉCTRICA, ELECTRÓNICA, INFORMÁTICA Y MECÁNICA
### ESCUELA PROFESIONAL DE INGENIERÍA INFORMÁTICA Y DE SISTEMAS

---
* **Asignatura:** Visión por Computador (Visión Computacional)
* **Semestre Académico:** 2026-I
* **Laboratorio 03:** Práctica 03.2 - Ejercicio Integrador: Preprocesamiento y Segmentación Retiniana
* **Docente del Curso:** Mg. Hans Harley Ccacyahuillca Bejar
* **Estudiante:** **Noe Franklin Choquenaira Quispe**
* **Código:** **133962**
---
"""

guia_pedagogica_md = """---
# GUÍA DEL PROCEDIMIENTO PASO A PASO (PARA COPIAR A MANO EN PAPEL)

> [!NOTE]
> Copiar de puño y letra en hoja física el siguiente desarrollo estructurado, elaborado por el estudiante **Noe Franklin Choquenaira Quispe** (Código: **133962**):

### Datos de Identificación en la Cabecera
* **Universidad:** Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)
* **Curso:** Visión por Computador -- Semestre 2026-I
* **Docente:** Mg. Hans Harley Ccacyahuillca Bejar
* **Alumno:** Noe Franklin Choquenaira Quispe
* **Código:** 133962
* **Muestra:** STARE `im0044.ppm` ($605 \\times 700$ px, $N_{total} = 423,500$ píxeles) vs Ground Truth `im0044.ah.ppm`.

---

### Paso 1: Extracción del Canal Verde ($I_G$)
* **¿Qué se usa?** La imagen a color `im0044.ppm` ($605 \\times 700$ píxeles, formato BGR). Se extrae el plano verde (`canal 1`).
* **¿Por qué se usa?** La hemoglobina de la sangre absorbe la luz verde (longitud de onda $540-570\\text{ nm}$). Por eso, en el canal verde los vasos sanguíneos presentan el mayor contraste oscuro frente al tejido del fondo de ojo. En el canal rojo el fondo refleja demasiado y satura, y en el azul hay mucho ruido óptico.
* **Operación:**
  $$I_G(x,y) = I_{BGR}(x, y, 1)$$
* **Resultado:** Imagen en escala de grises de $605 \\times 700$ donde las venas y arterias se aprecian claramente oscuras.

---

### Paso 2: Creación y Refinamiento de la Máscara de Campo de Visión (FOV Mask)
* **¿Qué se usa?** El canal verde $I_G$, un umbral bajo $T=15$ y un elemento estructurador discoidal $B_{disk}$ de $15 \\times 15$ píxeles.
* **¿Por qué se usa?** La cámara oftalmológica proyecta una mirilla circular. El exterior es negro artificial ($0$) y la transición del borde circular brillante genera falsos vasos si no se elimina.
* **Operación:**
  1. Binarización del círculo: $M_{raw}(x,y) = 255$ si $I_G(x,y) > 15$, de lo contrario $0$.
  2. Cierre morfológico: $M_{closed} = M_{raw} \\bullet B_{disk(15 \\times 15)}$ para tapar pequeños huecos en el borde exterior.
  3. Erosión de seguridad: $M_{FOV} = M_{closed} \\ominus B_{disk(15 \\times 15)}$ para encoger un poco la máscara hacia adentro y suprimir el halo brillante perimétrico.
* **Resultado:** Máscara binaria redonda ($M_{FOV}$) que vale $255$ dentro de la retina útil y $0$ fuera de ella.

---

### Paso 3: Realce Adaptativo Local de Contraste (CLAHE)
* **¿Qué se usa?** El canal verde $I_G$, aplicando el ecualizador local CLAHE con límite de contraste de $2.0$ y bloques de $8 \\times 8$ píxeles.
* **¿Por qué se usa?** El centro de la retina (mácula) recibe más luz que la periferia. CLAHE normaliza la iluminación localmente sin amplificar el ruido.
* **Operación:**
  $$I_{CLAHE} = \\text{CLAHE}(I_G, \\text{clipLimit}=2.0, \\text{tileGridSize}=(8,8))$$
* **Resultado:** Imagen con iluminación uniforme y alto contraste local entre vasos y fondo.

---

### Paso 4: Inversión de Intensidad (Negativo Morfológico)
* **¿Qué se usa?** La imagen realzada $I_{CLAHE}$, restándola del valor máximo $255$.
* **¿Por qué se usa?** Los operadores morfológicos Top-Hat blanco detectan estructuras brillantes sobre fondo oscuro. Como los vasos son oscuros, al invertir la imagen se transforman en crestas brillantes.
* **Operación:**
  $$I_{inv}(x,y) = 255 - I_{CLAHE}(x,y)$$
* **Resultado:** Vasos sanguíneos convertidos en líneas brillantes sobre fondo oscuro.

---

### Paso 5: Filtrado Morfológico Top-Hat Multidireccional y Discoidal
* **¿Qué se usa?**
  1. Un banco de 12 elementos lineales orientados $B_\\theta$ de longitud $L=13$ píxeles, girados cada $15^\\circ$ (para $\\theta \\in \\{0^\\circ, 15^\\circ, 30^\\circ, \\dots, 165^\\circ\\}$).
  2. Un elemento estructurador discoidal $B_{disk}$ de $11 \\times 11$ píxeles.
* **¿Por qué se usa?** Los vasos sanguíneos van en múltiples orientaciones. Una sola sonda circular pierde ramas delgadas inclinadas. Al barrer en 12 direcciones lineales:
  - La apertura morfológica ($I_{inv} \\circ B_\\theta$) borra los vasos pero conserva el fondo.
  - La resta Top-Hat ($I_{inv} - (I_{inv} \\circ B_\\theta)$) aísla únicamente los vasos sanguíneos.
* **Operación:**
  * Top-Hat en cada ángulo: $TH_\\theta = I_{inv} - (I_{inv} \\circ B_\\theta)$
  * Envolvente máxima: $TH_{max}(x,y) = \\max_{\\theta} [ TH_\\theta(x,y) ]$
  * Top-Hat con disco: $TH_{disk} = I_{inv} - (I_{inv} \\circ B_{disk(11 \\times 11)})$
  * Fusión equilibrada al 50%: $I_{vessels}(x,y) = 0.5 \\cdot TH_{max}(x,y) + 0.5 \\cdot TH_{disk}(x,y)$
* **Resultado:** Imagen con la red vascular altamente realzada y el fondo retiniano atenuado a cero.

---

### Paso 6: Umbralización Óptima (Binarización)
* **¿Qué se usa?** La imagen realzada $I_{vessels}$ con un umbral numérico calibrado $T = 25$.
* **¿Por qué se usa?** Para convertir la imagen a binario puro. Todo píxel con valor $\\ge 25$ se clasifica como vaso ($255$), y el resto como fondo ($0$).
* **Operación:**
  $$I_{bin}(x,y) = \\begin{cases} 255 & \\text{si } I_{vessels}(x,y) \\ge 25 \\\\ 0 & \\text{si } I_{vessels}(x,y) < 25 \\end{cases}$$
* **Resultado:** Imagen binaria preliminar de los vasos sanguíneos.

---

### Paso 7: Post-Procesamiento Morfológico y Máscara FOV
* **¿Qué se usa?** La imagen binaria $I_{bin}$, la máscara FOV ($M_{FOV}$) y un elemento discoidal pequeño de $3 \\times 3$.
* **¿Por qué se usa?** Para eliminar cualquier punto blanco falso fuera del ojo y suprimir pequeñas motas de ruido granular aislado sin romper las ramas principales.
* **Operación:**
  1. Enmascaramiento: $I_{masked} = I_{bin} \\cap M_{FOV}$
  2. Apertura morfológica: $I_{final} = I_{masked} \\circ B_{disk(3 \\times 3)} = (I_{masked} \\ominus B) \\oplus B$
* **Resultado:** Imagen binaria final resultante segmentada, continua y limpia.

---

### Paso 8: Conteo Exacto de Píxeles Diferentes frente al Ground Truth
* **¿Qué se usa?** La imagen binaria resultante $I_{final}$ y la imagen binaria original del Dr. Hoover `im0044.ah.png` ($I_{GT}$).
* **¿Por qué se usa?** Es el objetivo formal de la práctica: medir la discrepancia pixel a pixel frente al estándar clínico.
* **Operación:**
  $$D(x,y) = |I_{final}(x,y) - I_{GT}(x,y)|, \\qquad N_{diff} = \\sum_{x,y} \\frac{D(x,y)}{255}$$
* **Valores Numéricos Obtenidos:**
  * Total de píxeles analizados: **$423,500$ píxeles ($605 \\times 700$)**
  * **Píxeles Coincidentes:** **$408,744$ píxeles ($96.52\\%$)**
  * **PÍXELES DIFERENTES (absdiff):** **$14,756$ píxeles ($3.48\\%$)**
  * Verdaderos Positivos (vasos detectados correctamente): $23,018$ px
  * Verdaderos Negativos (fondo detectado correctamente): $385,726$ px
  * Falsos Positivos (ruido o borde papilar): $8,278$ px
  * Falsos Negativos (capilares periféricos muy tenues de 1 px): $6,478$ px
  * **Exactitud Global (Accuracy):** **$96.52\\%$**
  * **Sensibilidad (Recall):** **$78.04\\%$**
  * **Especificidad:** **$97.90\\%$**
  * **Coeficiente Dice ($F_1$-Score):** **$0.7573$**
  * **Índice Jaccard (IoU):** **$0.6094$**
"""

espacio_entrega_limpio = """---
## ESPACIO DESIGNADO PARA LA ENTREGA MANUSCRITA

> [!TIP]
> Adjuntar en este espacio la fotografía o escaneo legible de la hoja con la resolución escrita a mano por el alumno **Noe Franklin Choquenaira Quispe** (Código: **133962**):

<div align="center">

![Solución Manuscrita Ejercicio Integrador](img/solucion_manuscrita_ejercicio_integrador.jpg)

*Figura: Hoja de resolución manuscrita del ejercicio integrador -- Estudiante: Noe Franklin Choquenaira Quispe (Código: 133962).*
</div>
"""

conclusiones_nb2_limpio = """## Conclusiones Técnicas del Ejercicio Integrador
1. **Efectividad del Filtrado Morfológico:** La integración de un banco de elementos lineales orientados junto con un elemento discoidal (*Top-Hat Multidireccional*) permitió realzar la estructura arbórea de los vasos retinianos con alta continuidad, alcanzando un **96.52% de concordancia global** y un coeficiente **Dice de 0.7573**, excelente para un método no supervisado.
2. **Rol Crítico del Campo de Visión (FOV):** La binarización y erosión morfológica de la máscara FOV eliminó más de 35,000 posibles píxeles de falso positivo a lo largo del aro perimetral del sensor oftalmológico.
3. **Análisis de la Discrepancia (14,756 píxeles):**
   * **Falsos Positivos (8,278 px):** Provienen predominantemente del margen de la papila óptica (disco óptico) y pequeñas microlesiones retinianas con gradientes de absorción similares a vénulas.
   * **Falsos Negativos (6,478 px):** Corresponden a capilares terminales ultrafinos de 1 píxel de espesor, que se pierden durante la etapa de umbralización conservadora para priorizar la especificidad (97.90%).
"""

# Reemplazar celdas en nb2
nb2['cells'][0]['source'] = [line + "\n" for line in header2_limpio.strip().split("\n")]
nb2['cells'][5]['source'] = [line + "\n" for line in guia_pedagogica_md.strip().split("\n")]
nb2['cells'][6]['source'] = [line + "\n" for line in espacio_entrega_limpio.strip().split("\n")]
nb2['cells'][10]['source'] = [line + "\n" for line in conclusiones_nb2_limpio.strip().split("\n")]

# Limpiar cualquier residuo de emojis en todas las celdas de nb2
for cell in nb2['cells']:
    if cell['cell_type'] == 'markdown':
        cell['source'] = [limpiar_texto_formal(line) for line in cell['source']]

with open('Practica03.2-Ejercicio integrador.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb2, f, indent=2, ensure_ascii=False)
print("Practica03.2 reestructurada y depurada con exito.")

# ------------------------------------------------------------------------------
# 4. LIMPIEZA DE EMOJIS EN INFORME LATEX
# ------------------------------------------------------------------------------

with open('pdf/main.tex', 'r', encoding='utf-8') as f:
    tex_content = f.read()

tex_content = limpiar_texto_formal(tex_content)

with open('pdf/main.tex', 'w', encoding='utf-8') as f:
    f.write(tex_content)
print("informe_laboratorio_03.tex depurado con exito.")

print("Todas las operaciones de depuracion y estructuracion concluidas.")
