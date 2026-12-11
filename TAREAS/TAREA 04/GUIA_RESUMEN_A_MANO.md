# GUÍA MAESTRA: TRANSCRIPCIÓN A MANO (HOJA POR HOJA) Y GUION DE EXPOSICIÓN

**Curso:** Visión Computacional (UNSAAC)  
**Docente:** Ing. Hans Harley Ccacyahuillca Bejar  
**Estudiante:** Noe Franklin Choquenaira Quispe (Código: 133962)  
**Tema Asignado:** Algoritmo IFT (*Image Foresting Transform* / Transformada de Bosques de Imagen)  
**Puntaje:** 20 Puntos | **Fecha de Entrega:** Mañana a las 18:00 hrs.

---

## 📌 GUION DE EXPOSICIÓN ORAL (Para explicar en 2 minutos al Docente y Compañeros)

> **Si el profesor o tus compañeros te preguntan: *"Choquenaira, explique su algoritmo"*, di esto con total seguridad:**

1. **Definición Clave:**  
   *"Ingeniero, el algoritmo IFT (Transformada de Bosques de Imagen) fue propuesto por Falcão en 2004 en UNICAMP. Es un marco unificador de segmentación sobre grafos que generaliza el algoritmo de Dijkstra para múltiples semillas a la vez."*
2. **¿Por qué es Grafos y Crecimiento de Regiones a la vez?:**  
   *"Es **basado en grafos** porque modela los píxeles como nodos y las diferencias de color como pesos en las aristas, calculando un Bosque de Caminos Óptimos. Y es **crecimiento de regiones** porque las semillas de objeto y fondo crecen simultáneamente y compiten entre sí por costo a través de una cola de prioridad."*
3. **¿Qué resultados produce?:**  
   *"Produce simultáneamente 3 matrices: el mapa de Costos acumulados $C$, el mapa de Predecesores $P$ que guarda los árboles del bosque, y el mapa de Etiquetas $L$, que es directamente la **segmentación final**."*
4. **¿Cuál es su ventaja principal?:**  
   *"Que unifica Watershed y caminos mínimos, y gracias a la **Cola de Dial**, corre en **tiempo lineal $O(N)$**, siendo ultra eficiente para imágenes médicas o de alta resolución."*

---

## ✍️ HOJA 1 (A MANO): DEFINICIÓN, GRAFOS Y LOS 3 MAPAS DE SALIDA

### 1. ¿Qué es el Algoritmo IFT?
* **Nombre:** *Image Foresting Transform* (Transformada de Bosques de Imagen).
* **Autores:** Alexandre X. Falcão, Jorge Stolfi y Roberto Lotufo (IEEE TPAMI, 2004).
* **Concepto:** Modela la imagen como un grafo dirigido ponderado y resuelve un problema de **Bosque de Caminos Óptimos** (*Optimum-Path Forest*) enraizado en un conjunto de semillas $S$.
* **Analogía sencilla:** Es como frentes de crecimiento (por ejemplo, fuego controlado o agua coloreada) que parten de semillas rojas (objeto) y azules (fondo). Donde los frentes chocan por mayor resistencia del terreno (gradiente), se forma la frontera de segmentación.

### 2. Representación en Grafo $G = (V, A)$
* **Nodos ($V$):** Conjunto de todos los píxeles de la imagen $p = (x, y)$.
* **Aristas ($A$):** Conectividad espacial (4-vecindad $N_4$ u 8-vecindad $N_8$).
* **Pesos en las Aristas $w(p, q)$:** Diferencia local de intensidad (gradiente):
  $$w(p, q) = |I(p) - I(q)|$$
  *(Zonas planas tienen peso $\approx 0$; los bordes tienen peso alto).*
* **Función de Costo Máximo ($f_{\max}$ - Modelo Watershed):**
  $$f_{\max}(\pi \cdot \langle p, q \rangle) = \max\Big(f_{\max}(\pi), \, w(p, q)\Big)$$
  *(Busca el camino cuyo peor obstáculo sea el más bajo posible: camino minimax).*

### 3. Los Tres Mapas Fundamentales de Salida
| Mapa | Nombre | ¿Qué almacena? |
| :---: | :--- | :--- |
| **$C(p)$** | **Mapa de Costos** | Costo mínimo óptimo desde las semillas hasta el píxel $p$. |
| **$P(p)$** | **Mapa de Predecesores** | Píxel padre que colonizó a $p$ (forma los árboles del bosque). |
| **$L(p)$** | **Mapa de Etiquetas** | Etiqueta de la semilla conquistadora (**¡es la segmentación final!**). |

---

## ✍️ HOJA 2 (A MANO): PSEUDOCÓDIGO FORMAL Y COMPLEJIDAD

```text
ALGORITMO: Image Foresting Transform (IFT)
ENTRADA : Grafo G=(V, A), pesos w(p,q), semillas S con etiquetas lambda(s)
SALIDA  : Matrices C (Costos), P (Predecesores), L (Etiquetas)

1. [INICIALIZACIÓN]
   Para cada píxel v en V hacer:
       C[v] <- INFINITO
       P[v] <- NIL
       L[v] <- 0
   Inicializar Cola de Prioridad Q <- vacía

2. [SEMBRADO INICIAL]
   Para cada semilla s en S hacer:
       C[s] <- 0
       L[s] <- lambda(s)
       P[s] <- s
       Insertar s en Q con prioridad 0

3. [PROPAGACIÓN VORAZ COMPETITIVA]
   Mientras Q NO esté vacía hacer:
       Extraer p de Q con MENOR costo C[p]
       
       Para cada vecino q de p hacer:
           // Calcular costo tentativo pasando por p:
           c_candidato <- max( C[p], w(p, q) )
           
           Si c_candidato < C[q] entonces:
               Si C[q] != INFINITO entonces:
                   Actualizar prioridad de q en Q a c_candidato
               Sino:
                   Insertar q en Q con prioridad c_candidato
               Fin Si
               
               C[q] <- c_candidato
               L[q] <- L[p]    // Hereda la etiqueta (Objeto o Fondo)
               P[q] <- p       // p se convierte en padre de q
           Fin Si
       Fin Para
   Fin Mientras

4. Retornar (C, P, L)
```

### Complejidad Computacional:
* Con Heap binario: $O(N \log N)$.
* Con la **Cola Circular de Dial** (*Dial's Bucket Queue* con enteros en $[0, 255]$): **$O(N)$ (Tiempo Lineal)**, donde $N$ es el total de píxeles.

---

## ✍️ HOJA 3 (A MANO): EJEMPLO NUMÉRICO RESUELTO PASO A PASO (3x3)

### Datos de Entrada:
* **Imagen $I$ ($3 \times 3$):**
  $$\begin{bmatrix} 90 & 85 & 40 \\ 80 & 50 & 20 \\ 30 & 20 & 10 \end{bmatrix}$$
* **Topología:** 4-vecinos ($N_4$). Peso: $w(p, q) = |I(p) - I(q)|$. Costo: $f_{\max}$.
* **Semilla 1 (Objeto):** Píxel $(0, 0)$ con $I=90$, Etiqueta $L=1$, Costo inicial $C=0$.
* **Semilla 2 (Fondo):** Píxel $(2, 2)$ con $I=10$, Etiqueta $L=2$, Costo inicial $C=0$.

### Desarrollo Paso a Paso:
1. **Inicio:** $Q = \{ ((0,0), 0), ((2,2), 0) \}$. Los demás píxeles tienen $C = \infty$.
2. **Paso 1: Extrae $(0,0)$ [Costo 0, Label 1]:**
   * Vecino $(0, 1)$ ($I=85$): $w = |90-85| = 5 \implies C(0,1) = \max(0, 5) = 5$, $L(0,1)=1$, $P=(0,0)$.
   * Vecino $(1, 0)$ ($I=80$): $w = |90-80| = 10 \implies C(1,0) = \max(0, 10) = 10$, $L(1,0)=1$, $P=(0,0)$.
3. **Paso 2: Extrae $(2,2)$ [Costo 0, Label 2]:**
   * Vecino $(1, 2)$ ($I=20$): $w = |10-20| = 10 \implies C(1,2) = 10$, $L(1,2)=2$, $P=(2,2)$.
   * Vecino $(2, 1)$ ($I=20$): $w = |10-20| = 10 \implies C(2,1) = 10$, $L(2,1)=2$, $P=(2,2)$.
4. **Paso 3: Extrae $(0,1)$ [Costo 5, Label 1]:**
   * Vecino $(0, 2)$ ($I=40$): $w = |85-40| = 45 \implies C(0,2) = \max(5, 45) = 45$, $L(0,2)=1$, $P=(0,1)$.
   * Vecino $(1, 1)$ ($I=50$): $w = |85-50| = 35 \implies C(1,1) = \max(5, 35) = 35$, $L(1,1)=1$, $P=(0,1)$.
5. **Paso 4: Extrae $(1,0)$ [Costo 10, Label 1]:**
   * Vecino $(1, 1)$: $w = |80-50| = 30 \implies \text{Candidato} = \max(10, 30) = 30 < 35 \implies$ **¡Mejora!** $C(1,1)=30, P=(1,0)$.
   * Vecino $(2, 0)$ ($I=30$): $w = |80-30| = 50 \implies C(2,0) = 50, L(2,0)=1$.
6. **Paso 5: Extrae $(1,2)$ [Costo 10, Label 2]:**
   * Vecino $(0, 2)$ ($I=40$): $w = |20-40| = 20 \implies \text{Candidato} = \max(10, 20) = 20$.  
     Como $20 < C(0,2)=45$, **¡la Semilla 2 de Fondo le arrebata el píxel $(0,2)$ a la Semilla 1!**  
     $C(0,2) = 20, \quad L(0,2) = 2, \quad P(0,2) = (1,2)$.
7. **Paso 6: Extrae $(2,1)$ [Costo 10, Label 2]:**
   * Vecino $(2, 0)$ ($I=30$): $w = |20-30| = 10 \implies \text{Candidato} = \max(10, 10) = 10$.  
     Como $10 < C(2,0)=50$, **¡la Semilla 2 también le arrebata el píxel $(2,0)$!**  
     $C(2,0) = 10, \quad L(2,0) = 2, \quad P(2,0) = (2,1)$.
8. **Pasos 7 a 9:** Se procesan los nodos restantes sin más cambios.

### Matrices Finales Obtenidas:

$$\text{Costo } C = \begin{bmatrix} 0 & 5 & 20 \\ 10 & 30 & 10 \\ 10 & 10 & 0 \end{bmatrix}, \qquad
\text{\textbf{Segmentación Final }} L = \begin{bmatrix} \mathbf{1} & \mathbf{1} & 2 \\ \mathbf{1} & \mathbf{1} & 2 \\ 2 & 2 & 2 \end{bmatrix}$$

$$\text{Predecesores } P = \begin{bmatrix} (0,0) & (0,0) & (1,2) \\ (0,0) & (1,0) & (2,2) \\ (2,1) & (2,2) & (2,2) \end{bmatrix}$$

* **Conclusión del Ejemplo:**  
  La imagen queda dividida exactamente en dos regiones:
  * **Objeto (Etiqueta 1):** Píxeles $\{(0,0), (0,1), (1,0), (1,1)\}$ con intensidades altas $\{90, 85, 80, 50\}$.
  * **Fondo (Etiqueta 2):** Píxeles $\{(0,2), (1,2), (2,0), (2,1), (2,2)\}$ con intensidades bajas $\{40, 20, 30, 20, 10\}$.
