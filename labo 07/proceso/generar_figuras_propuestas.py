import os
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.ndimage import sobel, gaussian_filter, convolve
from skimage import data, color, feature, exposure, filters, transform
from skimage.morphology import skeletonize

base_dir = r"F:\unsaac\vision\labo 07"
img_dir = os.path.join(base_dir, "latex", "img")
os.makedirs(img_dir, exist_ok=True)
db_dir = os.path.join(base_dir, "proceso", "DB1_B")

print("Generando figuras especializadas para los Ejercicios Propuestos...")

# ==============================================================================
# PROPUESTO 1: HoughLinesP
# ==============================================================================
img_arch = data.rocket()
gray_arch = cv2.cvtColor(img_arch, cv2.COLOR_RGB2GRAY)
blur_arch = cv2.GaussianBlur(gray_arch, (5, 5), 1.5)
edges_arch = cv2.Canny(blur_arch, 50, 150)

# HoughLines estándar
lines_std = cv2.HoughLines(edges_arch, 1, np.pi/180, 120)
img_lines_std = img_arch.copy()
if lines_std is not None:
    for rho, theta in lines_std[:, 0]:
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        pt1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * (a)))
        pt2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * (a)))
        cv2.line(img_lines_std, pt1, pt2, (255, 50, 50), 1)

# HoughLinesP probabilístico
lines_p = cv2.HoughLinesP(edges_arch, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=10)
img_lines_p = img_arch.copy()
if lines_p is not None:
    for l in lines_p:
        x1, y1, x2, y2 = l.ravel()
        cv2.line(img_lines_p, (int(x1), int(y1)), (int(x2), int(y2)), (50, 255, 50), 2)

fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
axs[0, 0].imshow(edges_arch, cmap='gray')
axs[0, 0].set_title("(a) Mapa de Bordes Canny (Umbrales 50 / 150)", fontsize=10, fontweight='bold')
axs[0, 0].axis('off')

axs[0, 1].imshow(img_lines_std)
axs[0, 1].set_title("(b) cv2.HoughLines Estándar: Rectas Infinitas", fontsize=10, fontweight='bold')
axs[0, 1].axis('off')

axs[1, 0].imshow(img_lines_p)
axs[1, 0].set_title(f"(c) cv2.HoughLinesP: {len(lines_p)} Segmentos Finitos", fontsize=10, fontweight='bold')
axs[1, 0].axis('off')

axs[1, 1].axis('off')
t_data = [
    ["Característica", "HoughLines Estándar", "HoughLinesP (Probabilístico)"],
    ["Naturaleza de Salida", "Líneas infinitas (rho, theta)", "Segmentos finitos (x1,y1,x2,y2)"],
    ["Cálculo del Espacio", "Acumulador denso completo", "Muestreo aleatorio de bordes"],
    ["Complejidad Temporal", "O(N_edges * N_theta)", "Fracción reducida O(M * N_theta)"],
    ["Unión de Segmentos", "No (requiere post-proceso)", "Sí (parámetro maxLineGap)"],
    ["Uso de Memoria", "Alto (acumulador 2D denso)", "Bajo (muestreo dinámico)"]
]
t1 = axs[1, 1].table(cellText=t_data, loc='center', cellLoc='center')
t1.auto_set_font_size(False); t1.set_fontsize(9); t1.scale(1.1, 1.8)
axs[1, 1].set_title("(d) Comparativa Técnica: HoughLines vs HoughLinesP", fontsize=10, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig(os.path.join(img_dir, "propuesto01_houghlinesp.png"), dpi=300)
plt.close()
print("Guardada: propuesto01_houghlinesp.png")

# ==============================================================================
# PROPUESTO 2: Retina y Disco Óptico
# ==============================================================================
img_retina = data.retina()
green_retina = img_retina[:, :, 1]
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
green_clahe = clahe.apply(green_retina)
retina_blur = cv2.medianBlur(green_clahe, 9)

optic_disc = cv2.HoughCircles(retina_blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
                              param1=50, param2=30, minRadius=28, maxRadius=55)
out_retina_circle = img_retina.copy()
if optic_disc is not None:
    ox, oy, orad = np.round(optic_disc[0, 0]).astype(int)
    cv2.circle(out_retina_circle, (ox, oy), orad, (255, 255, 0), 3)
    cv2.circle(out_retina_circle, (ox, oy), 3, (255, 0, 0), 4)
    cv2.putText(out_retina_circle, f"Disco: ({ox},{oy}) r={orad}px", (ox - 70, oy - orad - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

retina_edges = cv2.Canny(retina_blur, 30, 80)

fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
axs[0, 0].imshow(img_retina)
axs[0, 0].set_title("(a) Fondo de Ojo Original (skimage.data.retina)", fontsize=10, fontweight='bold')
axs[0, 0].axis('off')

axs[0, 1].imshow(green_clahe, cmap='gray')
axs[0, 1].set_title("(b) Canal Verde con CLAHE (Máximo Contraste)", fontsize=10, fontweight='bold')
axs[0, 1].axis('off')

axs[1, 0].imshow(out_retina_circle)
axs[1, 0].set_title("(c) Segmentación Circular del Disco Óptico", fontsize=10, fontweight='bold')
axs[1, 0].axis('off')

axs[1, 1].imshow(retina_edges, cmap='inferno')
axs[1, 1].set_title("(d) Estructuras Vasculares Retinianas (Canny)", fontsize=10, fontweight='bold')
axs[1, 1].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(img_dir, "propuesto02_retina_circulos.png"), dpi=300)
plt.close()
print("Guardada: propuesto02_retina_circulos.png")

# ==============================================================================
# PROPUESTO 3: Moravec en data.brick() y Borde a 45°
# ==============================================================================
def moravec_response(img, window=3):
    img = img.astype(np.float64)
    if img.max() > 1.0: img /= 255.0
    H, W = img.shape
    resp = np.full_like(img, float('inf'))
    directions = [(1,0), (1,1), (0,1), (-1,1), (-1,0), (-1,-1), (0,-1), (1,-1)]
    kernel = np.ones((window, window), dtype=np.float64)
    pad = window // 2 + 1
    for u, v in directions:
        shifted = np.roll(np.roll(img, -v, axis=0), -u, axis=1)
        diff = shifted - img
        E_uv = convolve(diff * diff, kernel, mode='constant')
        resp = np.minimum(resp, E_uv)
    resp[:pad, :] = 0.0; resp[-pad:, :] = 0.0
    resp[:, :pad] = 0.0; resp[:, -pad:] = 0.0
    return resp

img_brick = data.brick()
resp_brick = moravec_response(img_brick, window=3)
thr_brick = np.percentile(resp_brick, 99.5)
corners_brick = resp_brick > thr_brick
by, bx = np.nonzero(corners_brick)

img_diag = np.zeros((150, 150), dtype=np.uint8)
for i in range(150):
    for j in range(150):
        if j > i: img_diag[i, j] = 255
resp_diag = moravec_response(img_diag, window=3)

fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
axs[0, 0].imshow(img_brick, cmap='gray')
axs[0, 0].scatter(bx, by, s=12, c='cyan', marker='x')
axs[0, 0].set_title(f"(a) data.brick(): {len(bx)} Esquinas al Percentil 99.5", fontsize=10, fontweight='bold')
axs[0, 0].axis('off')

im_b = axs[0, 1].imshow(resp_brick, cmap='magma')
axs[0, 1].set_title("(b) Mapa de Intensidad SSD Minimo de Moravec", fontsize=10, fontweight='bold')
axs[0, 1].axis('off')
plt.colorbar(im_b, ax=axs[0, 1], fraction=0.046, pad=0.04)

axs[1, 0].imshow(img_diag, cmap='gray')
axs[1, 0].set_title("(c) Borde Diagonal a 45° (No Alineado)", fontsize=10, fontweight='bold')
axs[1, 0].axis('off')

axs[1, 1].imshow(resp_diag, cmap='hot')
axs[1, 1].set_title("(d) Falsos Positivos de Moravec (Slide 35 del PDF)", fontsize=10, fontweight='bold')
axs[1, 1].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(img_dir, "propuesto03_moravec_brick.png"), dpi=300)
plt.close()
print("Guardada: propuesto03_moravec_brick.png")

# ==============================================================================
# PROPUESTO 4: Benchmark Harris vs Shi-Tomasi vs Moravec
# ==============================================================================
img_bench = data.camera()

t0 = time.perf_counter()
c_h = cv2.goodFeaturesToTrack(img_bench, maxCorners=250, qualityLevel=0.01, minDistance=5, useHarrisDetector=True)
t_h = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
c_st = cv2.goodFeaturesToTrack(img_bench, maxCorners=250, qualityLevel=0.01, minDistance=5, useHarrisDetector=False)
t_st = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
r_m = moravec_response(img_bench, window=3)
thr_m = np.percentile(r_m, 99.5)
n_m = np.count_nonzero(r_m > thr_m)
t_m = (time.perf_counter() - t0) * 1000

vis_bench = cv2.cvtColor(img_bench, cv2.COLOR_GRAY2BGR)
for c in c_st:
    x, y = c.ravel()
    cv2.circle(vis_bench, (int(x), int(y)), 3, (0, 255, 0), -1)
for c in c_h:
    x, y = c.ravel()
    cv2.circle(vis_bench, (int(x), int(y)), 5, (0, 0, 255), 1)

# Mapa espectral
img_f = img_bench.astype(np.float64) / 255.0
Ix = sobel(img_f, axis=1); Iy = sobel(img_f, axis=0)
a = gaussian_filter(Ix * Ix, 1.5)
b = gaussian_filter(Ix * Iy, 1.5)
c = gaussian_filter(Iy * Iy, 1.5)
M = np.stack([np.stack([a, b], axis=-1), np.stack([b, c], axis=-1)], axis=-2)
ev = np.linalg.eigvalsh(M)
lmin, lmax = ev[..., 0], ev[..., 1]
thr_ev = np.percentile(lmax, 90.0)
rgb_map = np.zeros((*img_bench.shape, 3), dtype=np.uint8)
rgb_map[(lmax >= thr_ev) & (lmin < thr_ev * 0.2)] = [30, 144, 255] # Bordes
rgb_map[(lmax >= thr_ev) & (lmin >= thr_ev * 0.2)] = [255, 50, 50] # Esquinas

fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
axs[0, 0].imshow(cv2.cvtColor(vis_bench, cv2.COLOR_BGR2RGB))
axs[0, 0].set_title("(a) Verde: Shi-Tomasi (250) | Rojo: Harris (200)", fontsize=10, fontweight='bold')
axs[0, 0].axis('off')

axs[0, 1].imshow(rgb_map)
axs[0, 1].set_title("(b) Descomposición Espectral (Azul: Borde, Rojo: Esquina)", fontsize=10, fontweight='bold')
axs[0, 1].axis('off')

# Gráfico de barras de tiempo
axs[1, 0].bar(["Harris", "Shi-Tomasi", "Moravec"], [t_h, t_st, t_m], color=['crimson', 'forestgreen', 'darkorange'])
axs[1, 0].set_ylabel("Tiempo de Ejecución (ms)")
axs[1, 0].set_title("(c) Comparativa de Tiempo de CPU", fontsize=10, fontweight='bold')
axs[1, 0].grid(axis='y', alpha=0.3)
for i, v in enumerate([t_h, t_st, t_m]):
    axs[1, 0].text(i, v + 2, f"{v:.2f} ms", ha='center', fontweight='bold', fontsize=9)

axs[1, 1].axis('off')
t_bench_data = [
    ["Detector", "Función de Respuesta", "Esquinas", "Tiempo", "Aceleración"],
    ["Harris", r"$\det(M) - k\,\text{Tr}(M)^2$", f"{len(c_h)}", f"{t_h:.2f} ms", f"{t_m/t_h:.1f}x"],
    ["Shi-Tomasi", r"$\min(\lambda_1, \lambda_2)$", f"{len(c_st)}", f"{t_st:.2f} ms", f"{t_m/t_st:.1f}x"],
    ["Moravec", r"$\min_{(u,v)} E(u,v)$", f"{n_m}", f"{t_m:.2f} ms", "1.0x (Base)"]
]
t2 = axs[1, 1].table(cellText=t_bench_data, loc='center', cellLoc='center')
t2.auto_set_font_size(False); t2.set_fontsize(9); t2.scale(1.1, 1.8)
axs[1, 1].set_title("(d) Resumen del Benchmark Cuantitativo", fontsize=10, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig(os.path.join(img_dir, "propuesto04_benchmark_harris_shitomasi.png"), dpi=300)
plt.close()
print("Guardada: propuesto04_benchmark_harris_shitomasi.png")

# ==============================================================================
# PROPUESTO 5: Homografía RANSAC
# ==============================================================================
img_astro = data.astronaut()
gray_astro = cv2.cvtColor(img_astro, cv2.COLOR_RGB2GRAY)
sift = cv2.SIFT_create()

H_true = np.array([[1.15, 0.10, -30], [-0.05, 1.05, -20], [0.0003, 0.0001, 1.0]])
view2 = cv2.warpPerspective(img_astro, H_true, (img_astro.shape[1], img_astro.shape[0]))
view2_gray = cv2.cvtColor(view2, cv2.COLOR_RGB2GRAY)

kp1, des1 = sift.detectAndCompute(gray_astro, None)
kp2, des2 = sift.detectAndCompute(view2_gray, None)

bf = cv2.BFMatcher()
knn_m = bf.knnMatch(des1, des2, k=2)
good = [m for m, n in knn_m if m.distance < 0.75 * n.distance]

src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
H_est, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
inliers = int(np.sum(mask))

out_sift1 = cv2.drawKeypoints(img_astro, kp1[:100], None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
out_sift2 = cv2.drawKeypoints(view2, kp2[:100], None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

draw_p = dict(matchColor=(0, 255, 0), matchesMask=mask.ravel().tolist()[:50], flags=2)
out_match = cv2.drawMatches(img_astro, kp1, view2, kp2, good[:50], None, **draw_p)

fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
axs[0, 0].imshow(out_sift1)
axs[0, 0].set_title("(a) Vista 1: SIFT Rich Keypoints (Escala / Orientación)", fontsize=10, fontweight='bold')
axs[0, 0].axis('off')

axs[0, 1].imshow(out_sift2)
axs[0, 1].set_title("(b) Vista 2 Deformada por Homografía", fontsize=10, fontweight='bold')
axs[0, 1].axis('off')

axs[1, 0].imshow(out_match)
axs[1, 0].set_title(f"(c) Correspondencia y Homografía RANSAC ({inliers} Inliers)", fontsize=10, fontweight='bold')
axs[1, 0].axis('off')

axs[1, 1].axis('off')
t_ransac = [
    ["Parámetro de Correspondencia", "Valor Obtenido"],
    ["Keypoints en Vista 1", f"{len(kp1)}"],
    ["Keypoints en Vista 2", f"{len(kp2)}"],
    ["Matches candidatos de Lowe (ratio < 0.75)", f"{len(good)}"],
    ["Inliers geométricos validados por RANSAC", f"{inliers}"],
    ["Tasa de Consistencia Geométrica", f"{inliers/len(good)*100:.1f}%"],
    ["Umbral de Reproyección RANSAC", "4.0 px"]
]
t3 = axs[1, 1].table(cellText=t_ransac, loc='center', cellLoc='center')
t3.auto_set_font_size(False); t3.set_fontsize(9.5); t3.scale(1.1, 1.8)
axs[1, 1].set_title("(d) Rendimiento del Ajuste RANSAC", fontsize=10, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig(os.path.join(img_dir, "propuesto05_homografia_ransac.png"), dpi=300)
plt.close()
print("Guardada: propuesto05_homografia_ransac.png")

# ==============================================================================
# PROPUESTO 6: FVC2004 DB1_B Procesamiento Masivo
# ==============================================================================
def procesar_huella(img_gray):
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_gray)
    thr = filters.threshold_otsu(enhanced)
    binary = enhanced > thr
    if np.mean(binary[:10, :10]) > 0.5: binary = ~binary
    skeleton = skeletonize(binary)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    neighbors = convolve(skeleton.astype(np.uint8), kernel, mode='constant')
    neighbors[~skeleton] = 0
    t_raw = (neighbors == 1) & skeleton
    b_raw = (neighbors == 3) & skeleton
    return enhanced, skeleton, t_raw, b_raw

def limpiar_minucias(mask, shape, margen=20, radio_min=8):
    ys, xs = np.nonzero(mask)
    validos = []
    for y, x in zip(ys, xs):
        if not (margen < y < shape[0]-margen and margen < x < shape[1]-margen): continue
        if validos and min((y-yy)**2 + (x-xx)**2 for yy, xx in validos) < radio_min**2: continue
        validos.append((y, x))
    return validos

sample_path = os.path.join(db_dir, "101_1.tif")
sample_img = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
_, skel_s, t_raw_s, b_raw_s = procesar_huella(sample_img)
t_clean_s = limpiar_minucias(t_raw_s, sample_img.shape)
b_clean_s = limpiar_minucias(b_raw_s, sample_img.shape)

vis_min = cv2.cvtColor(sample_img, cv2.COLOR_GRAY2BGR)
for y, x in t_clean_s: cv2.circle(vis_min, (x, y), 4, (0, 255, 0), -1)
for y, x in b_clean_s: cv2.drawMarker(vis_min, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 8, 2)

all_files = sorted([f for f in os.listdir(db_dir) if f.lower().endswith(('.tif', '.tiff'))])
st_t, st_b, st_tr, st_br = [], [], [], []
for f in all_files:
    g = cv2.imread(os.path.join(db_dir, f), cv2.IMREAD_GRAYSCALE)
    if g is None: continue
    _, _, tr, br = procesar_huella(g)
    tc = limpiar_minucias(tr, g.shape)
    bc = limpiar_minucias(br, g.shape)
    st_tr.append(np.count_nonzero(tr))
    st_br.append(np.count_nonzero(br))
    st_t.append(len(tc))
    st_b.append(len(bc))

st_t, st_b = np.array(st_t), np.array(st_b)
st_tr, st_br = np.array(st_tr), np.array(st_br)

fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
axs[0, 0].imshow(skel_s, cmap='gray')
axs[0, 0].set_title("(a) Esqueleto Adelgazado (1 Píxel de Ancho)", fontsize=10, fontweight='bold')
axs[0, 0].axis('off')

axs[0, 1].imshow(cv2.cvtColor(vis_min, cv2.COLOR_BGR2RGB))
axs[0, 1].set_title(f"(b) Huella 101_1: Term={len(t_clean_s)} (Verde) | Bif={len(b_clean_s)} (Rojo)", fontsize=10, fontweight='bold')
axs[0, 1].axis('off')

axs[1, 0].hist(st_t, bins=15, color='seagreen', alpha=0.7, edgecolor='black', label=f'Terminaciones (μ={np.mean(st_t):.1f})')
axs[1, 0].hist(st_b, bins=15, color='crimson', alpha=0.6, edgecolor='black', label=f'Bifurcaciones (μ={np.mean(st_b):.1f})')
axs[1, 0].set_title("(c) Distribución Estadística en FVC2004 (N=80)", fontsize=10, fontweight='bold')
axs[1, 0].set_xlabel("Cantidad de Minucias por Huella")
axs[1, 0].set_ylabel("Frecuencia")
axs[1, 0].legend(); axs[1, 0].grid(axis='y', alpha=0.3)

axs[1, 1].axis('off')
t_fvc = [
    ["Métrica Biometrica", "Bruto (Convolución)", "Limpio (Depurado)", "Reducción Ruido"],
    ["Terminaciones (Media ± σ)", f"{np.mean(st_tr):.1f} ± {np.std(st_tr):.1f}", f"{np.mean(st_t):.1f} ± {np.std(st_t):.1f}", f"{(1-np.mean(st_t)/np.mean(st_tr))*100:.1f}%"],
    ["Bifurcaciones (Media ± σ)", f"{np.mean(st_br):.1f} ± {np.std(st_br):.1f}", f"{np.mean(st_b):.1f} ± {np.std(st_b):.1f}", f"{(1-np.mean(st_b)/np.mean(st_br))*100:.1f}%"],
    ["Total Minucias (Media ± σ)", f"{np.mean(st_tr+st_br):.1f} ± {np.std(st_tr+st_br):.1f}", f"{np.mean(st_t+st_b):.1f} ± {np.std(st_t+st_b):.1f}", f"{(1-np.mean(st_t+st_b)/np.mean(st_tr+st_br))*100:.1f}%"],
    ["Rango Total [Mín, Máx]", f"[{np.min(st_tr+st_br)}, {np.max(st_tr+st_br)}]", f"[{np.min(st_t+st_b)}, {np.max(st_t+st_b)}]", "---"]
]
t4 = axs[1, 1].table(cellText=t_fvc, loc='center', cellLoc='center')
t4.auto_set_font_size(False); t4.set_fontsize(8.5); t4.scale(1.15, 1.8)
axs[1, 1].set_title("(d) Resumen Cuantitativo del Dataset FVC2004 DB1_B", fontsize=10, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig(os.path.join(img_dir, "propuesto06_fvc2004_minucias.png"), dpi=300)
plt.close()
print("Guardada: propuesto06_fvc2004_minucias.png")

print("¡Todas las figuras propuestas generadas con éxito!")
