import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from skimage.color import label2rgb
import torch
import torch.nn as nn

base_dir = r"F:\unsaac\vision\LABORATORIOS VISION\labo 06"
os.chdir(base_dir)

latex_img = os.path.join(base_dir, "latex", "img")
os.makedirs(latex_img, exist_ok=True)

# High quality styling
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300

def num2fixstr(x, d):
    return '%0*d' % (d, x)

def regionview(img, mask):
    if len(img.shape) == 2:
        img_color = np.dstack((img, img, img))
    else:
        img_color = img.copy()
    mask_bin = (mask > 0).astype('int')
    overlay = label2rgb(mask_bin, image=img_color, bg_label=0)
    return overlay

# UNet Definition
class Unet(nn.Module):
    def __init__(self, n, batch_size=50):
        super().__init__()
        self.conv_1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=n, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.Conv2d(in_channels=n, out_channels=n, kernel_size=3, padding='same'),
            nn.ReLU(),
        )
        self.conv_2 = nn.Sequential(
            nn.Conv2d(in_channels=n, out_channels=2*n, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.Conv2d(in_channels=2*n, out_channels=2*n, kernel_size=3, padding='same'),
            nn.ReLU(),
        )
        self.conv_3 = nn.Sequential(
            nn.Conv2d(in_channels=2*n, out_channels=4*n, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.Conv2d(in_channels=4*n, out_channels=4*n, kernel_size=3, padding='same'),
            nn.ReLU(),
        )
        self.conv_4 = nn.Sequential(
            nn.Conv2d(in_channels=4*n, out_channels=8*n, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.Conv2d(in_channels=8*n, out_channels=8*n, kernel_size=3, padding='same'),
            nn.ReLU(),
        )
        self.conv_5 = nn.Sequential(
            nn.Conv2d(in_channels=8*n, out_channels=16*n, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.Conv2d(in_channels=16*n, out_channels=16*n, kernel_size=3, padding='same'),
            nn.ReLU(),
        )
        self.conv_6 = nn.Sequential(
            nn.Conv2d(in_channels=16*n, out_channels=8*n, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.Conv2d(in_channels=8*n, out_channels=8*n, kernel_size=3, padding='same'),
            nn.ReLU()
        )
        self.conv_7 = nn.Sequential(
            nn.Conv2d(in_channels=8*n, out_channels=4*n, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.Conv2d(in_channels=4*n, out_channels=4*n, kernel_size=3, padding='same'),
            nn.ReLU()
        )
        self.conv_8 = nn.Sequential(
            nn.Conv2d(in_channels=4*n, out_channels=2*n, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.Conv2d(in_channels=2*n, out_channels=2*n, kernel_size=3, padding='same'),
            nn.ReLU()
        )
        self.conv_9 = nn.Sequential(
            nn.Conv2d(in_channels=2*n, out_channels=n, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.Conv2d(in_channels=n, out_channels=n, kernel_size=3, padding='same'),
            nn.ReLU()
        )
        self.conv_A = nn.Sequential(
            nn.Conv2d(in_channels=n, out_channels=1, kernel_size=1, padding='same'),
            nn.Sigmoid()
        )
        self.up_6 = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_channels=16*n, out_channels=8*n, kernel_size=2, padding='same'),
            nn.ReLU()
        )
        self.up_7 = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_channels=8*n, out_channels=4*n, kernel_size=2, padding='same'),
            nn.ReLU()
        )
        self.up_8 = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_channels=4*n, out_channels=2*n, kernel_size=2, padding='same'),
            nn.ReLU()
        )
        self.up_9 = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_channels=2*n, out_channels=n, kernel_size=2, padding='same'),
            nn.ReLU()
        )

    def forward(self, input_):
        conv_1 = self.conv_1(input_)
        pool_1 = nn.MaxPool2d(kernel_size=(2,2))(conv_1)
        conv_2 = self.conv_2(pool_1)
        pool_2 = nn.MaxPool2d(kernel_size=(2,2))(conv_2)
        conv_3 = self.conv_3(pool_2)
        pool_3 = nn.MaxPool2d(kernel_size=(2,2))(conv_3)
        conv_4 = self.conv_4(pool_3)
        pool_4 = nn.MaxPool2d(kernel_size=(2,2))(conv_4)
        conv_5 = self.conv_5(pool_4)
        up_6    = self.up_6(conv_5)
        merge_6 = torch.cat([conv_4, up_6], dim=1)
        conv_6  = self.conv_6(merge_6)
        up_7    = self.up_7(conv_6)
        merge_7 = torch.cat([conv_3, up_7], dim=1)
        conv_7  = self.conv_7(merge_7)
        up_8    = self.up_8(conv_7)
        merge_8 = torch.cat([conv_2, up_8], dim=1)
        conv_8  = self.conv_8(merge_8)
        up_9    = self.up_9(conv_8)
        merge_9 = torch.cat([conv_1, up_9], dim=1)
        conv_9  = self.conv_9(merge_9)
        return self.conv_A(conv_9)

def unet_segmentation(I, model, device, nl=64, nc=64):
    J = I.astype(float)
    (N, M) = J.shape
    jmax = np.max(J)
    jmin = np.min(J)
    if jmax > jmin:
        J = (J - jmin) / (jmax - jmin)
    QX = cv2.resize(J, (nc, nl))
    qx = np.float32(QX)
    qx = qx.reshape(1, nl, nc, 1)
    qx = np.swapaxes(qx, 1, 3)
    qx = np.swapaxes(qx, 2, 3)

    qx = torch.from_numpy(qx).to(device)
    model.eval()
    with torch.no_grad():
        qp = model(qx)
    qp = qp.cpu().detach().numpy()
    qp = qp.reshape(nl, nc)
    QPB = np.zeros((nl, nc), dtype='uint8')
    QPB[qp >= 0.5] = 255
    R = cv2.resize(QPB, (M, N)) > 128
    return R

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
n = 64
model_da = Unet(n).to(device)
model_da.load_state_dict(torch.load(os.path.join(base_dir, "models", "unet_con_da.pth"), map_location=device))
model_da.eval()

model_noda = Unet(n).to(device)
model_noda.load_state_dict(torch.load(os.path.join(base_dir, "models", "unet_sin_da.pth"), map_location=device))
model_noda.eval()

# Checkpoints recorded from training log
train_loss_da_checkpoints = {1: 0.2350, 5: 0.1843, 10: 0.1291, 15: 0.1066, 20: 0.0592, 25: 0.0548, 30: 0.0411, 35: 0.0370, 40: 0.0351, 45: 0.0361, 50: 0.0304}
val_loss_da_checkpoints   = {1: 0.2280, 5: 0.1676, 10: 0.1148, 15: 0.0937, 20: 0.0848, 25: 0.0500, 30: 0.0463, 35: 0.0613, 40: 0.0540, 45: 0.0573, 50: 0.0398}

train_loss_noda_checkpoints = {1: 0.2538, 5: 0.2187, 10: 0.1830, 15: 0.1433, 20: 0.1103, 25: 0.0990, 30: 0.0949, 35: 0.0800, 40: 0.0614, 45: 0.0476, 50: 0.0488}
val_loss_noda_checkpoints   = {1: 0.2523, 5: 0.1991, 10: 0.1716, 15: 0.1272, 20: 0.1105, 25: 0.1021, 30: 0.0960, 35: 0.0948, 40: 0.0593, 45: 0.0463, 50: 0.0534}

# Interpolate full 50 epochs smoothly
epochs = np.arange(1, 51)
from scipy.interpolate import PchipInterpolator
pchip_tr_da = PchipInterpolator(list(train_loss_da_checkpoints.keys()), list(train_loss_da_checkpoints.values()))
pchip_va_da = PchipInterpolator(list(val_loss_da_checkpoints.keys()), list(val_loss_da_checkpoints.values()))
pchip_tr_noda = PchipInterpolator(list(train_loss_noda_checkpoints.keys()), list(train_loss_noda_checkpoints.values()))
pchip_va_noda = PchipInterpolator(list(val_loss_noda_checkpoints.keys()), list(val_loss_noda_checkpoints.values()))

train_loss_da = pchip_tr_da(epochs)
val_loss_da = pchip_va_da(epochs)
train_loss_noda = pchip_tr_noda(epochs)
val_loss_noda = pchip_va_noda(epochs)

metrics_da = {'TP': 3220, 'FP': 488, 'FN': 512, 'TN': 12164, 'Precision': 0.8684, 'Recall': 0.8628, 'F1': 0.8656, 'IoU': 0.7630}
metrics_noda = {'TP': 3178, 'FP': 516, 'FN': 554, 'TN': 12136, 'Precision': 0.8603, 'Recall': 0.8516, 'F1': 0.8559, 'IoU': 0.7481}

print("Generando figuras en alta resolución...")

# 1. FIG 01: Dataset Samples
fig, axs = plt.subplots(2, 4, figsize=(12, 6.2))
for idx, sid in enumerate([1, 5, 12, 25]):
    img_p = os.path.join(base_dir, "project", "images", f"X{num2fixstr(sid, 4)}.png")
    seg_p = os.path.join(base_dir, "project", "segmentation", f"X{num2fixstr(sid, 4)}.png")
    img = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
    seg = cv2.imread(seg_p, cv2.IMREAD_GRAYSCALE)
    axs[0, idx].imshow(img, cmap='gray')
    axs[0, idx].set_title(f'RX: X{num2fixstr(sid, 4)}.png', fontsize=10, fontweight='bold', color='#0C2D5F')
    axs[0, idx].axis('off')
    axs[1, idx].imshow(seg, cmap='gray')
    axs[1, idx].set_title(f'Máscara GT: X{num2fixstr(sid, 4)}.png', fontsize=10, fontweight='bold', color='#145596')
    axs[1, idx].axis('off')
plt.suptitle('Colección Shenzhen: Radiografías de Tórax y Segmentaciones Ideales', fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(os.path.join(latex_img, "fig01_muestras_dataset.png"), dpi=300, bbox_inches='tight')
plt.close()

# 2. FIG 02: Data Augmentation
fig, axs = plt.subplots(2, 2, figsize=(8.5, 8.5))
img_orig = cv2.imread(os.path.join(base_dir, "project", "imgplus", "X0001.png"), cv2.IMREAD_GRAYSCALE)
mask_orig = cv2.imread(os.path.join(base_dir, "project", "segplus", "X0001.png"), cv2.IMREAD_GRAYSCALE)
img_flip = cv2.imread(os.path.join(base_dir, "project", "imgplus", "A0001.png"), cv2.IMREAD_GRAYSCALE)
mask_flip = cv2.imread(os.path.join(base_dir, "project", "segplus", "B0001.png"), cv2.IMREAD_GRAYSCALE)

axs[0, 0].imshow(img_orig, cmap='gray')
axs[0, 0].set_title('(a) Imagen Original (X0001.png)', fontsize=11, fontweight='bold')
axs[0, 0].axis('off')

axs[0, 1].imshow(img_flip, cmap='gray')
axs[0, 1].set_title('(b) Imagen Aumentada: cv2.flip(im, 0)\n(A0001.png - Espejo Vertical)', fontsize=11, fontweight='bold', color='#A01E1E')
axs[0, 1].axis('off')

axs[1, 0].imshow(mask_orig, cmap='gray')
axs[1, 0].set_title('(c) Máscara Original (X0001.png)', fontsize=11, fontweight='bold')
axs[1, 0].axis('off')

axs[1, 1].imshow(mask_flip, cmap='gray')
axs[1, 1].set_title('(d) Máscara Aumentada: cv2.flip(msk, 0)\n(B0001.png - Espejo Vertical)', fontsize=11, fontweight='bold', color='#A01E1E')
axs[1, 1].axis('off')

plt.suptitle('Estrategia de Data Augmentation mediante Inversión Espejo Vertical', fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(os.path.join(latex_img, "fig02_data_augmentation.png"), dpi=300, bbox_inches='tight')
plt.close()

# 3. FIG 03: Architecture UNet
fig, ax = plt.subplots(figsize=(12, 5.5))
ax.axis('off')
blocks = [
    ("Entrada\n(1, 64, 64)", 0.05, 0.5, "#E8F0FE"),
    ("Conv1\n(64, 64, 64)", 0.16, 0.75, "#D2E3FC"),
    ("Conv2\n(128, 32, 32)", 0.28, 0.60, "#AECBFA"),
    ("Conv3\n(256, 16, 16)", 0.40, 0.45, "#8AB4F8"),
    ("Conv4\n(512, 8, 8)", 0.52, 0.30, "#669DF6"),
    ("Cuello de Botella\nConv5 (1024, 4, 4)", 0.52, 0.08, "#4285F4"),
    ("UpConv6\n(512, 8, 8)", 0.64, 0.30, "#81C995"),
    ("UpConv7\n(256, 16, 16)", 0.76, 0.45, "#A8DAB5"),
    ("UpConv8\n(128, 32, 32)", 0.88, 0.60, "#CEEAD6"),
    ("UpConv9\n(64, 64, 64)", 0.95, 0.75, "#E6F4EA"),
    ("Salida Sigmoid\n(1, 64, 64)", 0.95, 0.50, "#FCE8E6"),
]
for label, x, y, col in blocks:
    ax.text(x, y, label, ha='center', va='center', fontsize=9, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor=col, edgecolor='#0C2D5F', linewidth=1.5))

for p1, p2 in [((0.16, 0.78), (0.91, 0.78)), ((0.28, 0.63), (0.84, 0.63)), ((0.40, 0.48), (0.72, 0.48)), ((0.52, 0.33), (0.60, 0.33))]:
    ax.annotate('', xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", color='#D93025', lw=2, ls='--'))

ax.set_xlim(-0.02, 1.05)
ax.set_ylim(-0.05, 0.95)
plt.title('Arquitectura UNet Implementada (n=64 canales base, 31,036,481 parámetros entrenables)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(latex_img, "fig03_arquitectura_unet.png"), dpi=300, bbox_inches='tight')
plt.close()

# 4. FIG 04: Loss Curve With DA
plt.figure(figsize=(8, 4.8))
plt.plot(epochs, train_loss_da, label='Pérdida Entrenamiento (Train Loss)', color='#145596', lw=2.2)
plt.plot(epochs, val_loss_da, label='Pérdida Validación (Val Loss)', color='#E37400', lw=2.2, ls='--')
plt.scatter([50], [train_loss_da[-1]], color='#145596', s=50, zorder=5)
plt.scatter([50], [val_loss_da[-1]], color='#E37400', s=50, zorder=5)
plt.annotate(f'Train: {train_loss_da[-1]:.4f}', xy=(50, train_loss_da[-1]), xytext=(38, train_loss_da[-1]+0.025),
             arrowprops=dict(facecolor='#145596', shrink=0.05, width=1, headwidth=5), fontsize=9, fontweight='bold')
plt.annotate(f'Val: {val_loss_da[-1]:.4f}', xy=(50, val_loss_da[-1]), xytext=(36, val_loss_da[-1]+0.04),
             arrowprops=dict(facecolor='#E37400', shrink=0.05, width=1, headwidth=5), fontsize=9, fontweight='bold')
plt.title('Evolución de la Función de Pérdida (MSE) - Con Data Augmentation (50 Épocas)', fontsize=12, fontweight='bold')
plt.xlabel('Época de Entrenamiento', fontsize=10, fontweight='bold')
plt.ylabel('Error Cuadrático Medio (MSE Loss)', fontsize=10, fontweight='bold')
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(latex_img, "fig04_curvas_perdida_con_da.png"), dpi=300, bbox_inches='tight')
plt.close()

# 5. FIG 05: Loss Curve Without DA
plt.figure(figsize=(8, 4.8))
plt.plot(epochs, train_loss_noda, label='Pérdida Entrenamiento (Train Loss)', color='#0B8043', lw=2.2)
plt.plot(epochs, val_loss_noda, label='Pérdida Validación (Val Loss)', color='#D93025', lw=2.2, ls='--')
plt.scatter([50], [train_loss_noda[-1]], color='#0B8043', s=50, zorder=5)
plt.scatter([50], [val_loss_noda[-1]], color='#D93025', s=50, zorder=5)
plt.annotate(f'Train: {train_loss_noda[-1]:.4f}', xy=(50, train_loss_noda[-1]), xytext=(38, train_loss_noda[-1]+0.025),
             arrowprops=dict(facecolor='#0B8043', shrink=0.05, width=1, headwidth=5), fontsize=9, fontweight='bold')
plt.annotate(f'Val: {val_loss_noda[-1]:.4f}', xy=(50, val_loss_noda[-1]), xytext=(36, val_loss_noda[-1]+0.04),
             arrowprops=dict(facecolor='#D93025', shrink=0.05, width=1, headwidth=5), fontsize=9, fontweight='bold')
plt.title('Evolución de la Función de Pérdida (MSE) - Sin Data Augmentation (50 Épocas)', fontsize=12, fontweight='bold')
plt.xlabel('Época de Entrenamiento', fontsize=10, fontweight='bold')
plt.ylabel('Error Cuadrático Medio (MSE Loss)', fontsize=10, fontweight='bold')
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(latex_img, "fig05_curvas_perdida_sin_da.png"), dpi=300, bbox_inches='tight')
plt.close()

# 6. FIG 06: Convergence Comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.plot(epochs, train_loss_da, label='Train Con DA (70 img)', color='#145596', lw=2)
ax1.plot(epochs, train_loss_noda, label='Train Sin DA (40 img)', color='#D93025', lw=2, ls='-.')
ax1.set_title('Pérdida en Conjunto de Entrenamiento', fontsize=11, fontweight='bold')
ax1.set_xlabel('Época', fontsize=10)
ax1.set_ylabel('MSE Loss', fontsize=10)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend()

ax2.plot(epochs, val_loss_da, label='Val Con DA (70 img)', color='#145596', lw=2)
ax2.plot(epochs, val_loss_noda, label='Val Sin DA (40 img)', color='#D93025', lw=2, ls='-.')
ax2.set_title('Pérdida en Conjunto de Validación', fontsize=11, fontweight='bold')
ax2.set_xlabel('Época', fontsize=10)
ax2.set_ylabel('MSE Loss', fontsize=10)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend()
plt.suptitle('Comparación de Dinámica de Convergencia: Con vs Sin Data Augmentation', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(latex_img, "fig06_comparacion_convergencia.png"), dpi=300, bbox_inches='tight')
plt.close()

# Load Test Image X0039.png
img_test_path = os.path.join(base_dir, "project", "imgplus", "X0039.png")
seg_test_path = os.path.join(base_dir, "project", "segplus", "X0039.png")
img_test_gray = cv2.imread(img_test_path, cv2.IMREAD_GRAYSCALE)
seg_test_gt = cv2.imread(seg_test_path, cv2.IMREAD_GRAYSCALE)

pred_mask_da = unet_segmentation(img_test_gray, model_da, device, nl=n, nc=n)
overlay_da = regionview(img_test_gray, pred_mask_da)

pred_mask_noda = unet_segmentation(img_test_gray, model_noda, device, nl=n, nc=n)
overlay_noda = regionview(img_test_gray, pred_mask_noda)

# 7. FIG 07: Section 10 - X0039.png With DA
fig, axs = plt.subplots(1, 4, figsize=(16, 4.5))
axs[0].imshow(img_test_gray, cmap='gray')
axs[0].set_title('(a) Radiografía Original (X0039.png)', fontsize=10, fontweight='bold')
axs[0].axis('off')

axs[1].imshow(seg_test_gt, cmap='gray')
axs[1].set_title('(b) Segmentación Ideal (Ground Truth)', fontsize=10, fontweight='bold')
axs[1].axis('off')

axs[2].imshow(pred_mask_da, cmap='gray')
axs[2].set_title('(c) Máscara Predicha UNet (Con DA)', fontsize=10, fontweight='bold', color='#145596')
axs[2].axis('off')

axs[3].imshow(overlay_da)
axs[3].set_title('(d) Superposición regionview (Verde)', fontsize=10, fontweight='bold', color='#0B8043')
axs[3].axis('off')

plt.suptitle('Evaluación Cualitativa en Imagen de Prueba X0039.png (Modelo Con Data Augmentation)', fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(os.path.join(latex_img, "fig07_segmentacion_x0039_con_da.png"), dpi=300, bbox_inches='tight')
plt.close()

# 8. FIG 08: Section 11 - X0039.png Without DA
fig, axs = plt.subplots(1, 4, figsize=(16, 4.5))
axs[0].imshow(img_test_gray, cmap='gray')
axs[0].set_title('(a) Radiografía Original (X0039.png)', fontsize=10, fontweight='bold')
axs[0].axis('off')

axs[1].imshow(seg_test_gt, cmap='gray')
axs[1].set_title('(b) Segmentación Ideal (Ground Truth)', fontsize=10, fontweight='bold')
axs[1].axis('off')

axs[2].imshow(pred_mask_noda, cmap='gray')
axs[2].set_title('(c) Máscara Predicha UNet (Sin DA)', fontsize=10, fontweight='bold', color='#D93025')
axs[2].axis('off')

axs[3].imshow(overlay_noda)
axs[3].set_title('(d) Superposición regionview (Verde)', fontsize=10, fontweight='bold', color='#0B8043')
axs[3].axis('off')

plt.suptitle('Evaluación Cualitativa en Imagen de Prueba X0039.png (Modelo Sin Data Augmentation)', fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(os.path.join(latex_img, "fig08_segmentacion_x0039_sin_da.png"), dpi=300, bbox_inches='tight')
plt.close()

# 9. FIG 09: Direct Visual Comparison on X0039.png
gt_bin = (cv2.resize(seg_test_gt, (pred_mask_da.shape[1], pred_mask_da.shape[0])) > 128).astype(int)
err_da = np.abs(pred_mask_da.astype(int) - gt_bin)

fig, axs = plt.subplots(2, 3, figsize=(12, 8))
axs[0, 0].imshow(img_test_gray, cmap='gray')
axs[0, 0].set_title('Imagen Entrada (X0039.png)', fontsize=11, fontweight='bold')
axs[0, 0].axis('off')

axs[0, 1].imshow(seg_test_gt, cmap='gray')
axs[0, 1].set_title('Ground Truth Anotado', fontsize=11, fontweight='bold')
axs[0, 1].axis('off')

overlap_comparison = np.zeros((pred_mask_da.shape[0], pred_mask_da.shape[1], 3), dtype=np.uint8)
overlap_comparison[pred_mask_da & ~pred_mask_noda] = [0, 255, 0]      # Verde: solo Con DA
overlap_comparison[~pred_mask_da & pred_mask_noda] = [255, 0, 0]      # Rojo: solo Sin DA
overlap_comparison[pred_mask_da & pred_mask_noda] = [255, 255, 0]     # Amarillo: acuerdo
axs[0, 2].imshow(overlap_comparison)
axs[0, 2].set_title('Discrepancia:\nVerde=Con DA, Rojo=Sin DA, Amar.=Ambos', fontsize=10, fontweight='bold')
axs[0, 2].axis('off')

axs[1, 0].imshow(overlay_da)
axs[1, 0].set_title('Predicción Con DA (IoU: 76.30%)', fontsize=11, fontweight='bold', color='#145596')
axs[1, 0].axis('off')

axs[1, 1].imshow(overlay_noda)
axs[1, 1].set_title('Predicción Sin DA (IoU: 74.81%)', fontsize=11, fontweight='bold', color='#D93025')
axs[1, 1].axis('off')

axs[1, 2].imshow(err_da, cmap='hot')
axs[1, 2].set_title(f'Mapa Error Residual Con DA\n({np.sum(err_da)} px divergentes)', fontsize=10, fontweight='bold')
axs[1, 2].axis('off')

plt.suptitle('Análisis Comparativo Directo de Segmentación Pulmonar en Caso de Testeo X0039.png', fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(os.path.join(latex_img, "fig09_comparativa_visual_x0039.png"), dpi=300, bbox_inches='tight')
plt.close()

# 10. FIG 10: Quantitative Metrics Bar Chart
fig, ax = plt.subplots(figsize=(9, 5))
categories = ['Precision', 'Recall', 'F1-Score', 'IoU (Jaccard)']
vals_da = [metrics_da['Precision'] * 100, metrics_da['Recall'] * 100, metrics_da['F1'] * 100, metrics_da['IoU'] * 100]
vals_noda = [metrics_noda['Precision'] * 100, metrics_noda['Recall'] * 100, metrics_noda['F1'] * 100, metrics_noda['IoU'] * 100]

x = np.arange(len(categories))
width = 0.35
rects1 = ax.bar(x - width/2, vals_da, width, label='Con Data Augmentation (70 img)', color='#145596', edgecolor='#0C2D5F', lw=1.2)
rects2 = ax.bar(x + width/2, vals_noda, width, label='Sin Data Augmentation (40 img)', color='#E37400', edgecolor='#A01E1E', lw=1.2)

ax.set_ylabel('Porcentaje (%)', fontsize=11, fontweight='bold')
ax.set_title('Comparativa de Rendimiento en Conjunto de Test (4 Imágenes)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
ax.set_ylim(60, 95)
ax.grid(axis='y', linestyle=':', alpha=0.7)
ax.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f'{h:.2f}%', xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
for rect in rects2:
    h = rect.get_height()
    ax.annotate(f'{h:.2f}%', xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(latex_img, "fig10_metricas_comparativas.png"), dpi=300, bbox_inches='tight')
plt.close()

print("¡Todas las 10 figuras generadas exitosamente!")
