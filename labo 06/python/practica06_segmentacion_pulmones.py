#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
UNIVERSIDAD NACIONAL DE SAN ANTONIO ABAD DEL CUSCO (UNSAAC)
Facultad de Ingeniería Eléctrica, Electrónica, Informática y Mecánica
Escuela Profesional de Ingeniería Informática y de Sistemas
Curso: Visión por Computador — Semestre 2026-II

PRÁCTICA 06: Segmentación de Pulmones usando UNet (Deep Learning)
Estudiante: Noe Franklin Choquenaira Quispe
Código: 133962
Docente: Mg. Hans Harley Ccacyahuillca Bejar
================================================================================
Descripción:
Implementación completa de la arquitectura UNet en PyTorch para la segmentación
semántica de campos pulmonares en radiografías de tórax (Colección Shenzhen).
Compara rigurosamente el rendimiento del modelo entrenado CON Data Augmentation
(70 pares) frente al modelo entrenado SIN Data Augmentation (40 pares).
================================================================================
"""

import os
import sys
import shutil
import fnmatch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.color import label2rgb

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ==============================================================================
# 1. Configuración de Hardware y Directorios
# ==============================================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[*] Dispositivo seleccionado: {device}")
if torch.cuda.is_available():
    print(f"[*] GPU detectada: {torch.cuda.get_device_name(0)}")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROJECT_DIR = os.path.join(BASE_DIR, "project")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Semilla determinista para reproducibilidad
torch.manual_seed(42)
np.random.seed(42)

# ==============================================================================
# 2. Funciones de Soporte y Utilidades de Visión Artificial
# ==============================================================================
def num2fixstr(x, d):
    """Convierte un entero a una cadena formateada con ceros a la izquierda."""
    return '%0*d' % (d, x)

def dirfiles(img_path, img_ext, full=False):
    """Lista y ordena alfabéticamente archivos según una extensión dada."""
    files = fnmatch.filter(sorted(os.listdir(img_path)), img_ext)
    if full:
        files = [os.path.join(img_path, f) for f in files]
    return files

def num_trainable_parameters(model):
    """Calcula el número de parámetros entrenables de la red neuronal."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def regionview(img, mask):
    """
    Superpone la máscara binaria sobre la imagen radiográfica original en color.
    Mantiene compatibilidad exacta con el pipeline docente (label2rgb).
    """
    if len(img.shape) == 2:
        img_color = np.dstack((img, img, img))
    else:
        img_color = img.copy()
    mask_bin = (mask > 0).astype('int')
    overlay = label2rgb(mask_bin, image=img_color, bg_label=0)
    return overlay

def load_images(img_names, seg_names, i1, i2, st, nl=64, nc=64, echo='off'):
    """
    Carga, redimensiona y normaliza los lotes de imágenes y máscaras ideales.
    Formato de salida: tensores numpy 4D (N, 1, nl, nc) en rango [0.0, 1.0].
    """
    print(f'[*] Leyendo subconjunto {st} [{i1}:{i2}] ...')
    n = i2 - i1
    AX = np.empty((n, nl, nc), dtype='uint8')
    AY = np.empty((n, nl, nc), dtype='uint8')
    for t in range(n):
        i = i1 + t
        s_img = img_names[i]
        X = cv2.imread(s_img, cv2.IMREAD_GRAYSCALE)
        X = cv2.resize(X, (nc, nl))

        s_seg = seg_names[i]
        Y = cv2.imread(s_seg, cv2.IMREAD_GRAYSCALE)
        Y = cv2.resize(Y, (nc, nl))

        if echo == 'on':
            print(f'   -> Procesando {s_img} y {s_seg}')

        AX[t] = X
        AY[t] = Y

    ax = np.float32(AX) / 255.0
    ay = np.float32(AY) / 255.0
    ax = ax.reshape(n, 1, nl, nc)
    ay = ay.reshape(n, 1, nl, nc)
    return ax, ay

# ==============================================================================
# 3. Arquitectura UNet (Primera Implementación)
# ==============================================================================
class Unet(nn.Module):
    """
    Arquitectura UNet simétrica para segmentación biomédica:
    - 4 etapas de codificación (Downsampling mediante MaxPool2d 2x2)
    - 1 cuello de botella (Bottleneck con 16*n filtros)
    - 4 etapas de decodificación (Upsampling 2x con skip connections concatenadas)
    - Capa final Conv 1x1 con activación Sigmoid para mapa de probabilidades [0, 1]
    """
    def __init__(self, n=64, batch_size=50):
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

# ==============================================================================
# 4. Dataset y Ciclos de Entrenamiento / Evaluación
# ==============================================================================
class UnetDataset(Dataset):
    """Envoltorio PyTorch para colecciones de imágenes y máscaras en memoria."""
    def __init__(self, img_x, img_y):
        super().__init__()
        self.img_x = img_x
        self.img_y = img_y

    def __len__(self):
        return len(self.img_x)

    def __getitem__(self, item):
        return torch.from_numpy(self.img_x[item]), torch.from_numpy(self.img_y[item])

def train_epoch(model, iterator, optimizer, criterion, device):
    """Ejecuta una época completa de entrenamiento con retropropagación."""
    epoch_loss = 0
    model.train()
    for batch in iterator:
        optimizer.zero_grad()
        img, seg = batch
        img = img.to(device)
        seg = seg.to(device)

        predictions = model(img)
        loss = criterion(predictions, seg)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
    return epoch_loss / len(iterator)

def eval_epoch(model, iterator, criterion, device):
    """Evalúa el modelo en un conjunto de validación sin cálculo de gradientes."""
    epoch_loss = 0
    model.eval()
    with torch.no_grad():
        for batch in iterator:
            img, seg = batch
            img = img.to(device)
            seg = seg.to(device)

            predictions = model(img)
            loss = criterion(predictions, seg)
            epoch_loss += loss.item()
    return epoch_loss / len(iterator)

def unet_segmentation(I, model, device, nl=64, nc=64):
    """
    Aplica inferencia de UNet sobre una imagen en escala de grises de cualquier resolución.
    Realiza escalado a nl x nc, inferencia con umbralización binaria a 0.5 y reescalado final.
    """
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

def compute_metrics(qx, qy, model, device, n=64):
    """Calcula la matriz de confusión y métricas clave sobre el conjunto de test."""
    TP, FP, FN, TN = 0, 0, 0, 0
    for i in range(qx.shape[0]):
        X = qx[i, 0, :, :]
        GT = qy[i, 0, :, :]
        D = unet_segmentation(X, model, device, nl=n, nc=n)

        gt_bin = (GT > 0.5).astype(int)
        d_bin = (D > 0).astype(int)

        TP += np.sum((d_bin == 1) & (gt_bin == 1))
        FP += np.sum((d_bin == 1) & (gt_bin == 0))
        FN += np.sum((d_bin == 0) & (gt_bin == 1))
        TN += np.sum((d_bin == 0) & (gt_bin == 0))

    Pr = TP / (TP + FP + 1e-10)
    Re = TP / (TP + FN + 1e-10)
    F1 = 2 * (Pr * Re) / (Pr + Re + 1e-10)
    IoU = TP / (TP + FP + FN + 1e-10)
    return {'TP': int(TP), 'FP': int(FP), 'FN': int(FN), 'TN': int(TN),
            'Precision': float(Pr), 'Recall': float(Re), 'F1': float(F1), 'IoU': float(IoU)}

# ==============================================================================
# 5. Flujo de Ejecución Principal
# ==============================================================================
def main():
    print("=" * 80)
    print("PRÁCTICA 06: SEGMENTACIÓN DE PULMONES CON UNET")
    print("=" * 80)

    # Hiperparámetros de entrenamiento
    n = 64
    batch_size = 10
    lr = 1e-4
    num_epochs = 50

    fpath = os.path.join(PROJECT_DIR, "")
    ipath = os.path.join(PROJECT_DIR, "imgplus")
    spath = os.path.join(PROJECT_DIR, "segplus")

    img_names = dirfiles(ipath, '*.png', full=True)
    seg_names = dirfiles(spath, '*.png', full=True)
    print(f"[*] Base de datos aumentada: {len(img_names)} imágenes en imgplus, {len(seg_names)} máscaras en segplus.")

    # Partición de datos con DA (62 train, 4 val, 4 test)
    ax, ay = load_images(img_names, seg_names, 0, 62, 'train', nl=n, nc=n)
    vx, vy = load_images(img_names, seg_names, 62, 66, 'val', nl=n, nc=n)
    qx, qy = load_images(img_names, seg_names, 66, 70, 'test', nl=n, nc=n)

    train_dataset = UnetDataset(ax, ay)
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = UnetDataset(vx, vy)
    val_dataloader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)

    # Modelo con Data Augmentation
    model_da = Unet(n).to(device)
    print(f"[*] Parámetros entrenables del modelo UNet: {num_trainable_parameters(model_da):,}")

    criterion = nn.MSELoss().to(device)
    optimizer = optim.Adam(model_da.parameters(), lr=lr)

    weights_da = os.path.join(MODELS_DIR, "unet_con_da.pth")
    if os.path.exists(weights_da):
        print(f"[*] Cargando pesos pre-entrenados desde {weights_da}...")
        model_da.load_state_dict(torch.load(weights_da, map_location=device))
    else:
        print(f"[*] Entrenando UNet CON Data Augmentation durante {num_epochs} épocas...")
        for epoch in range(num_epochs):
            tr_loss = train_epoch(model_da, train_dataloader, optimizer, criterion, device)
            va_loss = eval_epoch(model_da, val_dataloader, criterion, device)
            if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == num_epochs - 1:
                print(f"   [{num2fixstr(epoch+1,3)}/{num2fixstr(num_epochs,3)}] Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f}")
        torch.save(model_da.state_dict(), weights_da)

    metrics_da = compute_metrics(qx, qy, model_da, device, n=n)
    print("\n[+] RESULTADOS CON DATA AUGMENTATION (70 IMÁGENES):")
    for k, v in metrics_da.items():
        if isinstance(v, float):
            print(f"    - {k:10s}: {v:.4f} ({v*100:.2f}%)")
        else:
            print(f"    - {k:10s}: {v}")

    # Modelo Sin Data Augmentation (40 imágenes originales)
    ipath_orig = os.path.join(PROJECT_DIR, "images")
    spath_orig = os.path.join(PROJECT_DIR, "segmentation")
    img_orig_names = dirfiles(ipath_orig, '*.png', full=True)
    seg_orig_names = dirfiles(spath_orig, '*.png', full=True)

    ax_orig, ay_orig = load_images(img_orig_names, seg_orig_names, 0, 32, 'train_no_da', nl=n, nc=n)
    vx_orig, vy_orig = load_images(img_orig_names, seg_orig_names, 32, 36, 'val_no_da', nl=n, nc=n)
    qx_orig, qy_orig = load_images(img_orig_names, seg_orig_names, 36, 40, 'test_no_da', nl=n, nc=n)

    train_dataset_orig = UnetDataset(ax_orig, ay_orig)
    train_dataloader_orig = DataLoader(dataset=train_dataset_orig, batch_size=batch_size, shuffle=True)
    val_dataset_orig = UnetDataset(vx_orig, vy_orig)
    val_dataloader_orig = DataLoader(dataset=val_dataset_orig, batch_size=batch_size, shuffle=False)

    model_noda = Unet(n).to(device)
    optimizer_noda = optim.Adam(model_noda.parameters(), lr=lr)

    weights_noda = os.path.join(MODELS_DIR, "unet_sin_da.pth")
    if os.path.exists(weights_noda):
        print(f"\n[*] Cargando pesos pre-entrenados sin DA desde {weights_noda}...")
        model_noda.load_state_dict(torch.load(weights_noda, map_location=device))
    else:
        print(f"\n[*] Entrenando UNet SIN Data Augmentation durante {num_epochs} épocas...")
        for epoch in range(num_epochs):
            tr_loss = train_epoch(model_noda, train_dataloader_orig, optimizer_noda, criterion, device)
            va_loss = eval_epoch(model_noda, val_dataloader_orig, criterion, device)
            if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == num_epochs - 1:
                print(f"   [{num2fixstr(epoch+1,3)}/{num2fixstr(num_epochs,3)}] Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f}")
        torch.save(model_noda.state_dict(), weights_noda)

    metrics_noda = compute_metrics(qx_orig, qy_orig, model_noda, device, n=n)
    print("\n[+] RESULTADOS SIN DATA AUGMENTATION (40 IMÁGENES):")
    for k, v in metrics_noda.items():
        if isinstance(v, float):
            print(f"    - {k:10s}: {v:.4f} ({v*100:.2f}%)")
        else:
            print(f"    - {k:10s}: {v}")

    print("\n" + "=" * 80)
    print("CUADRO COMPARATIVO DE RENDIMIENTO:")
    print("=" * 80)
    print(f"{'Métrica':<15} | {'Con DA (70 img)':<18} | {'Sin DA (40 img)':<18} | {'Diferencia':<12}")
    print("-" * 70)
    for m in ['Precision', 'Recall', 'F1', 'IoU']:
        v_da = metrics_da[m] * 100
        v_no = metrics_noda[m] * 100
        diff = v_da - v_no
        sign = "+" if diff >= 0 else ""
        print(f"{m:<15} | {v_da:6.2f}%            | {v_no:6.2f}%            | {sign}{diff:5.2f}%")
    print("=" * 80)

if __name__ == '__main__':
    main()
