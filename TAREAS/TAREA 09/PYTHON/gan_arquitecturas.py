# -*- coding: utf-8 -*-
"""
gan_arquitecturas.py
--------------------
Implementación limpia, modular y verificable en PyTorch de las arquitecturas GAN
estudiadas en `F:\\unsaac\\vision\\UNIDAD III\\GAN`:
  1. DCGAN (`DCGAN_Shuriken.ipynb`): Generador convolucional transpuesto (nz=100,
     ngf=64, nc=3 -> 64x64) y Discriminador strided-conv (ndf=64) con inicialización
     N(0, 0.02), pérdida BCE no saturante y corrección del bug de normalización uint8
     del dataset `shuriken_64x64.npy`.
  2. f-AnoGAN / WGAN-GP ResNet (`AnomalyDetection_f_AnoGan.ipynb`): `GoodGenerator`,
     `GoodDiscriminator` (con `LayerNorm` y extractor `extract_feature` de 8 192 dim.)
     y `Encoder` (`izif`), penalización de gradiente WGAN-GP (`lambda=10`) y puntaje
     de anomalía `A(x) = MSE(x, G(E(x))) + alpha * MSE(f(x), f(G(E(x))))`.
  3. Conexión SRGAN / Verificación Facial en Baja Resolución (`14_GAN.pptx.pdf`,
     diapositivas 22-40; Prieto, Pulgar, Flynn & Mery, PSIVT 2022): protocolo de
     estrés de resolución (112->56->28->14 px) sobre los rostros encontrados de Loreto
     midiendo la caída de similitud coseno AdaFace y norma de calidad `||f||_2`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.autograd as autograd
import torch.nn as nn


# =============================================================================
# 1. ARQUITECTURA DCGAN (DCGAN_Shuriken.ipynb — Radford et al., 2015)
# =============================================================================


def dcgan_weights_init(module: nn.Module) -> None:
    """Inicialización canónica DCGAN: Conv ~ N(0, 0.02); BN weight ~ N(1, 0.02), bias = 0."""
    classname = module.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)


class DCGANGenerator(nn.Module):
    """Generador DCGAN 64x64 idéntico a `DCGAN_Shuriken.ipynb` (3 576 704 parámetros)."""

    def __init__(self, nz: int = 100, ngf: int = 64, nc: int = 3) -> None:
        super().__init__()
        self.nz = nz
        self.ngf = ngf
        self.nc = nc
        self.main = nn.Sequential(
            # (B, nz, 1, 1) -> (B, ngf*8, 4, 4)
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # (B, ngf*8, 4, 4) -> (B, ngf*4, 8, 8)
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # (B, ngf*4, 8, 8) -> (B, ngf*2, 16, 16)
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # (B, ngf*2, 16, 16) -> (B, ngf, 32, 32)
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # (B, ngf, 32, 32) -> (B, nc, 64, 64)
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.main(z)


class DCGANDiscriminator(nn.Module):
    """Discriminador DCGAN 64x64 idéntico a `DCGAN_Shuriken.ipynb` (2 765 568 parámetros)."""

    def __init__(self, nc: int = 3, ndf: int = 64) -> None:
        super().__init__()
        self.nc = nc
        self.ndf = ndf
        self.main = nn.Sequential(
            # (B, nc, 64, 64) -> (B, ndf, 32, 32) — sin BatchNorm en la capa 1
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, ndf, 32, 32) -> (B, ndf*2, 16, 16)
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, ndf*2, 16, 16) -> (B, ndf*4, 8, 8)
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, ndf*4, 8, 8) -> (B, ndf*8, 4, 4)
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, ndf*8, 4, 4) -> (B, 1, 1, 1)
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x).view(-1)


def normalizar_shuriken_uint8(arr_norm: np.ndarray) -> np.ndarray:
    """
    Convierte correctamente el arreglo `shuriken_64x64.npy` (pre-normalizado en [-1, 1])
    hacia uint8 [0, 255], evitando el desbordamiento módulo 256 presente en
    `(X[i]*255).astype(np.uint8)` de la celda 13 del cuaderno de referencia.
    """
    escalado = np.clip((arr_norm.astype(np.float64) + 1.0) * 127.5, 0.0, 255.0)
    return np.rint(escalado).astype(np.uint8)


# =============================================================================
# 2. ARQUITECTURA f-AnoGAN / WGAN-GP RESNET (AnomalyDetection_f_AnoGan.ipynb)
# =============================================================================


class MyConvo2d(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        he_init: bool = True,
        stride: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.he_init = he_init
        self.padding = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(
            input_dim,
            output_dim,
            kernel_size,
            stride=stride,
            padding=self.padding,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ConvMeanPool(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        he_init: bool = True,
    ) -> None:
        super().__init__()
        self.conv = MyConvo2d(input_dim, output_dim, kernel_size, he_init=he_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return (
            out[:, :, ::2, ::2]
            + out[:, :, 1::2, ::2]
            + out[:, :, ::2, 1::2]
            + out[:, :, 1::2, 1::2]
        ) / 4.0


class MeanPoolConv(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        he_init: bool = True,
    ) -> None:
        super().__init__()
        self.conv = MyConvo2d(input_dim, output_dim, kernel_size, he_init=he_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = (
            x[:, :, ::2, ::2]
            + x[:, :, 1::2, ::2]
            + x[:, :, ::2, 1::2]
            + x[:, :, 1::2, 1::2]
        ) / 4.0
        return self.conv(pooled)


class DepthToSpace(nn.Module):
    def __init__(self, block_size: int) -> None:
        super().__init__()
        self.block_size = block_size
        self.block_size_sq = block_size * block_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.permute(0, 2, 3, 1)
        b, h, w, d = out.size()
        s_d = int(d / self.block_size_sq)
        s_w = int(w * self.block_size)
        s_h = int(h * self.block_size)
        t1 = out.reshape(b, h, w, self.block_size_sq, s_d)
        spl = t1.split(self.block_size, 3)
        stacks = [t_t.reshape(b, h, s_w, s_d) for t_t in spl]
        out = torch.stack(stacks, 0).transpose(0, 1).permute(0, 2, 1, 3, 4).reshape(b, s_h, s_w, s_d)
        return out.permute(0, 3, 1, 2)


class UpSampleConv(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        he_init: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.conv = MyConvo2d(input_dim, output_dim, kernel_size, he_init=he_init, bias=bias)
        self.depth_to_space = DepthToSpace(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat((x, x, x, x), 1)
        out = self.depth_to_space(out)
        return self.conv(out)


class ResidualBlock(nn.Module):
    """Bloque residual pre-activación de WGAN-GP (`BatchNorm2d` en up, `LayerNorm` en down)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        resample: str | None = None,
        hw: int = 64,
    ) -> None:
        super().__init__()
        self.resample = resample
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
        shortcut = self.shortcut(x)
        out = self.conv_1(self.relu(self.bn1(x)))
        out = self.conv_2(self.relu(self.bn2(out)))
        return shortcut + out


class GoodGenerator(nn.Module):
    """Generador ResNet WGAN-GP 64x64 de f-AnoGAN (`NOISE_SIZE=128`, `DIM=64`)."""

    def __init__(self, dim: int = 64, noise_size: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.noise_size = noise_size
        self.ln1 = nn.Linear(noise_size, 4 * 4 * 8 * dim)
        self.rb1 = ResidualBlock(8 * dim, 8 * dim, 3, resample="up")
        self.rb2 = ResidualBlock(8 * dim, 4 * dim, 3, resample="up")
        self.rb3 = ResidualBlock(4 * dim, 2 * dim, 3, resample="up")
        self.rb4 = ResidualBlock(2 * dim, 1 * dim, 3, resample="up")
        self.bn = nn.BatchNorm2d(dim)
        self.conv1 = MyConvo2d(dim, 3, 3)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.initialize()

    def initialize(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.ln1(z).view(-1, 8 * self.dim, 4, 4)
        out = self.rb1(out)
        out = self.rb2(out)
        out = self.rb3(out)
        out = self.rb4(out)
        out = self.relu(self.bn(out))
        return self.tanh(self.conv1(out))


class GoodDiscriminator(nn.Module):
    """Crítico ResNet WGAN-GP con `LayerNorm` y extractor de características `f(x)` (8 192-D)."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.conv1 = MyConvo2d(3, dim, 3, he_init=False)
        self.rb1 = ResidualBlock(dim, 2 * dim, 3, resample="down", hw=64)
        self.rb2 = ResidualBlock(2 * dim, 4 * dim, 3, resample="down", hw=32)
        self.rb3 = ResidualBlock(4 * dim, 8 * dim, 3, resample="down", hw=16)
        self.rb4 = ResidualBlock(8 * dim, 8 * dim, 3, resample="down", hw=8)
        self.ln1 = nn.Linear(4 * 4 * 8 * dim, 1)
        self.initialize()

    def initialize(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def extract_feature(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.rb1(out)
        out = self.rb2(out)
        out = self.rb3(out)
        out = self.rb4(out)
        return out.reshape(-1, 4 * 4 * 8 * self.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_feature(x)
        return self.ln1(feat).view(-1)


class FAnoGANEncoder(nn.Module):
    """Codificador `E(x)` de f-AnoGAN (`izif`): mapea imagen 3x64x64 al espacio latente [-1, 1]^128."""

    def __init__(self, dim: int = 64, noise_size: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.noise_size = noise_size
        self.dropout = nn.Dropout(0.0)
        self.conv1 = nn.Conv2d(3, dim, 3, stride=1, padding=1)
        self.rb1 = ResidualBlock(dim, 2 * dim, 3, resample="down", hw=64)
        self.rb2 = ResidualBlock(2 * dim, 4 * dim, 3, resample="down", hw=32)
        self.rb3 = ResidualBlock(4 * dim, 8 * dim, 3, resample="down", hw=16)
        self.rb4 = ResidualBlock(8 * dim, 8 * dim, 3, resample="down", hw=8)
        self.ln1 = nn.Linear(4 * 4 * 8 * dim, noise_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.dropout(x))
        out = self.rb1(out)
        out = self.rb2(out)
        out = self.rb3(out)
        out = self.rb4(out)
        out = out.reshape(-1, 4 * 4 * 8 * self.dim)
        return torch.tanh(self.ln1(out))


def calc_gradient_penalty(
    net_d: nn.Module,
    real_data: torch.Tensor,
    fake_data: torch.Tensor,
    lambda_gp: float = 10.0,
) -> torch.Tensor:
    """Penalización de gradiente WGAN-GP (Gulrajani et al., 2017): lambda * E[(||grad D(x_hat)||_2 - 1)^2]."""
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
    )[0]
    gradients = gradients.view(b, -1)
    return ((gradients.norm(2, dim=1) - 1.0) ** 2).mean() * lambda_gp


def anomaly_score_izif(
    x: torch.Tensor,
    net_g: GoodGenerator,
    net_d: GoodDiscriminator,
    net_e: FAnoGANEncoder,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calcula A(x) = MSE(x, G(E(x))) + alpha * MSE(f(x), f(G(E(x)))) por muestra del lote."""
    z_hat = net_e(x)
    x_hat = net_g(z_hat)
    f_real = net_d.extract_feature(x)
    f_rec = net_d.extract_feature(x_hat)
    img_err = ((x_hat - x) ** 2).mean(dim=(1, 2, 3))
    feat_err = ((f_rec - f_real) ** 2).mean(dim=1)
    return img_err + alpha * feat_err, img_err, feat_err


# =============================================================================
# 3. AUDITORÍA ARQUITECTURAL EN GPU/CPU Y ESTRÉS DE RESOLUCIÓN (CONEXIÓN SRGAN)
# =============================================================================


def contar_parametros(model: nn.Module) -> int:
    """Devuelve el número total de parámetros entrenables del módulo PyTorch."""
    return int(sum(p.numel() for p in model.parameters()))


def auditar_arquitecturas_gan(device: torch.device, adaface_params: int) -> Dict[str, Any]:
    """
    Instancia y valida con tensores reales en `device` las arquitecturas de
    `UNIDAD III/GAN` (DCGAN y f-AnoGAN) más la verificación de la corrección
    uint8 para `shuriken_64x64.npy`.
    """
    torch.manual_seed(42)

    # 1) DCGAN
    dcgan_g = DCGANGenerator(nz=100, ngf=64, nc=3).to(device)
    dcgan_d = DCGANDiscriminator(nc=3, ndf=64).to(device)
    dcgan_g.apply(dcgan_weights_init)
    dcgan_d.apply(dcgan_weights_init)
    dcgan_g.eval()
    dcgan_d.eval()

    with torch.no_grad():
        z_dc = torch.randn(4, 100, 1, 1, device=device)
        fake_dc = dcgan_g(z_dc)
        prob_dc = dcgan_d(fake_dc)

    assert list(fake_dc.shape) == [4, 3, 64, 64]
    assert list(prob_dc.shape) == [4]
    assert float(fake_dc.min()) >= -1.0 and float(fake_dc.max()) <= 1.0
    assert float(prob_dc.min()) >= 0.0 and float(prob_dc.max()) <= 1.0

    # Verificación del bug uint8 en shuriken_64x64.npy (rango [-0.984314, 0.843137])
    sample_shuriken = np.array([-0.984314, -0.5, 0.0, 0.843137], dtype=np.float64)
    buggy_u8 = (sample_shuriken * 255.0).astype(np.uint8).tolist()
    fixed_u8 = normalizar_shuriken_uint8(sample_shuriken).tolist()

    # 2) f-AnoGAN (WGAN-GP ResNet + Encoder izif)
    fano_g = GoodGenerator(dim=64, noise_size=128).to(device)
    fano_d = GoodDiscriminator(dim=64).to(device)
    fano_e = FAnoGANEncoder(dim=64, noise_size=128).to(device)

    z_fa = torch.randn(2, 128, device=device)
    real_fa = torch.randn(2, 3, 64, 64, device=device).clamp(-1.0, 1.0)
    fake_fa = fano_g(z_fa)
    gp_val = calc_gradient_penalty(fano_d, real_fa, fake_fa.detach(), lambda_gp=10.0)

    fano_g.eval()
    fano_d.eval()
    fano_e.eval()
    with torch.no_grad():
        feat_fa = fano_d.extract_feature(real_fa)
        critic_fa = fano_d(real_fa)
        z_enc = fano_e(real_fa)
        score_fa, img_err_fa, feat_err_fa = anomaly_score_izif(
            real_fa, fano_g, fano_d, fano_e, alpha=1.0
        )

    assert list(fake_fa.shape) == [2, 3, 64, 64]
    assert list(feat_fa.shape) == [2, 8192]
    assert list(critic_fa.shape) == [2]
    assert list(z_enc.shape) == [2, 128]
    assert float(z_enc.min()) >= -1.0 and float(z_enc.max()) <= 1.0

    # Liberar memoria GPU temporal
    del dcgan_g, dcgan_d, fano_g, fano_d, fano_e
    if device.type == "cuda":
        torch.cuda.empty_cache()

    p_dc_g = contar_parametros(DCGANGenerator())
    p_dc_d = contar_parametros(DCGANDiscriminator())
    p_fa_g = contar_parametros(GoodGenerator())
    p_fa_d = contar_parametros(GoodDiscriminator())
    p_fa_e = contar_parametros(FAnoGANEncoder())

    return {
        "dcgan": {
            "nombre": "DCGAN (Shuriken 64x64)",
            "latent_dim": 100,
            "image_size": 64,
            "channels": 3,
            "params_G": p_dc_g,
            "params_D": p_dc_d,
            "params_total": p_dc_g + p_dc_d,
            "output_shape_G": [4, 3, 64, 64],
            "output_shape_D": [4],
            "range_G": [round(float(fake_dc.min()), 4), round(float(fake_dc.max()), 4)],
            "range_D": [round(float(prob_dc.min()), 4), round(float(prob_dc.max()), 4)],
            "shuriken_bug_demo": {
                "input_norm": sample_shuriken.tolist(),
                "buggy_uint8_wrap": buggy_u8,
                "fixed_uint8": fixed_u8,
            },
            "loss": "BCELoss (no saturante para G)",
            "optimizer": "Adam(lr=2e-4, betas=(0.5, 0.999))",
            "epochs_ref": 90,
        },
        "fanogan": {
            "nombre": "f-AnoGAN (WGAN-GP ResNet + Encoder izif)",
            "latent_dim": 128,
            "image_size": 64,
            "channels": 3,
            "feature_dim_D": 8192,
            "params_G": p_fa_g,
            "params_D": p_fa_d,
            "params_E": p_fa_e,
            "params_total": p_fa_g + p_fa_d + p_fa_e,
            "output_shape_G": [2, 3, 64, 64],
            "feature_shape_D": [2, 8192],
            "latent_shape_E": [2, 128],
            "gradient_penalty_sample": round(float(gp_val.item()), 4),
            "anomaly_score_sample_mean": round(float(score_fa.mean().item()), 4),
            "img_mse_sample_mean": round(float(img_err_fa.mean().item()), 4),
            "feat_mse_sample_mean": round(float(feat_err_fa.mean().item()), 4),
            "loss_gan": "Wasserstein + GP (lambda=10, n_critic=5)",
            "loss_encoder": "izif: MSE(x, G(E(x))) + alpha * MSE(f(x), f(G(E(x))))",
            "optimizer": "Adam(lr=1e-4, betas=(0.0, 0.9))",
            "roc_auc_mnist_ref": 0.996213,
        },
        "comparativa_parametros": [
            {"modelo": "DCGAN — Generador G", "familia": "DCGAN", "parametros": p_dc_g},
            {"modelo": "DCGAN — Discriminador D", "familia": "DCGAN", "parametros": p_dc_d},
            {"modelo": "f-AnoGAN — Generador G", "familia": "f-AnoGAN", "parametros": p_fa_g},
            {"modelo": "f-AnoGAN — Crítico D", "familia": "f-AnoGAN", "parametros": p_fa_d},
            {"modelo": "f-AnoGAN — Encoder E", "familia": "f-AnoGAN", "parametros": p_fa_e},
            {"modelo": "AdaFace IR-101 (SearchFace)", "familia": "AdaFace", "parametros": int(adaface_params)},
        ],
    }


def evaluar_degradacion_resolucion(
    enrolled_emb: np.ndarray,
    matched_crops_rgb: List[Tuple[str, np.ndarray]],
    embed_fn,
    resoluciones: List[int] | None = None,
    umbral: float = 0.45,
) -> Dict[str, Any]:
    """
    Evalúa la caída de similitud coseno AdaFace y de la norma de calidad `||f||_2`
    al degradar los 5 rostros encontrados de Loreto a resoluciones típicas de
    `14_GAN.pptx.pdf` (Prieto et al., PSIVT 2022: 112, 56, 28 y 14 px) con
    reescalado bicúbico de retorno a 112x112, cuantificando el umbral crítico
    donde la super-resolución basada en GANs (SRGAN) resulta relevante y donde
    aparece riesgo de alucinación de identidad (14x14).
    """
    if resoluciones is None:
        resoluciones = [112, 56, 28, 14]

    x_ref = enrolled_emb.reshape(1, 512)
    por_resolucion: List[Dict[str, Any]] = []

    for res in resoluciones:
        crops_proc: List[np.ndarray] = []
        for _, crop_rgb in matched_crops_rgb:
            if res == 112:
                c112 = cv2.resize(crop_rgb, (112, 112), interpolation=cv2.INTER_AREA)
            else:
                low = cv2.resize(crop_rgb, (res, res), interpolation=cv2.INTER_AREA)
                c112 = cv2.resize(low, (112, 112), interpolation=cv2.INTER_CUBIC)
            crops_proc.append(c112)

        embs, norms = embed_fn(crops_proc)
        scores = (embs @ x_ref.T).reshape(-1)
        detalles = []
        for idx, (fname, _) in enumerate(matched_crops_rgb):
            sc = float(scores[idx])
            detalles.append(
                {
                    "archivo": fname,
                    "score": round(sc, 6),
                    "norma": round(float(norms[idx]), 4),
                    "match_gt_045": bool(sc > umbral),
                }
            )

        por_resolucion.append(
            {
                "resolucion_px": int(res),
                "etiqueta": f"{res}x{res}",
                "score_medio": round(float(np.mean(scores)), 6),
                "score_min": round(float(np.min(scores)), 6),
                "score_max": round(float(np.max(scores)), 6),
                "norma_media": round(float(np.mean(norms)), 4),
                "matches_sobre_umbral": int(np.sum(scores > umbral)),
                "total_galeria": len(matched_crops_rgb),
                "tasa_deteccion_pct": round(float(np.mean(scores > umbral) * 100.0), 2),
                "por_imagen": detalles,
            }
        )

    return {
        "umbral": float(umbral),
        "referencia_clase": "14_GAN.pptx.pdf (Slides 22-40; Ledig et al. SRGAN 2017; Prieto, Pulgar, Flynn & Mery, PSIVT 2022)",
        "resultados": por_resolucion,
    }
