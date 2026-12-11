# VISION-lab-Task

Repositorio de laboratorios, tareas, exámenes y material de estudio del curso de **Visión Computacional** (UNSAAC).

## Estructura del repositorio

| Carpeta | Contenido |
| --- | --- |
| `exam/` | Exámenes y soluciones (PDF y LaTeX) |
| `labo 01/` – `labo 09/` | Prácticas de laboratorio 01 a 09 (notebooks, scripts Python, Colab, informes LaTeX/PDF e imágenes) |
| `material-pdf/` | Material teórico y diapositivas del curso |
| `TAREAS/` | Tareas 01 a 09 (código, cuadernos Colab, informes y resultados) |
| `UNIDAD II/` | Material y ejercicios de la Unidad II (Segmentación, U-Net, CNN, Transfer Learning) |
| `UNIDAD III/` | Material y archivos de la Unidad III (GAN) |

## Notas sobre archivos excluidos (`.gitignore`)

Para mantener el repositorio liviano y compatible con el límite de 100 MB por archivo de GitHub, se excluyeron entornos virtuales (`.venv/`), cachés (`__pycache__/`), artefactos temporales de LaTeX y datasets/pesos pesados descargables:

- `labo 06/Shenzhen.zip`, `labo 06/Shenzhen/`, `labo 06/models/*.pth`
- `cifar-10-python.tar.gz` y `cifar-10-batches-py/` en `labo 08/`
- Copias extraídas/duplicadas de `catdog/` y `eyenose/` en `labo 08/` (se conservan `cats_dogs_light.zip` y `eyenose.zip` en `labo 08/`)
