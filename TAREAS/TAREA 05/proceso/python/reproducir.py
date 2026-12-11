"""Reconstruye los entregables; --entrenar autoriza recalcular resultados guardados."""
import argparse
from importlib.metadata import version
import subprocess
import sys

from preparar_datos import WORK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrenar",action="store_true",
                        help="Vuelve a entrenar y reemplaza resultados/modelos generados")
    args = parser.parse_args()
    packages = ["torch","torchvision","numpy","matplotlib","scikit-learn","seaborn",
                "Pillow","nbformat","nbclient","ipykernel","pypdf","PyMuPDF"]
    (WORK / "requirements-entorno.txt").write_text(
        "# Versiones observadas en la máquina del experimento.\n" +
        "\n".join(f"{package}=={version(package)}" for package in packages)+"\n",encoding="utf-8")
    commands = (["entrenar.py"] if args.entrenar else []) + [
        "generar_figuras.py", "generar_figuras_resumen.py", "generar_informe.py", "revisar_pdf.py", "generar_cuaderno.py",
        "ejecutar_cuaderno.py", "auditar_cuaderno.py", "verificar.py", "publicar.py", "verificar_entrega.py"]
    for name in commands:
        print(f"\nEjecutando {name}",flush=True)
        subprocess.run([sys.executable,str(WORK / "python" / name)],check=True)


if __name__ == "__main__":
    main()
