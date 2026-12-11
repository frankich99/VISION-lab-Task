"""Pruebas de coherencia numérica, cuaderno, preprocesamiento y entrega PDF."""
import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest

import nbformat
import numpy as np
from PIL import Image
from pypdf import PdfReader
import torch
from torch.utils.data import DataLoader, TensorDataset

from cnn_utils import CLASSES, ImageLoader, Letterbox, SimpleCNN, evaluate_model, train_model
from preparar_datos import ROOT, WORK
from auditar_cuaderno import audit_notebook, EXPECTED_FIGURES


class TestBikes3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.metrics = json.loads((WORK / "resultados/metricas.json").read_text(encoding="utf-8"))
        cls.exp = json.loads((WORK / "resultados/experimento.json").read_text(encoding="utf-8"))

    def test_original_utilities_unchanged(self):
        self.assertEqual((ROOT / "MATERIAL-DE-DESARROLLO/cnn_utils.py").read_bytes(),
                         (WORK / "python/cnn_utils_original.py").read_bytes())

    def test_inventory_counts_and_decoding(self):
        audit = json.loads((WORK / "resultados/auditoria_dataset.json").read_text())
        self.assertEqual(audit["n_images"], 762)
        self.assertEqual(audit["cross_split_duplicate_groups"], [])
        self.assertEqual(audit["sizes"], {"96x160": 762})
        for split, expected in [("train",450),("val",60),("test",252)]:
            ds = ImageLoader(WORK / "datos/bikes3" / split)
            self.assertEqual(len(ds), expected)
            self.assertEqual(ds.class_to_idx, {"bikes":0,"noperson":1,"person":2})
            tensor, label = ds[0]
            self.assertEqual(tuple(tensor.shape), (3,64,64))
            self.assertTrue(torch.equal(tensor[0], tensor[1]))
            self.assertTrue(torch.equal(tensor[1], tensor[2]))
            self.assertTrue(0 <= tensor.min() <= tensor.max() <= 1)

    def test_letterbox_preserves_tall_shape(self):
        image = Image.new("L", (96,160), 255)
        out = np.asarray(Letterbox(64)(image))
        self.assertEqual(out.shape, (64,64,3))
        mask = out[:,:,0] == 255
        ys, xs = np.where(mask)
        self.assertEqual((xs.max()-xs.min()+1, ys.max()-ys.min()+1),(38,64))
        self.assertTrue(np.all(out[:,0] == 128))

    def test_architecture_and_invalid_input(self):
        model = SimpleCNN()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1054179)
        self.assertEqual(tuple(model(torch.zeros(2,3,64,64)).shape), (2,3))
        with self.assertRaises(ValueError):
            model(torch.zeros(2,3,32,32))

    def test_metrics_weight_samples_not_batches(self):
        logits = torch.tensor([[4.,0.,0.], [0.,4.,0.], [4.,0.,0.]])
        labels = torch.tensor([0,1,2])
        result = evaluate_model(torch.nn.Identity(), DataLoader(TensorDataset(logits,labels),
                                batch_size=2), verbose=False)
        self.assertAlmostEqual(result["accuracy"], 2/3)
        self.assertAlmostEqual(result["loss"], torch.nn.functional.cross_entropy(logits,labels).item(), places=6)

    def test_selection_and_metrics_consistency(self):
        history = json.loads((WORK / "resultados/historial.json").read_text())
        best = max(history, key=lambda row:(row["val_acc"],-row["val_loss"]))
        self.assertEqual(best["epoch"], self.exp["best_epoch"])
        self.assertFalse(self.exp["test_used_for_selection"])
        for split, result in self.metrics.items():
            cm = np.asarray(result["confusion_matrix"])
            self.assertEqual(cm.sum(), result["n"])
            self.assertAlmostEqual(cm.trace()/cm.sum(), result["accuracy"])
            self.assertEqual(len(result["y_pred"]), result["n"])
            self.assertTrue(np.allclose(np.sum(result["probabilities"],axis=1),1,atol=1e-6))
            with (WORK / f"resultados/predicciones_{split}.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), result["n"])

    def test_checkpoint_is_saved_even_with_zero_accuracy(self):
        model = torch.nn.Linear(1,3)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.copy_(torch.tensor([1.,0.,0.]))
        ds = TensorDataset(torch.zeros(3,1),torch.full((3,),2,dtype=torch.long))
        loader = DataLoader(ds,batch_size=2)
        base = WORK / "pruebas"
        base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            checkpoint = Path(directory) / "best_model.pt"
            history = train_model(model,loader,loader,torch.nn.CrossEntropyLoss(),
                                  torch.optim.SGD(model.parameters(),lr=0),
                                  epochs=2,patience=1,save_path=checkpoint)
            self.assertTrue(checkpoint.exists())
            self.assertTrue(checkpoint.with_name("last_model.pt").exists())
            self.assertEqual(history[0]["val_acc"],0)
            self.assertTrue(history[0]["best"])

    def test_checkpoint_reproduces_predictions(self):
        model = SimpleCNN()
        path = WORK / "modelos/best_model.pt"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), self.exp["checkpoint_sha256"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        ds = ImageLoader(WORK / "datos/bikes3/test")
        result = evaluate_model(model, DataLoader(ds,batch_size=32), verbose=False)
        self.assertEqual(result["y_pred"], self.metrics["test"]["y_pred"])
        self.assertAlmostEqual(result["loss"], self.metrics["test"]["loss"],places=7)

    def test_notebook_executed_and_agrees(self):
        nb = nbformat.read(WORK / "colab/CNN_Bikes3_completo.ipynb",as_version=4)
        nbformat.validate(nb)
        code = [cell for cell in nb.cells if cell.cell_type == "code"]
        self.assertTrue(all(cell.execution_count is not None for cell in code))
        self.assertFalse(any(out.output_type == "error" for cell in code for out in cell.outputs))
        repeated = json.loads((WORK / "salidas_cuaderno/metricas.json").read_text(encoding="utf-8"))
        for split in ["train","val","test"]:
            self.assertEqual(repeated[split]["confusion_matrix"],self.metrics[split]["confusion_matrix"])

    def test_figures_and_pdf(self):
        required = {"01_muestras_dataset", "02_distribucion", "03_preprocesamiento",
                    "04_arquitectura", "accuracy_validacion", "perdidas",
                    "confusion_train", "confusion_val", "confusion_test",
                    "08_metricas_por_clase", "09_predicciones_correctas",
                    "10_errores", "11_calibracion"}
        self.assertTrue(required.issubset({p.stem for p in (WORK / "img").glob("*.pdf")}))
        source = (WORK / "latex/main.tex").read_text(encoding="utf-8")
        included = {Path(name).stem for name in re.findall(r"\\panel\{([^}]+)\}",source)}
        self.assertEqual(included,required)
        self.assertNotIn("thebibliography",source)
        self.assertNotIn("\\bibitem",source)
        path = WORK / "latex/main.pdf"
        pdf = PdfReader(path)
        self.assertGreaterEqual(len(pdf.pages),6)
        self.assertLessEqual(len(pdf.pages),15)
        text = "\n".join(page.extract_text() for page in pdf.pages)
        normalized = " ".join(text.split())
        self.assertIn("Noe Franklin Choquenaira Quispe",normalized)
        self.assertIn("133962",text)
        self.assertIn("Visión por Computador",normalized)
        self.assertIn("2026-II",text)
        self.assertNotIn("Nombre y apellidos del estudiante",text)
        self.assertIn("86,51",text)
        self.assertNotIn("??",text)
        self.assertNotIn("Referencias",text)
        self.assertNotIn("Bibliografía",text)
        log = (WORK / "latex/main.log").read_text(encoding="utf-8",errors="replace")
        self.assertNotIn("undefined references",log)
        self.assertNotIn("Overfull",log)
        self.assertNotIn("Fatal error",log)

    def test_notebook_sections_immediate_outputs_and_identity(self):
        nb = nbformat.read(WORK / "colab/CNN_Bikes3_completo.ipynb",as_version=4)
        self.assertIn("Noe Franklin Choquenaira Quispe",nb.cells[0].source)
        self.assertIn("Visión por Computador",nb.cells[0].source)
        report = audit_notebook(WORK / "colab/CNN_Bikes3_completo.ipynb")
        self.assertEqual(report["notebook_figure_outputs"],13)
        self.assertFalse(report["final_gallery"])
        root = WORK / "salidas_cuaderno"
        figure_index = json.loads((root / "indice_figuras.json").read_text(encoding="utf-8"))
        self.assertEqual({item["stem"]:item["section"] for item in figure_index},EXPECTED_FIGURES)
        for name in EXPECTED_FIGURES:
            for ext in ["png","pdf"]:
                self.assertTrue((root / "img" / f"{name}.{ext}").is_file())
        nb_cal = json.loads((root / "calibracion.json").read_text())
        report_cal = json.loads((WORK / "resultados/calibracion.json").read_text())
        self.assertAlmostEqual(nb_cal["ece"],report_cal["ece"],places=8)

    def test_summary_cases_match_saved_predictions(self):
        cases = json.loads((WORK / "resultados/casos_informe_breve.json").read_text(encoding="utf-8"))
        result = self.metrics["test"]
        self.assertEqual([case["case"] for case in cases],list("ABCDEF"))
        for i, case in enumerate(cases):
            index = case["index"]
            self.assertEqual(case["true"],result["y_true"][index])
            self.assertEqual(case["prediction"],result["y_pred"][index])
            self.assertEqual(case["confidence"],max(result["probabilities"][index]))
            self.assertEqual(case["true"]==case["prediction"],i<3)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBikes3)
    with (WORK / "resultados/verificacion.txt").open("w",encoding="utf-8") as log:
        result = unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    print((WORK / "resultados/verificacion.txt").read_text(encoding="utf-8"))
    raise SystemExit(0 if result.wasSuccessful() else 1)
