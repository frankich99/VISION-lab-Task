import json
import shutil
from pathlib import Path

def update_nb_catsdogs(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Celda 2: Ejercicio 1.1 (Descarga / Preparación)
    nb["cells"][2]["source"] = [
        "import os\n",
        "import sys\n",
        "import shutil\n",
        "import zipfile\n",
        "from pathlib import Path\n",
        "\n",
        "# 1. Asegurar acceso al módulo cnn_utils si se ejecuta desde colab/ o directorio raíz\n",
        "for p in [Path('.'), Path('..')]:\n",
        "    if (p / 'cnn_utils.py').exists() and str(p.resolve()) not in sys.path:\n",
        "        sys.path.append(str(p.resolve()))\n",
        "\n",
        "# 2. Detectar si catdog ya existe en el directorio actual o superior\n",
        "base_catdog = None\n",
        "for cand in [Path('catdog'), Path('../catdog'), Path('/content/catdog')]:\n",
        "    if (cand / 'train' / 'cats').exists() and len(os.listdir(cand / 'train' / 'cats')) > 0:\n",
        "        base_catdog = cand\n",
        "        break\n",
        "\n",
        "# Si no existe, extraer desde cats_dogs_light.zip\n",
        "if base_catdog is None:\n",
        "    zip_path = None\n",
        "    for zc in [Path('cats_dogs_light.zip'), Path('../cats_dogs_light.zip'), Path('/content/cats_dogs_light.zip')]:\n",
        "        if zc.exists():\n",
        "            zip_path = zc\n",
        "            break\n",
        "    if zip_path is not None:\n",
        "        print(f'Extrayendo dataset desde {zip_path}...')\n",
        "        temp_dir = 'temp_catdog_extract'\n",
        "        with zipfile.ZipFile(zip_path, 'r') as z:\n",
        "            z.extractall(temp_dir)\n",
        "        target_catdog = Path('catdog')\n",
        "        for split in ['train', 'test']:\n",
        "            os.makedirs(target_catdog / split / 'cats', exist_ok=True)\n",
        "            os.makedirs(target_catdog / split / 'dogs', exist_ok=True)\n",
        "            src_split = Path(temp_dir) / 'cats_dogs_light' / split\n",
        "            if src_split.exists():\n",
        "                for fname in os.listdir(src_split):\n",
        "                    s_file = src_split / fname\n",
        "                    if 'cat' in fname.lower():\n",
        "                        shutil.copy2(s_file, target_catdog / split / 'cats' / fname)\n",
        "                    elif 'dog' in fname.lower():\n",
        "                        shutil.copy2(s_file, target_catdog / split / 'dogs' / fname)\n",
        "        if os.path.exists(temp_dir):\n",
        "            shutil.rmtree(temp_dir)\n",
        "        base_catdog = target_catdog\n",
        "        print('Extracción completada con éxito.')\n",
        "    else:\n",
        "        try:\n",
        "            from datasets import load_dataset\n",
        "            from tqdm import tqdm\n",
        "            print('Descargando dataset microsoft/cats_vs_dogs desde HuggingFace...')\n",
        "            dataset = load_dataset('microsoft/cats_vs_dogs', split='train')\n",
        "            target_catdog = Path('catdog')\n",
        "            for split in ['train', 'test']:\n",
        "                os.makedirs(target_catdog / split / 'cats', exist_ok=True)\n",
        "                os.makedirs(target_catdog / split / 'dogs', exist_ok=True)\n",
        "            c_tr, d_tr, c_te, d_te = 0, 0, 0, 0\n",
        "            for item in tqdm(dataset, desc='Guardando imágenes'):\n",
        "                img = item['image'].convert('RGB')\n",
        "                lbl = item['labels']\n",
        "                if lbl == 0 and c_tr < 2000:\n",
        "                    img.save(target_catdog / f'train/cats/cat_{c_tr}.jpg')\n",
        "                    c_tr += 1\n",
        "                elif lbl == 1 and d_tr < 2000:\n",
        "                    img.save(target_catdog / f'train/dogs/dog_{d_tr}.jpg')\n",
        "                    d_tr += 1\n",
        "                elif lbl == 0 and c_te < 500:\n",
        "                    img.save(target_catdog / f'test/cats/cat_{c_te}.jpg')\n",
        "                    c_te += 1\n",
        "                elif lbl == 1 and d_te < 500:\n",
        "                    img.save(target_catdog / f'test/dogs/dog_{d_te}.jpg')\n",
        "                    d_te += 1\n",
        "                if c_tr == 2000 and d_tr == 2000 and c_te == 500 and d_te == 500:\n",
        "                    break\n",
        "            base_catdog = target_catdog\n",
        "        except Exception as e:\n",
        "            print('Aviso descarga HF:', e)\n",
        "\n",
        "# Si existe base_catdog en superior pero no en local, replicar\n",
        "if base_catdog is not None and not (Path('catdog/train/cats').exists() and len(os.listdir('catdog/train/cats')) > 0):\n",
        "    shutil.copytree(base_catdog, 'catdog', dirs_exist_ok=True)\n",
        "\n",
        "print('Ruta datos:', Path('catdog').resolve())\n",
        "print('Train Cats:', len(os.listdir('catdog/train/cats')), '| Dogs:', len(os.listdir('catdog/train/dogs')))\n",
        "print('Test Cats:', len(os.listdir('catdog/test/cats')), '| Dogs:', len(os.listdir('catdog/test/dogs')))\n"
    ]
    # Limpiar outputs viejos para que el usuario ejecute limpiamente
    nb["cells"][2]["outputs"] = []
    nb["cells"][2]["execution_count"] = None

    # Celda 4: Ejercicio 1.2 (Transformaciones y Carga)
    nb["cells"][4]["source"] = [
        "import torch\n",
        "import torchvision\n",
        "from torchvision import transforms\n",
        "from torchvision.datasets import ImageFolder\n",
        "from torch.utils.data.dataloader import DataLoader\n",
        "from torch.utils.data import random_split\n",
        "from sklearn.metrics import confusion_matrix, accuracy_score\n",
        "from pathlib import Path\n",
        "\n",
        "# Detección inteligente de directorios\n",
        "train_dir = 'catdog/train/'\n",
        "test_dir = 'catdog/test/'\n",
        "if not Path(train_dir).exists() and Path('../catdog/train').exists():\n",
        "    train_dir = '../catdog/train/'\n",
        "    test_dir = '../catdog/test/'\n",
        "\n",
        "# 1. Definir transformaciones\n",
        "train_transform = transforms.Compose([\n",
        "    transforms.Resize((64, 64)),\n",
        "    transforms.RandomHorizontalFlip(),\n",
        "    transforms.ToTensor()\n",
        "])\n",
        "\n",
        "test_transform = transforms.Compose([\n",
        "    transforms.Resize((64, 64)),\n",
        "    transforms.ToTensor()\n",
        "])\n",
        "\n",
        "# 2. Cargar los datasets con ImageFolder\n",
        "train_set = ImageFolder(train_dir, transform=train_transform)\n",
        "test_set = ImageFolder(test_dir, transform=test_transform)\n",
        "\n",
        "# Imprimir clases e información\n",
        "if train_set is not None:\n",
        "    img, label = train_set[0]\n",
        "    print('Tamaño de imagen:', img.shape)\n",
        "    print('Clases:', train_set.classes)\n",
        "    print('Total entrenamiento:', len(train_set))\n",
        "    print('Total prueba:', len(test_set))\n"
    ]
    nb["cells"][4]["outputs"] = []
    nb["cells"][4]["execution_count"] = None

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Actualizado: {filepath}")

# Aplicar a ambos notebooks
update_nb_catsdogs("colab/01_CatsDogs_CNN.ipynb")
update_nb_catsdogs("Ejercicios_8.1_CNN_PyTorch_CatsDogs.ipynb")
