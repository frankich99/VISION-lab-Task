import os
import zipfile
import tarfile
import shutil
from pathlib import Path

def setup_data():
    base_dir = Path(".")
    
    # 1. Setup eyenose
    if not (base_dir / "eyenose" / "train").exists():
        print("Extracting eyenose.zip...")
        with zipfile.ZipFile("eyenose.zip", "r") as z:
            z.extractall(".")
        print("eyenose extracted successfully.")
    else:
        print("eyenose directory already exists.")

    # 2. Setup catdog from cats_dogs_light.zip if catdog doesn't exist
    catdog_dir = base_dir / "catdog"
    if not (catdog_dir / "train" / "cats").exists():
        print("Setting up catdog from cats_dogs_light.zip...")
        temp_dir = base_dir / "temp_catdog"
        with zipfile.ZipFile("cats_dogs_light.zip", "r") as z:
            z.extractall(temp_dir)
        
        for split in ["train", "test"]:
            (catdog_dir / split / "cats").mkdir(parents=True, exist_ok=True)
            (catdog_dir / split / "dogs").mkdir(parents=True, exist_ok=True)
            
            src_split = temp_dir / "cats_dogs_light" / split
            if src_split.exists():
                for f in src_split.glob("*.jpg"):
                    if "cat" in f.name.lower():
                        shutil.copy2(f, catdog_dir / split / "cats" / f.name)
                    elif "dog" in f.name.lower():
                        shutil.copy2(f, catdog_dir / split / "dogs" / f.name)
                        
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        print("catdog directory configured successfully.")
    else:
        print("catdog directory already exists.")

    # 3. Setup cifar-10 in cs231n/datasets
    cifar_target_dir = base_dir / "cs231n" / "datasets"
    cifar_target_dir.mkdir(parents=True, exist_ok=True)
    cifar_extracted = cifar_target_dir / "cifar-10-batches-py"
    if not cifar_extracted.exists():
        print("Extracting cifar-10-python.tar.gz into cs231n/datasets...")
        with tarfile.open("cifar-10-python.tar.gz", "r:gz") as t:
            t.extractall(cifar_target_dir)
        # Also copy tar.gz there so torchvision doesn't re-download
        shutil.copy2("cifar-10-python.tar.gz", cifar_target_dir / "cifar-10-python.tar.gz")
        print("cifar-10 extracted successfully.")
    else:
        print("cifar-10 already exists in cs231n/datasets.")

if __name__ == "__main__":
    setup_data()
