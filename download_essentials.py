import tarfile
import urllib.request
import zipfile

import kagglehub
from huggingface_hub import hf_hub_download

import consts as C


def gtsrb():
    if (C.GTSRB_DIR / "Test.csv").exists():
        return
    kagglehub.dataset_download(C.GTSRB_KAGGLE, output_dir=str(C.GTSRB_DIR))


def dfg():
    C.DFG_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in C.DFG_URLS.items():
        archive = C.DFG_DIR / name
        done = C.DFG_DIR / f".{name}.done"
        if done.exists():
            continue
        if not archive.exists():
            print("downloading", url)
            part = archive.with_suffix(".part")
            urllib.request.urlretrieve(url, part)
            part.rename(archive)
        print("extracting", name)
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(C.DFG_DIR)
        else:
            with tarfile.open(archive) as t:
                t.extractall(C.DFG_DIR, filter="data")
        done.touch()
        archive.unlink()


def models():
    for spec in C.MODELS.values():
        for file in spec.values():
            hf_hub_download(C.HF_REPO, file, local_dir=C.MODELS_DIR)


if __name__ == "__main__":
    gtsrb()
    dfg()
    models()
