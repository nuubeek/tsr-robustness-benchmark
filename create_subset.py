import json
import shutil

import pandas as pd
from PIL import Image

import consts as C


def gtsrb(out, folders):
    df = pd.read_csv(C.GTSRB_DIR / "Test.csv")
    for r in df[df["ClassId"].astype(str).isin(folders.values())].itertuples():
        shutil.copy(C.GTSRB_DIR / r.Path, out / str(r.ClassId))


def dfg(out, folders):
    d = json.loads((C.DFG_DIR / "test.json").read_text())
    files = {i["id"]: i["file_name"] for i in d["images"]}
    names = {c["id"]: c["name"] for c in d["categories"]}
    for a in d["annotations"]:
        folder = folders.get(names[a["category_id"]])
        if folder is None or a["ignore"]:
            continue
        x, y, w, h = a["bbox"]
        mx, my = max(5, round(0.1 * w)), max(5, round(0.1 * h))
        with Image.open(C.DFG_DIR / "JPEGImages" / files[a["image_id"]]) as frame:
            box = (
                max(0, x - mx),
                max(0, y - my),
                min(frame.width, x + w + mx),
                min(frame.height, y + h + my),
            )
            frame.convert("RGB").crop(box).save(out / folder / f"{a['id']}.png")


if __name__ == "__main__":
    safety = {name: str(cid) for cid, name in C.SAFETY_CLASSES.items()}
    ood = {name: name for name in C.OOD_CLASSES}
    signs = {str(cid): sign for cid, sign in enumerate(C.GTSRB_NAMES)} | C.OOD_CLASSES
    for name, create, folders in [
        ("gtsrb", gtsrb, safety),
        ("dfg", dfg, safety),
        ("dfg_ood", dfg, ood),
    ]:
        out = C.SUBSET_DIR / name
        if out.exists():
            shutil.rmtree(out)
        for folder in folders.values():
            (out / folder).mkdir(parents=True)
        create(out, folders)
        for folder in folders.values():
            n = len(list((out / folder).iterdir()))
            assert n, f"no {name} images for class {folder}"
            print(f"{name:<8}{folder:>8}  {signs[folder]:<35}{n:>4}")
