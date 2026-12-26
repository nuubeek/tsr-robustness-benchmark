import json
import shutil

import pandas as pd
from PIL import Image

import consts as C


def gtsrb(out):
    df = pd.read_csv(C.GTSRB_DIR / "Test.csv")
    for r in df[df["ClassId"].isin(C.SAFETY_CLASSES)].itertuples():
        shutil.copy(C.GTSRB_DIR / r.Path, out / str(r.ClassId))


def dfg(out):
    d = json.loads((C.DFG_DIR / "test.json").read_text())
    files = {i["id"]: i["file_name"] for i in d["images"]}
    names = {c["id"]: c["name"] for c in d["categories"]}
    class_ids = {name: cid for cid, name in C.SAFETY_CLASSES.items()}
    for a in d["annotations"]:
        cid = class_ids.get(names[a["category_id"]])
        if cid is None or a["ignore"]:
            continue
        x, y, w, h = a["bbox"]
        # DFG boxes are tight; GTSRB images keep a border of 10% (at least 5 px) around the sign
        mx, my = max(5, round(0.1 * w)), max(5, round(0.1 * h))
        with Image.open(C.DFG_DIR / "JPEGImages" / files[a["image_id"]]) as frame:
            box = (max(0, x - mx), max(0, y - my), min(frame.width, x + w + mx), min(frame.height, y + h + my))
            frame.convert("RGB").crop(box).save(out / str(cid) / f"{a['id']}.png")


if __name__ == "__main__":
    for name, create in {"gtsrb": gtsrb, "dfg": dfg}.items():
        out = C.SUBSET_DIR / name
        if out.exists():  # drop images left over from a previous class selection
            shutil.rmtree(out)
        for cid in C.SAFETY_CLASSES:
            (out / str(cid)).mkdir(parents=True)
        create(out)
        for cid in C.SAFETY_CLASSES:
            n = len(list((out / str(cid)).iterdir()))
            assert n, f"no {name} images for class {cid}"
            print(f"{name:<6}{cid:>3}  {C.GTSRB_NAMES[cid]:<22}{n:>4}")
