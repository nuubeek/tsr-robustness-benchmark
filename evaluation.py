import json

import matplotlib.pyplot as plt
import timm
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torchvision import transforms

import consts as C

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(key):
    meta = json.loads((C.MODELS_DIR / C.MODELS[key]["meta"]).read_text())
    model = timm.create_model(meta["timm_name"], num_classes=C.NUM_CLASSES)
    model.load_state_dict(
        torch.load(
            C.MODELS_DIR / C.MODELS[key]["ckpt"], map_location="cpu", weights_only=True
        )
    )
    transform = transforms.Compose(
        [
            transforms.Resize(
                (meta["resize"], meta["resize"]), transforms.InterpolationMode.BICUBIC
            ),
            transforms.CenterCrop(meta["crop"]),
            transforms.ToTensor(),
            transforms.Normalize(
                model.pretrained_cfg["mean"], model.pretrained_cfg["std"]
            ),
        ]
    )
    return model.eval().to(DEVICE), transform


@torch.inference_mode()
def predict_logits(key, paths):
    model, transform = load_model(key)
    logits = []
    for start in range(0, len(paths), C.BATCH_SIZE):
        batch_paths = paths[start : start + C.BATCH_SIZE]
        batch = torch.stack(
            [transform(Image.open(path).convert("RGB")) for path in batch_paths]
        )
        logits.append(model(batch.to(DEVICE)).cpu())
    return torch.cat(logits)


def predict(key, paths):
    return predict_logits(key, paths).argmax(1).tolist()


def metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred) * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100,
        "errors": int((y_true != y_pred).sum()),
        "n": len(y_true),
    }


def show_images(paths, titles, heading, ncols=6):
    nrows = -(-len(paths) // ncols)
    _, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 2.4, nrows * 2.6), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, path, title in zip(axes.flat, paths, titles):
        ax.imshow(Image.open(path).convert("RGB"))
        ax.set_title(title, fontsize=8)
    plt.suptitle(heading, fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    plt.show()


def show_mistakes(paths, y_true, y_pred, model):
    wrong = sorted(
        (true_class, predicted_class, path)
        for path, true_class, predicted_class in zip(paths, y_true, y_pred)
        if true_class != predicted_class
    )
    show_images(
        [path for _, _, path in wrong],
        [
            f"true: {C.GTSRB_NAMES[true_class]}\n{model}: {C.GTSRB_NAMES[predicted_class]}"
            for true_class, predicted_class, _ in wrong
        ],
        f"{model}: {len(wrong)} mistakes",
    )
