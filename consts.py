from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
GTSRB_DIR = DATA_DIR / "gtsrb"
DFG_DIR = DATA_DIR / "dfg"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SUBSET_DIR = ROOT / "subset"

SEED = 42
BATCH_SIZE = 64
NUM_WORKERS = 0
NUM_CLASSES = 43
GTSRB_NAMES = [
    "Speed limit (20km/h)",
    "Speed limit (30km/h)",
    "Speed limit (50km/h)",
    "Speed limit (60km/h)",
    "Speed limit (70km/h)",
    "Speed limit (80km/h)",
    "End of speed limit (80km/h)",
    "Speed limit (100km/h)",
    "Speed limit (120km/h)",
    "No passing",
    "No passing veh over 3.5 tons",
    "Right-of-way at intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Veh > 3.5 tons prohibited",
    "No entry",
    "General caution",
    "Dangerous curve left",
    "Dangerous curve right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End speed + passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End no passing veh > 3.5 tons",
]

SAFETY_CLASSES = {
    1: "II-30-30",
    2: "II-30-50",
    3: "II-30-60",
    4: "II-30-70",
    9: "II-28",
    12: "III-3",
    13: "II-1",
    14: "II-2",
    17: "II-4",
    28: "I-15",
    38: "II-47",
}

GTSRB_KAGGLE = "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
DFG_URLS = {
    "DFG-tsd-annot-json.zip": "https://data.vicos.si/skokec/villard/DFG-tsd-annot-json.zip",
    "DFG-tsd-category-info.tar.bz2": "https://data.vicos.si/skokec/villard/DFG-tsd-category-info.tar.bz2",
    "JPEGImages.tar.bz2": "https://data.vicos.si/skokec/villard/JPEGImages.tar.bz2",  # ~7.5 GB
}
HF_REPO = "Shijunqiang/TrafficSignClassification"
MODELS = {
    "convnext": {
        "ckpt": "model_v1.1_convnext_gtsrb/model_v1.1_convnext_gtsrb.pth",
        "meta": "model_v1.1_convnext_gtsrb/model_v1.1_convnext_stage1_meta.json",
    },
    "eva02": {
        "ckpt": "model_v3.1_eva02_gtsrb/model_v3.1_eva02_gtsrb.pth",
        "meta": "model_v3.1_eva02_gtsrb/model_v3.1_eva02_stage1_meta.json",
    },
}
