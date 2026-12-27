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
    15: "II-3",
    16: "II-7",
    17: "II-4",
    23: "I-11",
    26: "I-20",
    27: "I-14",
    28: "I-15",
    29: "I-16",
    31: "I-18",
    33: "II-45.1",
    34: "II-45.2",
    38: "II-47",
}

OOD_CLASSES = {
    "I-3": "Steep descent",
    "I-4": "Steep ascent",
    "I-9": "Dip",
    "I-10": "Speed bump",
    "I-13": "Falling rocks left",
    "I-13.1": "Falling rocks right",
    "I-17": "Cattle",
    "I-29": "Merging from left",
    "I-29.1": "Merging from right",
    "I-30": "Roundabout ahead",
    "I-34": "Loose gravel",
    "I-36": "Level crossing with barrier",
    "I-37": "Level crossing without barrier",
    "I-38": "Railway cross",
    "I-39-1": "Level crossing marker (1 stripe)",
    "I-39-2": "Level crossing marker (2 stripes)",
    "I-39-3": "Level crossing marker (3 stripes)",
    "II-6": "No buses",
    "II-8": "No water pollutants",
    "II-10.1": "No trailers",
    "II-14": "No bicycles",
    "II-17": "No pedestrians",
    "II-18": "No motor vehicles",
    "II-19-4": "No tractors, bicycles, pedestrians",
    "II-21": "Maximum height",
    "II-22": "Maximum weight",
    "II-23": "Maximum axle load",
    "II-26": "No left turn",
    "II-26.1": "No right turn",
    "II-30-10": "Speed limit (10km/h)",
    "II-30-40": "Speed limit (40km/h)",
    "II-32": "Customs",
    "II-33": "Give way to oncoming traffic",
    "II-34": "No stopping",
    "II-35": "No parking",
    "II-39": "Snow chains required",
    "II-40": "Bicycle path",
    "II-41": "Pedestrian path",
    "II-42": "Bicycle | pedestrian path",
    "II-42.1": "Pedestrian | bicycle path",
    "II-43": "Shared path",
    "II-46.2": "Turn left or right",
}

GTSRB_KAGGLE = "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
DFG_URLS = {
    "DFG-tsd-annot-json.zip": "https://data.vicos.si/skokec/villard/DFG-tsd-annot-json.zip",
    "DFG-tsd-category-info.tar.bz2": "https://data.vicos.si/skokec/villard/DFG-tsd-category-info.tar.bz2",
    "JPEGImages.tar.bz2": "https://data.vicos.si/skokec/villard/JPEGImages.tar.bz2",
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
