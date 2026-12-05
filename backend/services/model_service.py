import os

import torch

from backend.core.inference import load_models


def get_models(config):
    return load_models(
        config["C3D_WEIGHTS_PATH"],
        config["DETECTOR_WEIGHTS_PATH"],
    )


def get_model_status(config):
    c3d_exists = os.path.isfile(config["C3D_WEIGHTS_PATH"])
    detector_exists = os.path.isfile(config["DETECTOR_WEIGHTS_PATH"])
    loaded = load_models.cache_info().currsize > 0
    cuda_available = torch.cuda.is_available()
    return {
        "ready": c3d_exists and detector_exists,
        "loaded": loaded,
        "device": "cuda" if cuda_available else "cpu",
        "cuda_available": cuda_available,
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU",
        "weights": {
            "c3d": c3d_exists,
            "anomaly_detector": detector_exists,
        },
    }
