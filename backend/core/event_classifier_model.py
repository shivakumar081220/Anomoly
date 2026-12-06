"""Model and preprocessing shared by event-classifier training and inference."""


def build_mc3_model(num_classes):
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("An event classifier requires at least two classes")

    import torch.nn as nn
    from torchvision.models.video import mc3_18

    model = mc3_18(weights=None, progress=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def get_mc3_transform(resolution=112):
    if isinstance(resolution, bool) or not isinstance(resolution, int):
        raise ValueError("Video resolution must be an integer")
    if resolution < 32 or resolution > 512:
        raise ValueError("Video resolution must be between 32 and 512 pixels")

    from torchvision.models.video import MC3_18_Weights

    resize_size = (
        max(resolution, round(resolution * 128 / 112)),
        max(resolution, round(resolution * 171 / 112)),
    )
    return MC3_18_Weights.KINETICS400_V1.transforms(
        crop_size=(resolution, resolution),
        resize_size=resize_size,
    )
