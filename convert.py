"""Convert a C3D PyTorch state dictionary to the pickle format used by C3D."""

import argparse
import os
import pickle

import torch

from network.c3d import C3D


def convert_weights(input_path, output_path):
    if os.path.exists(output_path):
        raise FileExistsError("Refusing to overwrite existing weights: {}".format(output_path))
    if not os.path.isfile(input_path):
        raise FileNotFoundError("Pretrained checkpoint not found: {}".format(input_path))

    try:
        state = torch.load(input_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(input_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a state dictionary")

    model = C3D(pretrained=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise ValueError(
            "Checkpoint is missing C3D tensors: {}".format(", ".join(missing))
        )

    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "xb") as converted_file:
        pickle.dump(model.state_dict(), converted_file, protocol=pickle.HIGHEST_PROTOCOL)

    print("Converted C3D weights saved to: {}".format(output_path))
    if unexpected:
        print("Ignored non-C3D checkpoint keys: {}".format(", ".join(unexpected)))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert C3D pretrained weights")
    parser.add_argument("--input", default="c3d-pretrained.pth", help="Source checkpoint")
    parser.add_argument(
        "--output",
        default="c3d-converted.pickle",
        help="New output pickle; existing files are never overwritten",
    )
    arguments = parser.parse_args(argv)
    convert_weights(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
