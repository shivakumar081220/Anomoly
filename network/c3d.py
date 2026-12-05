import itertools
import os
import torch
import torch.nn as nn


class C3D(nn.Module):
    """
    C3D network (feature extractor)
    Output: 4096-dim feature vector
    """

    def __init__(self, pretrained=None):
        super().__init__()

        self.pretrained = pretrained

        # ----------- CONV BLOCKS -----------
        self.conv1 = nn.Conv3d(3, 64, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.conv2 = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.conv3a = nn.Conv3d(128, 256, kernel_size=3, padding=1)
        self.conv3b = nn.Conv3d(256, 256, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.conv4a = nn.Conv3d(256, 512, kernel_size=3, padding=1)
        self.conv4b = nn.Conv3d(512, 512, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.conv5a = nn.Conv3d(512, 512, kernel_size=3, padding=1)
        self.conv5b = nn.Conv3d(512, 512, kernel_size=3, padding=1)
        self.pool5 = nn.MaxPool3d(kernel_size=2, stride=2, padding=(0, 1, 1))

        # ----------- FC -----------
        self.fc6 = nn.Linear(8192, 4096)

        self.relu = nn.ReLU(inplace=True)

        self._init_weights()

        if pretrained is not None:
            self._load_pretrained_weights()

    # -------------------------------------
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool1(x)

        x = self.relu(self.conv2(x))
        x = self.pool2(x)

        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        x = self.pool3(x)

        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))
        x = self.pool4(x)

        x = self.relu(self.conv5a(x))
        x = self.relu(self.conv5b(x))
        x = self.pool5(x)

        x = x.view(x.size(0), -1)
        x = self.relu(self.fc6(x))

        return x

    # -------------------------------------
    def _load_pretrained_weights(self):
        """
        Load pretrained C3D weights from a pickle file (pickle.dump format)
        Compatible with Python 3.10 + PyTorch 2.x
        """

        import pickle

        if not isinstance(self.pretrained, (str, bytes, os.PathLike)):
            raise TypeError("C3D pretrained weights must be a filesystem path")
        with open(self.pretrained, "rb") as f:
            pretrained_dict = pickle.load(f)
        if not isinstance(pretrained_dict, dict):
            raise ValueError("C3D weights must contain a state dictionary")

        model_dict = self.state_dict()

        loaded_keys = set()
        skipped = 0
        for k, v in pretrained_dict.items():
            if k in model_dict and model_dict[k].shape == v.shape:
                model_dict[k] = v
                loaded_keys.add(k)
            else:
                skipped += 1

        required_keys = ("conv1.weight", "fc6.weight", "fc6.bias")
        missing_required = [key for key in required_keys if key not in pretrained_dict]
        if missing_required:
            raise ValueError(
                "C3D weights are missing required tensors: {}".format(
                    ", ".join(missing_required)
                )
            )
        if any(model_dict[key].shape != pretrained_dict[key].shape for key in required_keys):
            raise ValueError("C3D pretrained weights do not match this model architecture")
        missing_model_keys = sorted(set(model_dict) - loaded_keys)
        if missing_model_keys:
            raise ValueError(
                "C3D weights are missing compatible tensors: {}".format(
                    ", ".join(missing_model_keys)
                )
            )

        self.load_state_dict(model_dict, strict=False)

        print("C3D pretrained weights loaded: {}".format(len(loaded_keys)))
        print("Skipped incompatible keys: {}".format(skipped))

    # -------------------------------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


# -----------------------------------------
if __name__ == "__main__":
    x = torch.randn(1, 3, 16, 112, 112)
    model = C3D(pretrained=None)
    y = model(x)
    print("Output shape:", y.shape)
