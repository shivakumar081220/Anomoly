import itertools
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

        # ---- LOAD WITH PICKLE (IMPORTANT FIX) ----
        with open(self.pretrained, "rb") as f:
            pretrained_dict = pickle.load(f)

        model_dict = self.state_dict()

        loaded, skipped = 0, 0
        for k, v in pretrained_dict.items():
            if k in model_dict and model_dict[k].shape == v.shape:
                model_dict[k] = v
                loaded += 1
            else:
                skipped += 1

        self.load_state_dict(model_dict, strict=False)

        print(f"✅ C3D pretrained weights loaded: {loaded}")
        print(f"ℹ️ Skipped keys: {skipped}")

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
