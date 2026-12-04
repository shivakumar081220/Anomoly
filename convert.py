import torch
import pickle
from network.c3d import C3D

# 1. Load your C3D model (repo version)
model = C3D(pretrained=False)

# 2. Load downloaded pretrained weights
state = torch.load("c3d-pretrained.pth", map_location="cpu")

# Some checkpoints wrap weights
if "state_dict" in state:
    state = state["state_dict"]

# 3. Load weights NON-STRICTLY (THIS IS THE KEY)
missing, unexpected = model.load_state_dict(state, strict=False)

print("Missing keys (ignored):", missing)
print("Unexpected keys (ignored):", unexpected)

# 4. Save as pickle (what your repo expects)
with open("c3d.pickle", "wb") as f:
    pickle.dump(model.state_dict(), f)

print("✅ c3d.pickle created successfully")
