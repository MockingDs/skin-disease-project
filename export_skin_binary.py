import torch
import torch.nn as nn
from torchvision import models

# 🔥 IMPORTANT (same as training)
torch.backends.mkldnn.enabled = False

# =========================
# MODEL DEFINITION (same)
# =========================
class SkinBinaryModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.DEFAULT
        )

        for p in self.model.parameters():
            p.requires_grad = False

        for layer in self.model.features[-3:]:
            for p in layer.parameters():
                p.requires_grad = True

        self.model.classifier[1] = nn.Linear(self.model.last_channel, 2)

    def forward(self, x):
        return self.model(x)


# =========================
# LOAD MODEL
# =========================
device = torch.device("cpu")  # export on CPU

model = SkinBinaryModel().to(device)

# 🔥 Load trained weights
model.load_state_dict(torch.load("skin_binary_best.pth", map_location=device))
model.eval()

# =========================
# CONVERT TO TORCHSCRIPT
# =========================

example_input = torch.randn(1, 3, 224, 224)

traced_model = torch.jit.trace(model, example_input)

# Save
traced_model.save("skin_binary.pt")
# For mobile deployment, we can also save in a format optimized for the Lite Interpreter
traced_model._save_for_lite_interpreter("skin_binary.ptl")

print("✅ Model exported as skin_binary.ptl")