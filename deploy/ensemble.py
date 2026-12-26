import glob
import os

import torch
import torch.nn as nn
import timm
from PIL import Image
from timm.data import resolve_data_config
from torchvision import transforms

CTP_NAME = "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath"
DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "working", "Models", "v1.1_CTransPath_val15")
DEFAULT_THRESHOLD = 0.5


class ConvStem(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=768, norm_layer=None, **kwargs):
        super().__init__()
        assert patch_size == 4 and embed_dim % 8 == 0
        img_size = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
        self.img_size, self.patch_size = img_size, (patch_size, patch_size)
        self.grid_size = (img_size[0] // patch_size, img_size[1] // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        stem, i, o = [], in_chans, embed_dim // 8
        for _ in range(2):
            stem += [nn.Conv2d(i, o, kernel_size=3, stride=2, padding=1, bias=False),
                     nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
            i, o = o, o * 2
        stem.append(nn.Conv2d(i, embed_dim, kernel_size=1))
        self.proj = nn.Sequential(*stem)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        return self.norm(self.proj(x).permute(0, 2, 3, 1))


def build_ctranspath(weights_path, device):
    model = timm.create_model(CTP_NAME, pretrained=False, num_classes=1, embed_layer=ConvStem)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def tta_probs(model, x):
    return (torch.sigmoid(model(x))
            + torch.sigmoid(model(torch.flip(x, dims=[3])))
            + torch.sigmoid(model(torch.flip(x, dims=[2])))
            + torch.sigmoid(model(torch.rot90(x, k=1, dims=[2, 3])))) / 4.0


class Ensemble:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR, threshold=DEFAULT_THRESHOLD, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.paths = sorted(glob.glob(os.path.join(model_dir, "*_fold*_S2_auc.pth")))
        if len(self.paths) != 5:
            raise FileNotFoundError(f"expected 5 fold models in {model_dir}, found {len(self.paths)}")
        self.models = [build_ctranspath(p, self.device) for p in self.paths]
        cfg = resolve_data_config({}, model=self.models[0])
        self.transform = transforms.Compose([
            transforms.Resize(cfg["input_size"][1:]),
            transforms.ToTensor(),
            transforms.Normalize(cfg["mean"], cfg["std"]),
        ])
        self.threshold = threshold

    @torch.no_grad()
    def predict_tensor(self, x):
        x = x.to(self.device)
        with torch.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
            return torch.stack([tta_probs(m, x).float().view(-1) for m in self.models]).cpu()

    def predict_image(self, img):
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        x = self.transform(img.convert("RGB")).unsqueeze(0)
        per_model = self.predict_tensor(x)[:, 0].tolist()
        prob = sum(per_model) / len(per_model)
        return {
            "prob_malignant": prob,
            "label": "malignant" if prob >= self.threshold else "benign",
            "threshold": self.threshold,
            "per_model": per_model,
        }


if __name__ == "__main__":
    import sys
    ens = Ensemble()
    for path in sys.argv[1:]:
        r = ens.predict_image(path)
        folds = ", ".join(f"{p:.3f}" for p in r["per_model"])
        print(f"{os.path.basename(path)}: {r['label']} (p={r['prob_malignant']:.3f}) | folds: {folds}")
