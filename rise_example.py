"""Minimal RISE example: which image regions do Pixtral features depend on?

    python rise_example.py               # built-in test line (right half blurred)
    python rise_example.py my_image.png  # any image of your own

-> writes rise_example.png (own images: rise_results/<folder>_<name>.png) next to this file.

No labels, no classifier. We compare the two feature-extraction methods:
  method 1 "mean": one vector per image (the average over all 16x16 patches)
  method 2 "all" : one vector per patch

RISE (Petsiuk et al., 2018, https://arxiv.org/abs/1806.07421) needs one number per image.
Here that number is "how similar are the features of the masked image to the features of
the original image?" RISE hides random regions thousands of times, and a region is
important if hiding it changes the features a lot (i.e. keeping it keeps the similarity high).
"""
import math
import os
import sys

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from transformers import PixtralImageProcessor, PixtralVisionModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
rng = np.random.default_rng(0)
torch.manual_seed(0)

# ----------------------------------------------------------------------------- 1. image
if len(sys.argv) > 1:
    image = Image.open(sys.argv[1]).convert("RGB")
else:                                       # test line: sharp left half, blurred right half
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 34)
    except OSError:
        font = ImageFont.load_default(size=34)
    image = Image.new("RGB", (512, 64), "white")
    ImageDraw.Draw(image).text((10, 12), "the old letters rest in the archive", fill="black", font=font)
    image.paste(image.crop((256, 0, 512, 64)).filter(ImageFilter.GaussianBlur(3)), (256, 0))

# ----------------------------------------------------------------------------- 2. features
processor = PixtralImageProcessor.from_pretrained("mistral-community/pixtral-12b")
model = PixtralVisionModel.from_pretrained("Prarabdha/pixtral-12b-vision-model").to(device=device, dtype=torch.float32).eval()


def preprocess(img):
    """PIL -> normalized pixel_values (1, 3, H, W), exactly as in feature_extraction.py."""
    t = torch.tensor(np.array([img.convert("RGB")])).permute(0, 3, 1, 2)
    return processor(images=t, return_tensors="pt")["pixel_values"].to(device=device, dtype=torch.float32)


@torch.no_grad()
def tokens(pv):
    """(B, 3, H, W) same-size images -> patch tokens (B, P, D).
    Pixtral packs a batch into one sequence (1, B*P, D), so we just un-pack it."""
    out = model(pixel_values=pv).last_hidden_state
    return out.view(pv.shape[0], -1, out.shape[-1])


def features_mean(pv):          # method 1: one vector per image          (B, D)
    return tokens(pv).mean(1)


def features_all(pv):           # method 2: one vector per patch token    (B, P, D)
    return tokens(pv)


pv = preprocess(image)
ref_mean = features_mean(pv)    # features of the ORIGINAL image
ref_all = features_all(pv)


def score_mean(batch):
    """Method 1: cosine similarity between the masked and original image vector.        (B,)"""
    return F.cosine_similarity(features_mean(batch), ref_mean, dim=-1).cpu()


def score_all(batch):
    """Method 2: cosine similarity patch by patch, averaged over patches.               (B,)"""
    return F.cosine_similarity(features_all(batch), ref_all, dim=-1).mean(1).cpu()


# ----------------------------------------------------------------------------- 3. RISE
def generate_masks(n, grid, p, H, W):
    """n smooth random masks (n, 1, H, W): random binary grid -> bilinear upsample -> random shift."""
    gh, gw = grid
    ch, cw = math.ceil(H / gh), math.ceil(W / gw)
    cells = (torch.rand(n, 1, gh, gw) < p).float()
    up = F.interpolate(cells, size=((gh + 1) * ch, (gw + 1) * cw), mode="bilinear", align_corners=False)
    dy, dx = rng.integers(0, ch, n), rng.integers(0, cw, n)
    return torch.stack([up[i, :, dy[i]:dy[i] + H, dx[i]:dx[i] + W] for i in range(n)])


@torch.no_grad()
def rise(score_fn, pv, baseline, n_masks=1000, grid=(2, 16), p=0.5, batch=16):
    """saliency = sum_i (s_i - mean s) * M_i / (N * p).
    Subtracting the mean score (centering) only shifts the map. High values = keeping this
    region keeps the features close to the original, i.e. the features depend on it."""
    H, W = pv.shape[-2:]
    masks, scores = [], []
    for start in range(0, n_masks, batch):
        m = generate_masks(min(batch, n_masks - start), grid, p, H, W).to(device)
        scores.append(score_fn(pv * m + baseline * (1 - m)).float())
        masks.append(m[:, 0].cpu())
    masks, scores = torch.cat(masks), torch.cat(scores)
    return torch.einsum("n,nhw->hw", scores - scores.mean(), masks) / (len(scores) * p)


# Hidden pixels are replaced by a BLURRED copy of the image: hiding a region removes its
# fine detail (stroke shapes) but keeps the layout and the amount of ink.
baseline = preprocess(image.filter(ImageFilter.GaussianBlur(4)))

H, W = pv.shape[-2:]
cell = max(32, max(H, W) // 16)                         # mask cell size in pixels
grid = (math.ceil(H / cell), math.ceil(W / cell))
batch = max(1, 2048 // ref_all.shape[1])                # Pixtral's batching costs batch^2 memory
print(f"image {W}x{H} px, {ref_all.shape[1]} patches, RISE grid {grid}, batch {batch}")
print(f"similarity of the fully blurred image   method 1: {score_mean(baseline)[0]:.3f}"
      f"   method 2: {score_all(baseline)[0]:.3f}")

print("running RISE ...")
sal_mean = rise(score_mean, pv, baseline, grid=grid, batch=batch).numpy()
sal_all = rise(score_all, pv, baseline, grid=grid, batch=batch).numpy()

if len(sys.argv) == 1:                                  # sanity check for the built-in test line
    for name, s in [("method 1", sal_mean), ("method 2", sal_all)]:
        print(f"{name}: mean saliency  sharp half {s[:, :W // 2].mean():+.4f}   blurred half {s[:, W // 2:].mean():+.4f}")

# ----------------------------------------------------------------------------- 4. figure
rgb = np.array(image.resize((W, H)))                    # same size as the model input
panels = [("input", None),
          ("RISE, method 1 (mean: one vector per image)", sal_mean),
          ("RISE, method 2 (all: one vector per patch)", sal_all)]
fig, axes = plt.subplots(len(panels), 1, figsize=(9, len(panels) * (9 * H / W + 0.5)))
for ax, (title, sal) in zip(axes, panels):
    ax.imshow(rgb)
    if sal is not None:                                 # colours scaled per map: compare shapes, not values
        fig.colorbar(ax.imshow(sal, cmap="jet", alpha=0.5), ax=ax, fraction=0.02, pad=0.01)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
fig.tight_layout()
here = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1:                                   # own image -> rise_results/<folder>_<name>.png
    src = os.path.abspath(sys.argv[1])
    os.makedirs(os.path.join(here, "rise_results"), exist_ok=True)
    name = f"{os.path.basename(os.path.dirname(src))}_{os.path.splitext(os.path.basename(src))[0]}.png"
    path = os.path.join(here, "rise_results", name)
else:
    path = os.path.join(here, "rise_example.png")
fig.savefig(path, dpi=130)
print(f"saved {path}")
