from pathlib import Path
import torch
from transformers import PixtralVisionModel, PixtralImageProcessor
from argparse import ArgumentParser
import glob
from PIL import Image
from tqdm import tqdm
import numpy as np
from einops import rearrange
import os

@torch.no_grad()
def main():
    parser = ArgumentParser(
        prog="Feature Extractor",
        description="Extract Pixtral features from a given directory"
    )

    parser.add_argument('img_directory')
    parser.add_argument('out_directory')
    parser.add_argument('mode')

    args = parser.parse_args()

    import transformers
    if int(transformers.__version__.split(".")[0]) >= 5:
        print(f"WARNING: transformers {transformers.__version__}: features will differ slightly from the release (use 4.57.3)")

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")

    allowed_modes = ["mean", "all"]
    if args.mode.lower() not in allowed_modes:
        raise ValueError(f"Unrecognized mode: {args.mode}. Allowed modes are: {', '.join(allowed_modes)}")

    processor = PixtralImageProcessor.from_pretrained("mistral-community/pixtral-12b")
    pixtral = PixtralVisionModel.from_pretrained("Prarabdha/pixtral-12b-vision-model").to(device=device, dtype=torch.float32)


    pattern = f"{args.img_directory}/*/*.png"
    for path in tqdm(glob.glob(pattern, recursive=True)):
        img_id = os.path.splitext(os.path.basename(path))[0]
        directory = path.split("/")[-2]
        out_path = f"{args.out_directory}/{directory}/{img_id}"
        Path(f"{args.out_directory}/{directory}").mkdir(parents=True, exist_ok=True)

        img = Image.open(path).convert('RGB')
        img_tensor = torch.tensor(np.array([img]))
        img_tensor = rearrange(img_tensor, "b h w c -> b c h w")
        transformed = processor(images=img_tensor, return_tensors="pt")["pixel_values"].to(device=device, dtype=torch.float32)
        features = pixtral(pixel_values=transformed).last_hidden_state.cpu()
        if args.mode == "mean":
            aggregate_features = features.mean(dim=1)
        elif args.mode == "all":
            aggregate_features = features
        np.save(out_path, aggregate_features[0].numpy())

if __name__ == "__main__":
    main()
 