import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from plantcv import plantcv as pcv

from train import ConvClassifier

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tiff", ".JPG", ".JPEG", ".PNG",
}


def segment_leaf(image: Image.Image) -> Image.Image:
    """'Transformed image' shown next to the original: isolates the
    leaf from its background and replaces the background with white."""
    hsv = image.convert("HSV")
    _, saturation, _ = hsv.split()
    sat_array = np.array(saturation)

    # pcv.threshold.otsu directly returns a 2D binary mask (0s and 255s)
    # object_type="light" assumes the leaf is brighter
    # in saturation than background
    leaf_mask_255 = pcv.threshold.otsu(gray_img=sat_array, object_type="light")

    leaf_mask = leaf_mask_255 > 0

    img_array = np.array(image)
    white_bg = np.full_like(img_array, 255)
    result = np.where(leaf_mask[..., None], img_array, white_bg)

    return Image.fromarray(result.astype("uint8"))


def extract_pth_from_zip(zip_path: Path) -> Path:
    """Extracts the single '*_model.pth' checkpoint from inside a
    model zip (as produced by train.py's create_zip) into a temp
    directory, and returns the path to the extracted file."""
    with zipfile.ZipFile(zip_path) as zf:
        pth_names = [n for n in zf.namelist() if n.endswith("_model.pth")]
        if len(pth_names) != 1:
            print(
                f"Error: could not find a single model .pth inside "
                f"'{zip_path}'.",
                file=sys.stderr,
            )
            sys.exit(1)
        tmp_dir = Path(tempfile.mkdtemp())
        zf.extract(pth_names[0], tmp_dir)
        return tmp_dir / pth_names[0]


def find_checkpoint(explicit_path: str | None) -> Path:
    """Locates the trained model checkpoint. If not given explicitly,
    auto-detects a single '*_model.pth' in the current directory, or
    extracts one from a single '*_model.zip' if that's what's
    present."""
    if explicit_path:
        path = Path(explicit_path)
        if not path.is_file():
            print(f"Error: '{path}' does not exist.", file=sys.stderr)
            sys.exit(1)
        if path.suffix == ".zip":
            return extract_pth_from_zip(path)
        return path

    pth_candidates = list(Path.cwd().glob("*_model.pth"))
    if len(pth_candidates) == 1:
        return pth_candidates[0]
    if len(pth_candidates) > 1:
        names = [p.name for p in pth_candidates]
        print(
            f"Error: multiple checkpoints found ({names}); "
            f"use --model to specify one.",
            file=sys.stderr,
        )
        sys.exit(1)

    zip_candidates = list(Path.cwd().glob("*_model.zip"))
    if len(zip_candidates) == 1:
        return extract_pth_from_zip(zip_candidates[0])

    print(
        "Error: no '*_model.pth' or '*_model.zip' found in the "
        "current directory. Use --model to specify the checkpoint "
        "path.",
        file=sys.stderr,
    )
    sys.exit(1)


def _load_checkpoint_file(checkpoint_path: Path, device: torch.device):
    try:
        return torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
    except Exception as err:
        print(
            f"Error: could not load checkpoint '{checkpoint_path}' "
            f"(corrupted or unsupported file): {err}",
            file=sys.stderr,
        )
        sys.exit(1)


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = _load_checkpoint_file(checkpoint_path, device)

    if "class_names" not in checkpoint or "state_dict" not in checkpoint:
        print(
            f"Error: '{checkpoint_path}' is missing expected keys "
            f"('state_dict', 'class_names'). Was it saved by "
            f"train.py?",
            file=sys.stderr,
        )
        sys.exit(1)

    class_names = checkpoint["class_names"]

    try:
        model = ConvClassifier(num_classes=len(class_names)).to(device)
        model.load_state_dict(checkpoint["state_dict"])
    except RuntimeError as err:
        print(
            f"Error: checkpoint architecture doesn't match "
            f"ConvClassifier (wrong model version or corrupted "
            f"weights): {err}",
            file=sys.stderr,
        )
        sys.exit(1)
    model.eval()

    return model, class_names


def predict(model, class_names, image: Image.Image,
            device: torch.device) -> str:
    preprocess = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
    ])

    input_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        predicted_idx = torch.argmax(logits, dim=1).item()

    return class_names[predicted_idx]


def display_result(
    original: Image.Image, transformed: Image.Image,
    predicted_class: str, image_name: str = ""
):
    fig = plt.figure(figsize=(9, 6), facecolor="black")

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(original)
    ax1.axis("off")

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(transformed)
    ax2.axis("off")

    fig.text(
        0.5, 0.42, "===   DL classification   ===",
        ha="center", va="center", fontsize=16, color="white",
    )
    fig.text(
        0.5, 0.30, "Class predicted : ", ha="right", va="center",
        fontsize=13, color="white", transform=fig.transFigure,
    )
    fig.text(
        0.505, 0.30, predicted_class, ha="left", va="center",
        fontsize=13, color="limegreen", fontweight="bold",
        transform=fig.transFigure,
    )

    plt.subplots_adjust(
        left=0.02, right=0.98, top=0.98, bottom=0.35, wspace=0.05
    )

    # Always save (per-image name, so repeated predictions don't
    # overwrite each other)
    if image_name:
        out_name = f"prediction_{image_name}.png"
    else:
        out_name = "prediction_result.png"
    plt.savefig(out_name)
    print(f"Saved visualization to {out_name}")

    try:
        plt.show()
    except Exception:
        pass


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Predict leaf disease from an image using a "
                    "trained model."
    )
    parser.add_argument(
        "image_path", type=str, help="Path to the leaf image."
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to a specific *_model.pth checkpoint "
             "(auto-detected if omitted).",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    image_path = Path(args.image_path)
    if not image_path.is_file() or image_path.suffix not in IMAGE_EXTENSIONS:
        print(
            f"Error: '{image_path}' is not a valid image file.",
            file=sys.stderr,
        )
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = find_checkpoint(args.model)
    model, class_names = load_model(checkpoint_path, device)

    try:
        original = Image.open(image_path).convert("RGB")
    except Exception as err:
        print(
            f"Error: could not open image '{image_path}' (corrupted "
            f"or unsupported file): {err}",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        transformed = segment_leaf(original)
    except Exception as err:
        print(
            f"Error: leaf segmentation failed for '{image_path}': {err}",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        predicted_class = predict(model, class_names, original, device)
    except RuntimeError as err:
        print(
            f"Error: prediction failed (possibly a CUDA/memory "
            f"issue): {err}",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Class predicted : {predicted_class}")

    display_result(
        original, transformed, predicted_class,
        image_name=image_path.stem,
    )


if __name__ == "__main__":
    main()
