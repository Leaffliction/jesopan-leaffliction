import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tiff", ".JPG", ".JPEG", ".PNG",
}

AUGMENTED_DIR_NAME = "augmented_directory"


def flip_image(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Randomly applies a horizontal or vertical flip."""
    mode = rng.choice([Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM])
    return img.transpose(mode)


def rotate_image(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Rotates the image by a random angle each call."""
    angle = rng.uniform(15, 50) * rng.choice([-1, 1])
    return img.rotate(angle, resample=Image.BILINEAR)


def skew_image(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Applies affine skewing along the X-axis, with randomized strength."""
    w, h = img.size
    factor = rng.uniform(0.1, 0.3) * rng.choice([-1, 1])
    affine_matrix = (1, factor, 0, 0, 1, 0)
    return img.transform(
        (w, h), Image.AFFINE, affine_matrix, resample=Image.BILINEAR
    )


def shear_image(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Applies affine shear along the Y-axis, with randomized strength."""
    w, h = img.size
    factor = rng.uniform(0.1, 0.3) * rng.choice([-1, 1])
    affine_matrix = (1, 0, 0, factor, 1, 0)
    return img.transform(
        (w, h), Image.AFFINE, affine_matrix, resample=Image.BILINEAR
    )


def crop_image(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Crops a randomized central region and resizes back to original
    dimensions."""
    w, h = img.size
    cut_ratio = rng.uniform(0.10, 0.25)
    left = w * cut_ratio
    upper = h * cut_ratio
    right = w * (1 - cut_ratio)
    lower = h * (1 - cut_ratio)

    cropped = img.crop((left, upper, right, lower))
    return cropped.resize((w, h), resample=Image.LANCZOS)


def gaussian_blur_2d(array: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Separable 2D Gaussian blur implementation using NumPy."""
    kernel_size = int(max(6, (sigma * 6) // 1))
    if kernel_size % 2 == 0:
        kernel_size += 1  # ensure odd kernel size for a symmetric center
    half = kernel_size // 2
    offset = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (offset / sigma) ** 2)
    kernel /= kernel.sum()

    def _convolve_rows(line):
        return np.convolve(line, kernel, mode="same")

    blur = np.apply_along_axis(_convolve_rows, axis=1, arr=array)
    return np.apply_along_axis(_convolve_rows, axis=0, arr=blur)


def distortion_image(
    img: Image.Image, rng: np.random.Generator
) -> Image.Image:
    """Applies smooth elastic grid distortion, randomized per call."""
    img_array = np.array(img)
    height, width = img_array.shape[:2]

    grid_w, grid_h = np.meshgrid(np.arange(width), np.arange(height))

    strength = rng.uniform(4.0, 9.0)
    raw_d_w = rng.uniform(-strength, strength, (height, width))
    raw_d_h = rng.uniform(-strength, strength, (height, width))
    d_w = gaussian_blur_2d(raw_d_w, sigma=3.0)
    d_h = gaussian_blur_2d(raw_d_h, sigma=3.0)

    # int32 (not uint8) to prevent overflow wrapping on dims > 255
    map_w = np.clip(grid_w + d_w, 0, width - 1).astype(np.int32)
    map_h = np.clip(grid_h + d_h, 0, height - 1).astype(np.int32)

    distorted_array = img_array[map_h, map_w]
    return Image.fromarray(distorted_array)


TRANSFORMATIONS = {
    "Flip": flip_image,
    "Rotate": rotate_image,
    "Skew": skew_image,
    "Shear": shear_image,
    "Crop": crop_image,
    "Distortion": distortion_image,
}


def build_out_name(stem: str, name: str, ext: str, round_idx: int) -> str:
    """round_idx == 0 -> plain '{stem}_{name}{ext}' (matches spec example
    exactly). round_idx > 0 -> '{stem}_{name}_{round_idx}{ext}' to avoid
    overwriting when a source image must be augmented more than once
    (e.g. small classes needing many extra images)."""
    if round_idx == 0:
        return f"{stem}_{name}{ext}"
    return f"{stem}_{name}_{round_idx}{ext}"


def _resolve_out_path(
    parent_dir: Path, stem: str, name: str, ext: str, round_idx: int
) -> Path:
    """Builds the target save path, guarding against a real collision
    (e.g. an existing file already sitting at that exact path) by
    appending a numeric suffix until a free name is found."""
    out_path = parent_dir / build_out_name(stem, name, ext, round_idx)

    dup_counter = 0
    while out_path.exists():
        dup_counter += 1
        dup_name = f"{stem}_{name}_{round_idx}_dup{dup_counter}{ext}"
        out_path = parent_dir / dup_name
        if dup_counter > 50:  # sanity cap against pathological directories
            raise RuntimeError(
                f"could not find a free filename for '{name}' "
                f"after 50 attempts"
            )

    return out_path


def generate_augmentations(
    image_path: Path, count: int, round_idx: int,
    rng: np.random.Generator, display: bool = False
) -> list[Path]:
    """Generates `count` augmented images (1-6, cycling through
    TRANSFORMATIONS), saves them next to the source image, and
    optionally displays them."""
    try:
        original_img = Image.open(image_path).convert("RGB")
    except Exception as err:
        print(f"Error opening image {image_path}: {err}", file=sys.stderr)
        return []

    stem = image_path.stem
    ext = image_path.suffix
    parent_dir = image_path.parent

    names = list(TRANSFORMATIONS.keys())[:count]
    augmented_images = {}
    saved_paths = []

    for name in names:
        transform_func = TRANSFORMATIONS[name]
        try:
            aug_img = transform_func(original_img, rng)
            augmented_images[name] = aug_img

            out_path = _resolve_out_path(
                parent_dir, stem, name, ext, round_idx
            )
            aug_img.save(out_path)
            saved_paths.append(out_path)
            print(f"Saved: {out_path.name}")
        except Exception as err:
            print(
                f"Warning: '{name}' augmentation failed for "
                f"{image_path.name}: {err}",
                file=sys.stderr,
            )
            continue

    if display:
        _display_augmentations(image_path, stem, augmented_images)

    return saved_paths


def _display_augmentations(
    image_path: Path, stem: str, augmented_images: dict
) -> None:
    """Shows a grid preview of all generated augmentations for one image,
    and saves it as a PNG before attempting to open a window (saving
    first avoids losing the figure if show() blocks or closes it)."""
    try:
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        fig.suptitle(f"Augmentations for {image_path.name}", fontsize=14)
        axes_flat = list(axes.flat)
        for ax, (name, aug_img) in zip(axes_flat, augmented_images.items()):
            ax.imshow(aug_img)
            ax.set_title(name)
            ax.axis("off")
        for ax in axes_flat[len(augmented_images):]:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(f"{stem}_augmentations.png")
        plt.show()
    except Exception as err:
        print(
            f"Warning: could not display/save augmentation preview "
            f"for {image_path.name}: {err}",
            file=sys.stderr,
        )


def process_single_file(image_path: Path, display: bool = True) -> list[Path]:
    """Standard single-image mode: always generates exactly the 6
    required augmentations, matching the spec's example output."""
    rng = np.random.default_rng()
    return generate_augmentations(
        image_path, count=6, round_idx=0, rng=rng, display=display
    )


def balance_dataset(dataset_dir: Path):
    """Scans each class subdirectory, finds how many ORIGINAL images
    each has, and generates exactly enough augmented images (no more,
    no less) so every class reaches the size of the largest class."""
    subdirs = [d for d in dataset_dir.iterdir() if d.is_dir()]
    if not subdirs:
        print("Error: No class subdirectories found.", file=sys.stderr)
        sys.exit(1)

    class_images = {
        d: sorted(f for f in d.iterdir() if f.suffix in IMAGE_EXTENSIONS)
        for d in subdirs
    }

    max_count = max(len(imgs) for imgs in class_images.values())
    print(f"Target dataset size per class: {max_count} images.")

    for class_dir, images in class_images.items():
        current_count = len(images)
        needed = max_count - current_count
        print(
            f"\nClass '{class_dir.name}': {current_count} original "
            f"images. Generating {max(needed, 0)} augmented images..."
        )

        if needed <= 0 or not images:
            continue

        rng = np.random.default_rng()
        img_idx = 0
        round_idx = 0  # bumps only after a full pass through originals

        while needed > 0:
            base_img = images[img_idx % len(images)]
            batch_size = min(6, needed)
            saved = generate_augmentations(
                base_img, count=batch_size, round_idx=round_idx,
                rng=rng, display=False,
            )
            needed -= len(saved)
            img_idx += 1
            if img_idx % len(images) == 0:
                round_idx += 1


def check_dest_dir_count(dest_dir: Path) -> bool:
    counter = Counter()
    for d in dest_dir.iterdir():
        if d.is_dir():
            counter[d.name] = sum(
                1 for f in d.iterdir()
                if f.is_file() and f.suffix in IMAGE_EXTENSIONS
            )
            print(
                f"Class '{d.name}' has {counter[d.name]} images "
                f"in '{dest_dir}'"
            )
        else:
            raise Exception(
                f"Unexpected file '{d}' found in destination directory "
                f"'{dest_dir}'. Please delete it and try again."
            )

    if not counter:
        return False

    if len(set(counter.values())) > 1:
        raise Exception(
            f"The destination directory '{dest_dir}' is not balanced "
            f"(class counts differ: {dict(counter)}). Please delete "
            f"it and try again."
        )

    return True


def balance_and_export(source_dir: Path):
    """Copies the ORIGINAL, untouched source dataset into a fresh
    'augmented_directory' first, then performs all balancing/
    augmentation generation only inside that copy.
    This ensures the original dataset is never modified."""
    dest_dir = Path.cwd() / AUGMENTED_DIR_NAME

    try:
        if dest_dir.exists():
            source_classes = sorted(
                d.name for d in source_dir.iterdir() if d.is_dir()
            )
            dest_classes = sorted(
                d.name for d in dest_dir.iterdir() if d.is_dir()
            )

            if source_classes != dest_classes:
                print(
                    f"'{dest_dir}' exists but its classes don't match "
                    f"'{source_dir}' -- rebuilding."
                )
                shutil.rmtree(dest_dir)
                shutil.copytree(source_dir, dest_dir)
                print(f"Copied original dataset to '{dest_dir}'")
            elif check_dest_dir_count(dest_dir):
                print(f"'{dest_dir}' already balanced -- reusing it.")
                return
        else:
            shutil.copytree(source_dir, dest_dir)
            print(f"Copied original dataset to '{dest_dir}'")
    except (OSError, shutil.Error) as err:
        print(f"Error: failed to prepare '{dest_dir}': {err}", file=sys.stderr)
        sys.exit(1)
    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)

    balance_dataset(dest_dir)
    print(f"\nBalanced dataset ready at: {dest_dir}")


TRAIN_VAL_DIR_NAME = "train_val_directory"
SPLIT_SEED = 42


def _split_class_originals(
    images: list[Path], split_ratio: float, rng: np.random.Generator
) -> tuple[list[Path], list[Path]]:
    """Splits one class's ORIGINAL images into train/val lists. Always
    keeps at least one image on each side so every class is genuinely
    represented in both sets."""
    if len(images) < 2:
        raise Exception(
            f"a class has only {len(images)} original image(s); at "
            f"least 2 are required to create both a training and a "
            f"validation example."
        )

    shuffled = list(images)
    rng.shuffle(shuffled)

    split_point = round(len(shuffled) * split_ratio)
    split_point = max(1, min(split_point, len(shuffled) - 1))

    return shuffled[:split_point], shuffled[split_point:]


def _build_train_val_split(
    source_dir: Path, train_dir: Path, val_dir: Path, split_ratio: float
):
    """Copies each class's ORIGINAL images into train_dir/val_dir,
    splitting BEFORE any augmentation exists. This is what guarantees
    validation never contains a near-duplicate of a training image."""
    class_dirs = [d for d in source_dir.iterdir() if d.is_dir()]
    if not class_dirs:
        raise Exception("No class subdirectories found inside dataset path.")

    rng = np.random.default_rng(SPLIT_SEED)

    for class_dir in class_dirs:
        images = sorted(
            f for f in class_dir.iterdir() if f.suffix in IMAGE_EXTENSIONS
        )
        train_images, val_images = _split_class_originals(
            images, split_ratio, rng
        )

        train_class_dir = train_dir / class_dir.name
        val_class_dir = val_dir / class_dir.name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        val_class_dir.mkdir(parents=True, exist_ok=True)

        for img in train_images:
            shutil.copy2(img, train_class_dir / img.name)
        for img in val_images:
            shutil.copy2(img, val_class_dir / img.name)

    print(f"Split originals into '{train_dir}' (train) and '{val_dir}' (val).")


def split_and_balance(
    source_dir: Path, split_ratio: float
) -> tuple[Path, Path]:
    dest_dir = Path.cwd() / TRAIN_VAL_DIR_NAME
    train_dir = dest_dir / "train"
    val_dir = dest_dir / "val"

    try:
        if dest_dir.exists():
            source_classes = sorted(
                d.name for d in source_dir.iterdir() if d.is_dir()
            )
            train_classes = (
                sorted(d.name for d in train_dir.iterdir() if d.is_dir())
                if train_dir.is_dir() else []
            )
            val_classes = (
                sorted(d.name for d in val_dir.iterdir() if d.is_dir())
                if val_dir.is_dir() else []
            )
            classes_match = (
                source_classes == train_classes == val_classes
            )

            if classes_match and check_dest_dir_count(train_dir):
                print(
                    f"'{dest_dir}' already has a balanced train/val "
                    f"split -- reusing it."
                )
                return train_dir, val_dir

            print(
                f"'{dest_dir}' is missing, stale, or incomplete -- "
                f"rebuilding train/val split."
            )
            shutil.rmtree(dest_dir)

        _build_train_val_split(source_dir, train_dir, val_dir, split_ratio)
    except (OSError, shutil.Error) as err:
        print(f"Error: failed to prepare '{dest_dir}': {err}", file=sys.stderr)
        sys.exit(1)
    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)

    balance_dataset(train_dir)
    print(f"\nBalanced training set ready at: {train_dir}")
    print(f"Held-out validation set (untouched originals): {val_dir}")

    return train_dir, val_dir


def main():
    parser = argparse.ArgumentParser(
        description="Data Augmentation Tool for Leaf Disease Datasets."
    )
    parser.add_argument(
        "input_path", type=str, help="Path to an image file or directory."
    )
    args = parser.parse_args()

    target_path = Path(args.input_path)

    if not target_path.exists():
        print(f"Error: Path '{target_path}' does not exist.", file=sys.stderr)
        sys.exit(1)

    # CASE 1: Path is a single image file (Standard test)
    if target_path.is_file():
        if target_path.suffix not in IMAGE_EXTENSIONS:
            print(
                f"Error: Unsupported image extension "
                f"'{target_path.suffix}'.",
                file=sys.stderr,
            )
            sys.exit(1)

        print(f"Processing single file: {target_path}")
        try:
            saved = process_single_file(target_path, display=True)
        except Exception as err:
            print(
                f"Error: failed to process '{target_path}': {err}",
                file=sys.stderr,
            )
            sys.exit(1)

        if not saved:
            print(
                f"Error: no augmentations were generated for "
                f"'{target_path}'.",
                file=sys.stderr,
            )
            sys.exit(1)

    # CASE 2: Path is a directory (Data balancing mode for full datasets)
    elif target_path.is_dir():
        print(
            f"Scanning subdirectories in '{target_path}' to balance "
            f"dataset..."
        )
        try:
            balance_and_export(target_path)
        except SystemExit:
            raise  # already-clean exits should propagate as-is
        except Exception as err:
            print(
                f"Error: failed to balance dataset in "
                f"'{target_path}': {err}",
                file=sys.stderr,
            )
            sys.exit(1)

    else:
        print(
            f"Error: '{target_path}' is neither a file nor a directory.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
