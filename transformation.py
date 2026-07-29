import argparse
from pathlib import Path
import sys
import numpy as np
from plantcv import plantcv as pcv
import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".JPG", ".JPEG", ".PNG"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="Transformation.py",
        description=(
            "Leaffliction Part 3 — Image Transformations\n\n"
            "Single image mode:  python Transformation.py <image_path>\n"
            "Directory mode:     python Transformation.py -src <dir> -dst <dir> [-mask]"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "image", nargs="?",
        help="Path to a single image file (single-image mode)"
    )
    parser.add_argument(
        "-src", "--source", metavar="SRC_DIR",
        help="Source directory containing images (batch mode)"
    )
    parser.add_argument(
        "-dst", "--destination", metavar="DEST_DIR",
        help="Destination directory for saved transformations (batch mode)"
    )
    parser.add_argument(
        "-mask", action="store_true",
        help="Apply mask as preprocessing step before other transforms (batch mode)"
    )
    return parser


def load_image(image_path: Path):
    """
    Reads an image and builds its binary mask.
    Raises ValueError with a clear, chained message if anything goes wrong,
    so callers can catch a single, predictable exception type.
    """
    try:
        img, _, _ = pcv.readimage(filename=str(image_path), mode="rgb")
    except Exception as e:
        raise ValueError(f"could not read image ({e})") from e

    if img is None:
        raise ValueError("file is not a valid image")

    try:
        hsv_s = pcv.rgb2gray_hsv(rgb_img=img, channel="s")
        thresh_s = pcv.threshold.binary(
            gray_img=hsv_s,
            threshold=100,
            object_type="light",
        )
        mask = pcv.erode(gray_img=thresh_s, ksize=3, i=1)
        mask = pcv.dilate(gray_img=mask, ksize=3, i=1)
    except Exception as e:
        raise ValueError(f"mask generation failed ({e})") from e

    if mask is None or not np.any(mask):
        raise ValueError("mask generation produced an empty mask")

    return mask, img


def masked_image(mask, img):
    return pcv.apply_mask(img=img, mask=mask, mask_color="white")


def gaussian_blur_image(mask, ksize=5):
    return pcv.gaussian_blur(img=mask, ksize=(ksize, ksize), sigma_x=0, sigma_y=None)


def roi_objects(img, mask):
    # This is done before running analysis and getting measurements; it's used
    # to visually confirm the mask actually captured what it had to capture.
    result = img.copy()

    # Replace leaf pixels (where mask is white) with pure green
    result[mask == 255] = [0, 255, 0]  # BGR green

    ys, xs = np.where(mask > 0)
    if len(xs):
        x, y = int(xs.min()), int(ys.min())   # top-left
        bw, bh = int(xs.max()), int(ys.max())  # bottom-right
        cv2.rectangle(result, (x, y), (bw, bh), color=(255, 0, 0), thickness=2)
    return result


def analyze_object(img, mask):
    # pcv.analyze.size draws the contour + axes on the image
    # and stores measurements in pcv.outputs.observations
    result = pcv.analyze.size(img=img, labeled_mask=mask, n_labels=1)
    pcv.outputs.clear()  # Clear global measurements storage safely
    return result


def pseudolandmarks(img, mask):
    # 1. Find the landmarks
    top, bottom, center_v = pcv.homology.x_axis_pseudolandmarks(
        img=img, mask=mask, label="default"
    )
    annotated_img = img.copy()

    # top.shape = (20, 1, 2) -> 20 points, 1 row, and 2 columns (x,y) || same with bottom and center_v

    if top is not None:
        for point in top:
            cv2.circle(annotated_img, (int(point[0][0]), int(point[0][1])), 3, (0, 0, 255), -1)
    if bottom is not None:
        for point in bottom:
            cv2.circle(annotated_img, (int(point[0][0]), int(point[0][1])), 3, (255, 0, 0), -1)
    if center_v is not None:
        for point in center_v:
            cv2.circle(annotated_img, (int(point[0][0]), int(point[0][1])), 3, (0, 255, 0), -1)

    return annotated_img


def _safe_step(step_name: str, func, *args, **kwargs):
    """
    Runs a single transform step in isolation. Returns the result, or None
    (and prints a warning) if that specific step fails — so one bad transform
    doesn't take the rest of the image down with it.
    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        print(f"  Warning: '{step_name}' failed and will be skipped ({e})")
        return None


def _safe_save(target_img, out_path: Path) -> bool:
    """Writes a single transform result to disk, reporting failure without raising."""
    try:
        pcv.print_image(target_img, str(out_path))
        return True
    except Exception as e:
        print(f"  Warning: could not save '{out_path.name}' ({e})")
        return False


def process_and_save_transforms(image_path: Path, output_dir: Path, apply_mask_workflow: bool):
    """
    Executes the 6 image transformations and writes them to the specified output directory.
    Each transform step and each save is isolated, so a single failure only skips
    that one output instead of aborting the whole image.
    """
    try:
        mask, img = load_image(image_path)
    except ValueError as e:
        print(f"Skipping {image_path.name}: {e}")
        return
    except Exception as e:
        print(f"Skipping {image_path.name} due to unexpected error: {e}")
        return

    base_name = image_path.stem

    # Compute transformations defensively — a failure in one does not block the others
    transforms = {
        "GaussianBlur": _safe_step("GaussianBlur", gaussian_blur_image, mask),
        "Mask": mask,
        "RoiObjects": _safe_step("RoiObjects", roi_objects, img, mask),
        "AnalyzeObject": _safe_step("AnalyzeObject", analyze_object, img, mask),
        "Pseudolandmarks": _safe_step("Pseudolandmarks", pseudolandmarks, img, mask),
        "MaskedImage": _safe_step("MaskedImage", masked_image, mask, img),
    }

    saved, skipped = 0, 0
    for suffix, target_img in transforms.items():
        if target_img is None:
            skipped += 1
            continue
        out_path = output_dir / f"{base_name}_{suffix}.png"
        if _safe_save(target_img, out_path):
            saved += 1
        else:
            skipped += 1

    if skipped:
        print(f"  {image_path.name}: {saved} saved, {skipped} skipped.")


def main():
    parser = build_parser()
    args = parser.parse_args()

    # --- Mode 1: Single Image Mode ---
    if args.image:
        image_file = Path(args.image)
        if not image_file.is_file():
            print(f"Error: {image_file} is not a valid file.")
            sys.exit(1)

        print(f"Processing single image: {image_file.name}")
        # Using destination as current path for easy viewing.
        process_and_save_transforms(image_file, Path("."), apply_mask_workflow=args.mask)
        print("Transformations saved in the working directory.")

    # --- Mode 2: Batch Directory Mode ---
    elif args.source and args.destination:
        src_dir = Path(args.source)
        dst_dir = Path(args.destination)

        if not src_dir.is_dir():
            print(f"Error: Source path '{src_dir}' is not a directory.")
            sys.exit(1)

        # Create destination directory structure if it doesn't exist
        try:
            dst_dir.mkdir(parents=True, exist_ok=True)
        except (PermissionError, OSError) as e:
            print(f"Error: could not create destination directory '{dst_dir}' ({e}).")
            sys.exit(1)

        # Iterate and look for valid files
        try:
            image_files = [f for f in src_dir.iterdir() if f.is_file() and f.suffix in IMAGE_EXTENSIONS]
        except (PermissionError, OSError) as e:
            print(f"Error: could not read source directory '{src_dir}' ({e}).")
            sys.exit(1)

        if not image_files:
            print(f"No valid images found in {src_dir}")
            sys.exit(0)

        print(f"Found {len(image_files)} images. Batch processing to '{dst_dir}'...")
        for img_path in image_files:
            process_and_save_transforms(img_path, dst_dir, apply_mask_workflow=args.mask)
        print("Batch processing complete.")

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting.")
        sys.exit(130)
    except Exception as e:
        # Last-resort guard so unexpected errors don't dump a raw traceback on users.
        print(f"Fatal error: {e}")
        sys.exit(1)