import argparse
from pathlib import Path
import sys
import numpy as np
from plantcv import plantcv as pcv
import cv2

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
        "-src", "--source", metavar="SRC_DIRddd",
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
    img, _, _ = pcv.readimage(filename=str(image_path), mode="rgb")

    if img is None:
        print(f"{image_path} is not a valid image file!")
        sys.exit(1)

    hsv_s = pcv.rgb2gray_hsv(rgb_img=img, channel="s")
    print("hsv_s min:", hsv_s.min())
    print("hsv_s max:", hsv_s.max())
    print("hsv_s mean:", hsv_s.mean())
    print("hsv_s median:", np.median(hsv_s))
    thresh_s = pcv.threshold.binary(
        gray_img=hsv_s,
        threshold=120,
        object_type="light",
    )
    print("thresh_s white pixels:", np.sum(thresh_s == 255), "/ total:", thresh_s.size)
    print("passing threshold white pixels:", np.sum(hsv_s <= 30), np.sum(hsv_s <= 30) + np.sum(hsv_s > 30),  "/ total:", hsv_s.size)

    filled = pcv.fill(bin_img=thresh_s, size=200)
    filled = pcv.fill_holes(bin_img=filled)
    mask   = pcv.dilate(gray_img=thresh_s, ksize=3, i=1)
	
    print("mask white pixels:",     np.sum(mask == 255),     "/ total:", mask.size)


    masked = pcv.apply_mask(img=img, mask=thresh_s, mask_color="white")
    pcv.print_image(img=thresh_s,  filename="debug_thresh_s.jpg")
    pcv.print_image(img=mask,      filename="debug_mask.jpg")
    pcv.print_image(img=masked,    filename="debug_masked.jpg")

    return mask, img, hsv_s, masked

def transform_gaussian_blur(hsv_s, ksize=5) -> np.ndarray:
    thresh = pcv.threshold.binary(
        gray_img=hsv_s,
        threshold=130,
        object_type="light",
    )
    # First blur
    blurred = pcv.gaussian_blur(img=thresh, ksize=(ksize, ksize), sigma_x=0, sigma_y=None)

    return blurred

def transform_roi_objects(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = img.copy()

    # Replace leaf pixels (where mask is white) with pure green
    result[mask == 255] = [0, 255, 0]  # BGR green

    # Yellow bounding box
    ys, xs = np.where(mask > 0)
    if len(xs):
        x, y   = int(xs.min()), int(ys.min())
        bw, bh = int(xs.max() - x), int(ys.max() - y)
        cv2.rectangle(result, (x, y), (x + bw, y + bh),
                      color=(0, 255, 255), thickness=2)
        
    pcv.print_image(result, "232323.png")

    return result


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.image:
        image_file = Path(args.image)
        if not image_file.is_file():
            print(f"{image_file.name} is not a file")
            sys.exit(1)
        mask, img, hsv_s, masked = load_image(image_file)
        img_tranform = transform_gaussian_blur(hsv_s)
        pcv.print_image(img=img_tranform, filename="ooo.jpg")
        img1 = transform_roi_objects(img, mask)

    elif args.source:
        print(args.source)
    else:
        parser.print_help()
        sys.exit(1)
