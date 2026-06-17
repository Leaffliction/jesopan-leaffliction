import argparse
from pathlib import Path
import sys
import numpy as np
from plantcv import plantcv as pcv
import cv2

print(pcv.__version__)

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
        threshold=100,
        object_type="light",
    )
    print("thresh_s white pixels:", np.sum(thresh_s == 255), "/ total:", thresh_s.size)
    print("passing threshold white pixels:", np.sum(hsv_s <= 30), np.sum(hsv_s <= 30) + np.sum(hsv_s > 30),  "/ total:", hsv_s.size)


    # if At least 1 pixel in the kernel is black - make the center of the kernel black
    # The kernel moves left to right! pixel by pixel
    # this shrinks the mask
    mask = pcv.erode(gray_img=thresh_s, ksize=3, i=1)

    # the opposite! This expands it back!!!
    mask   = pcv.dilate(gray_img=thresh_s, ksize=3, i=1)

    print("mask white pixels:",     np.sum(mask == 255),     "/ total:", mask.size)
    return mask, img


def masked_image(mask, img):
    masked = pcv.apply_mask(img=img, mask=mask, mask_color="white")
    #pcv.print_image(masked, "debug_masked.jpg")
    return masked

def gaussian_blur_image(mask, ksize=5):
    blurred = pcv.gaussian_blur(img=mask, ksize=(ksize, ksize), sigma_x=0, sigma_y=None)
    #pcv.print_image(blurred, "debug_masked.jpg")
    return blurred

def roi_objects(img, mask):
	
    # This is done before runing analysis and get measurements, is use to visually confirm the mask actually captured what it had to captured.

    print("mask shape ", mask.shape)
    result = img.copy()
    print("result shape ", result.shape)
    # Replace leaf pixels (where mask is white) with pure green
    result[mask == 255] = [0, 255, 0]  # BGR green


    # Yellow bounding box
    ys, xs = np.where(mask > 0)
    if len(xs):
        x, y   = int(xs.min()), int(ys.min())  # top-left
        bw, bh = int(xs.max()), int(ys.max())  # bottom-right
        cv2.rectangle(result, (x, y), (bw, bh), color=(255, 0, 0), thickness=2)

    #pcv.print_image(result, "debug_masked.jpg")

    return result

def analyze_object(img, mask):
    # pcv.analyze.size draws the contour + axes on the image
    # and stores measurements in pcv.outputs.observations
    result = pcv.analyze.size(img=img, labeled_mask=mask, n_labels=1)

    # Stores all those measurements in this file!
    #pcv.outputs.save_results(filename="results.json")

    results_messurements = pcv.outputs.observations['default_1']
    print(results_messurements['area']['value'])

    #pcv.print_image(result, "debug_masked.jpg")

    # clear this global variable, so it can be use later
    pcv.outputs.clear()
        
    return result

def pseudolandmarks(img, mask):
    # 1. Find the landmarks
    top, bottom, center_v = pcv.homology.x_axis_pseudolandmarks(
        img=img,
        mask=mask,
        label="default"
    )

    # 2. Draw landmarks manually with OpenCV on a copy
    annotated_img = img.copy()
	
    print(top.shape)
	
    # top.shape = (20, 1, 2) -> 20 points, 1 row, and 2 columns (x,y) || same with bottom and center_v

    for point in top:
        cv2.circle(annotated_img, (int(point[0][0]), int(point[0][1])), 3, (0, 0, 255), -1)   # red

    for point in bottom:
        cv2.circle(annotated_img, (int(point[0][0]), int(point[0][1])), 3, (255, 0, 0), -1)   # blue

    for point in center_v:
        cv2.circle(annotated_img, (int(point[0][0]), int(point[0][1])), 3, (0, 255, 0), -1)   # green

    
    pcv.print_image(annotated_img, "debug_masked.jpg")

    return top, bottom, center_v


def main():
	parser = build_parser()
	args = parser.parse_args()
	if args.image:
		image_file = Path(args.image)
		if not image_file.is_file():
			print(f"{image_file.name} is not a file")
			sys.exit(1) 
		mask, img = load_image(image_file)
		masked = masked_image(mask, img)
		gaussian_blurr = gaussian_blur_image(mask)
		roi_image = roi_objects(img, mask)
		analyze_object_img = analyze_object(img, mask)
		pseudolandmarks_img = pseudolandmarks(img, mask)

	elif args.source:
		print(args.source)
	else:
		parser.print_help()
		sys.exit(1)
     

if __name__ == "__main__":
    main()
