# alpr.py
# Automated License Plate Recognition (ALPR)
# A simple, classical OpenCV pipeline, start to finish:
#   load -> grayscale -> blur -> edge detection -> find the plate -> crop -> OCR.
# I build it one step at a time and save each stage into the outputs/ folder,
# so I can actually see what's happening and drop the images into my submission.

import os
import sys
import cv2

# I keep my file paths in one place at the top so they're easy to change later.
# IMAGE_PATH is the default, but I can also pass a different image on the command
# line, e.g.  python alpr.py images/my_car.jpg
IMAGE_PATH = "images/car.jpg"
OUTPUT_DIR = "outputs"


def load_image(path):
    """I load the car image and handle the case where the file is missing."""
    # First I check the file actually exists, so I can give a clear error message.
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find the image at '{path}'. "
            "Make sure your car photo is saved as images/car.jpg."
        )

    # cv2.imread returns None if the file exists but isn't a valid image.
    image = cv2.imread(path)
    if image is None:
        raise ValueError(
            f"The file '{path}' was found but OpenCV couldn't read it. "
            "Is it a real image file (jpg/png)?"
        )

    return image


def find_plate_contour(edges):
    """I look through the outlines and pick the one that looks like a plate.

    A license plate is basically a rectangle, so I search for a contour that
    approximates to 4 corners and is clearly wider than it is tall.
    """
    # findContours gives me every outline the edge detector found.
    contours, _ = cv2.findContours(
        edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    # The plate is usually one of the larger shapes, so I sort by area (biggest
    # first) and only bother checking the top handful. This keeps things fast.
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

    fallback = None  # I'll remember the first rectangle in case nothing matches perfectly.

    for contour in contours:
        # I simplify each contour into a polygon with fewer points.
        # If it simplifies down to 4 points, it's rectangle-ish.
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.018 * perimeter, True)

        if len(approx) == 4:  # four corners -> looks like a rectangle
            (x, y, w, h) = cv2.boundingRect(approx)
            aspect_ratio = w / float(h)

            # Keep the very first rectangle as a backup guess.
            if fallback is None:
                fallback = approx

            # Real plates are noticeably wider than tall, so I check the ratio
            # to avoid grabbing square-ish shapes like badges or windows.
            if 2.0 <= aspect_ratio <= 6.0:
                return approx

    # If no rectangle passed the shape check, I fall back to the first one I saw
    # (which might still be the plate). Could also be None if nothing matched.
    return fallback


def crop_plate(original, plate_contour):
    """I cut out just the plate region from the original color image."""
    # I get the upright bounding box (x, y, width, height) around the contour.
    (x, y, w, h) = cv2.boundingRect(plate_contour)

    # I add a small padding so I don't accidentally shave off the edge
    # characters, then clamp the values so I never go outside the image.
    pad = 5
    height, width = original.shape[:2]
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, width)
    y2 = min(y + h + pad, height)

    # Slicing the image gives me just that rectangle -> the cropped plate.
    cropped = original[y1:y2, x1:x2]
    return cropped


def prepare_for_ocr(plate_image):
    """I clean up the cropped plate so the OCR engine can read it more easily."""
    # Color doesn't help OCR, so I go grayscale first.
    gray_plate = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)

    # My plate has a little bit of the blue "TR" province strip on the far left,
    # and that leftover "R" was confusing the first digit. I trim a thin slice
    # off the left edge to get rid of it.
    height, width = gray_plate.shape[:2]
    left_trim = int(width * 0.06)
    gray_plate = gray_plate[:, left_trim:]

    # My source photo is small, so the plate crop is tiny and the digits get
    # misread. Enlarging it 3x with a smooth interpolation makes the characters
    # big and crisp, which really helps the OCR accuracy. I tested harsher
    # cleanups (thresholding, borders) but this simple version read the most
    # accurately, so I kept it simple.
    enlarged = cv2.resize(
        gray_plate, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC
    )

    # I save this so I can see exactly what the OCR engine is looking at.
    cv2.imwrite(os.path.join(OUTPUT_DIR, "6_ocr_input.jpg"), enlarged)
    return enlarged


def read_plate_text(plate_image):
    """I run OCR on the cropped plate and return the raw and cleaned text."""
    # I import EasyOCR here (not at the top) because it's heavy to load, so the
    # earlier image-processing steps don't have to wait on it.
    import easyocr

    # I preprocess the crop (grayscale + enlarge) before reading it.
    ocr_ready = prepare_for_ocr(plate_image)

    # I build an English reader. gpu=False keeps it simple and avoids warnings.
    # Note: the very first run downloads a small model, so it can take a moment.
    reader = easyocr.Reader(["en"], gpu=False)

    # Plates only contain letters and numbers, so I tell EasyOCR to ignore
    # everything else. This stops it from inventing stray symbols.
    allowed_characters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    results = reader.readtext(ocr_ready, allowlist=allowed_characters)

    # A plate might get read in a couple of pieces, so I join them together.
    raw_text = " ".join(text for (_box, text, _conf) in results)

    # I clean the result: keep only letters/numbers, drop spaces and symbols,
    # and make it uppercase so it looks like a real plate.
    cleaned_text = "".join(ch for ch in raw_text if ch.isalnum()).upper()

    return raw_text, cleaned_text


def main():
    # I make sure the outputs folder exists before I try to save anything into it.
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # I use the image path given on the command line if there is one, otherwise
    # I fall back to the default car.jpg.
    image_path = sys.argv[1] if len(sys.argv) > 1 else IMAGE_PATH

    # Step 1: Load the original color image.
    print(f"[1/7] Loading the car image ({image_path})...")
    original = load_image(image_path)
    print(f"      Image loaded. Size (height, width, channels): {original.shape}")

    # Step 2: Convert to grayscale.
    # Color isn't useful for finding edges, so I drop it down to shades of gray.
    print("[2/7] Converting to grayscale...")
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "1_grayscale.jpg"), gray)

    # Step 3: Blur to reduce noise.
    # A little Gaussian blur smooths out tiny specks so the edge detector
    # doesn't get distracted by noise and focuses on the real shapes.
    print("[3/7] Blurring to reduce noise...")
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "2_blurred.jpg"), blurred)

    # Step 4: Canny edge detection.
    # This highlights the outlines in the image (like the rectangle of the plate).
    # The two numbers are the low/high thresholds for what counts as an edge.
    print("[4/7] Running Canny edge detection...")
    edges = cv2.Canny(blurred, 30, 200)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "3_edges.jpg"), edges)

    # Step 5: Find the plate-shaped contour and mark it on the original image.
    print("[5/7] Searching for the license plate rectangle...")
    plate_contour = find_plate_contour(edges)

    if plate_contour is None:
        print("\n[!] I couldn't find a plate-shaped rectangle in this image.")
        print("    Try a clearer/straighter photo, or tell me and I'll loosen")
        print("    the detection settings.")
        return

    # I draw the detected rectangle in green on a copy of the original so I can
    # visually confirm it landed on the plate.
    detected = original.copy()
    cv2.drawContours(detected, [plate_contour], -1, (0, 255, 0), 3)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "4_detected_plate.jpg"), detected)
    print("      Plate candidate found and marked!")

    # Step 6: Crop just the plate out of the original image and save it.
    print("[6/7] Cropping the license plate...")
    cropped_plate = crop_plate(original, plate_contour)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "5_cropped_plate.jpg"), cropped_plate)
    print("      Cropped plate saved!")

    # Step 7: Run OCR on the cropped plate to read the actual text.
    print("[7/7] Reading the plate text with OCR (loading model, please wait)...")
    raw_text, plate_text = read_plate_text(cropped_plate)
    print("      Raw OCR reading:", raw_text if raw_text else "(nothing detected)")

    print("\nDone! Saved images in the outputs/ folder:")
    print("  - 1_grayscale.jpg")
    print("  - 2_blurred.jpg")
    print("  - 3_edges.jpg")
    print("  - 4_detected_plate.jpg  <-- green box should be on the plate")
    print("  - 5_cropped_plate.jpg   <-- just the plate, close up")
    print("  - 6_ocr_input.jpg       <-- enlarged plate the OCR actually reads")

    # I print the final result in a big, obvious banner so it's clear in the demo.
    print("\n========================================")
    if plate_text:
        print(f"  RECOGNIZED LICENSE PLATE:  {plate_text}")
    else:
        print("  Could not read any text from the plate.")
    print("========================================")


if __name__ == "__main__":
    main()
