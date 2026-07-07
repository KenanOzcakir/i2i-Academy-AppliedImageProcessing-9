# Automated License Plate Recognition (ALPR)

A small, beginner-friendly computer-vision project where I take a photo of a car,
find the license plate using classic OpenCV image processing, crop it out, and
read the plate text with OCR. The recognized plate is printed straight to the
terminal.

![Python](https://img.shields.io/badge/Python-3-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-green)
![EasyOCR](https://img.shields.io/badge/EasyOCR-1.7-orange)

## Assignment Objective

Build an ALPR module that:

1. Loads a clear image of a car.
2. Processes it with classical image processing (grayscale, blur, edge detection).
3. Detects and crops the license plate.
4. Runs OCR on the cropped plate.
5. Prints the recognized license plate text in the terminal.

The goal is to keep the whole thing simple and easy to explain, using a plain
OpenCV + OCR pipeline instead of anything heavy like deep learning.

## What It Does

The program runs through the pipeline one step at a time:

1. **Load** the car image with OpenCV (with a clear error if the file is missing).
2. **Grayscale** – color isn't needed to find edges, so I drop it.
3. **Blur** – a light Gaussian blur removes noise so the edges come out clean.
4. **Canny edge detection** – this outlines the shapes, including the plate's rectangle.
5. **Find contours** and keep the largest ones.
6. **Pick the plate** – I look for a 4-corner contour that's clearly wider than tall.
7. **Crop** the plate out of the original image.
8. **OCR** – I enlarge the crop and read it with EasyOCR, then clean up the text.

## Requirements

- Python 3
- The packages listed in `requirements.txt`:
  - `opencv-python`
  - `numpy`
  - `easyocr`

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install the packages
pip install -r requirements.txt
```

> The first time EasyOCR runs, it downloads a small model, so that first run
> takes a little longer than the ones after it.

## How to Run

Run it on the default image (`images/car.jpg`):

```bash
python alpr.py
```

Or point it at any other photo:

```bash
python alpr.py images/my_car.jpg
```

## Expected Output

The terminal shows each step and finishes with a clear banner:

```
[1/7] Loading the car image (images/car.jpg)...
...
[7/7] Reading the plate text with OCR (loading model, please wait)...
      Raw OCR reading: 34DUA34

========================================
  RECOGNIZED LICENSE PLATE:  34DUA34
========================================
```

## What Gets Saved in `outputs/`

Every stage is saved as an image so I can see what happened (and use them in my
submission):

| File | What it shows |
|------|---------------|
| `1_grayscale.jpg` | The car in grayscale |
| `2_blurred.jpg` | After the blur |
| `3_edges.jpg` | The Canny edges (white outlines) |
| `4_detected_plate.jpg` | Original image with a green box on the plate |
| `5_cropped_plate.jpg` | Just the cropped plate |
| `6_ocr_input.jpg` | The enlarged plate the OCR actually reads |

## Notes on OCR Accuracy & Image Quality

- This works best on a **clear, well-lit, close-up** photo where the plate is
  roughly straight and takes up a decent part of the image.
- The plate crop is **enlarged before OCR**, because small, low-resolution
  characters get misread a lot. Making them bigger really improves accuracy.
- These example plates are Turkish, which have a thin blue strip on the far
  left. That strip can confuse the first digit, so I trim a small slice off the
  left edge before reading.
- OCR can still mix up look-alike characters (like `0`/`O` or `1`/`I`) on
  blurry or angled photos, so a good input image matters more than anything.

## Submission Checklist

- [ ] `alpr.py`
- [ ] `images/car.jpg`
- [ ] `requirements.txt`
- [ ] `outputs/` (the 6 stage images)
- [ ] `README.md`

## License

Released under the MIT License. Free to use for learning and reference.
