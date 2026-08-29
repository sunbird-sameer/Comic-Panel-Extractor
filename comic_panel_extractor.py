#!/usr/bin/env python3
"""
comic_panel_extractor.py

Convert a comic file (PDF, CBZ, or ZIP of images) into its constituent panels.

Usage:
    python comic_panel_extractor.py INPUT_FILE [-o OUTPUT_DIR] [options]

Examples:
    python comic_panel_extractor.py issue01.cbz -o panels/
    python comic_panel_extractor.py issue01.pdf --min-area-frac 0.015 --dpi 200

How it works:
    1. Input is normalized to a list of page images:
         - PDF   -> rendered page-by-page with PyMuPDF
         - CBZ/ZIP -> images extracted in filename order
    2. Each page image is segmented into panels using classic image
       processing (grayscale -> threshold -> gutter detection via
       morphology -> contour extraction), which works well for the common
       case of white/black gutters between rectangular-ish panels.
    3. Panels are cropped, sorted in reading order (top-to-bottom,
       left-to-right, with RTL support for manga), and saved as separate
       image files.

Notes:
    - This uses a classic CV heuristic, not a trained panel-detection model.
      It works well for clean, gutter-separated grids; it can struggle with
      bleed panels, borderless art, or heavily overlapping panels.
    - Tune --min-area-frac / --max-area-frac if pages are split into too
      many tiny fragments or too few panels.
"""

import argparse
import os
import sys
import shutil
import zipfile
import tempfile
from pathlib import Path

import numpy as np
import cv2

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}


# --------------------------------------------------------------------------
# Input normalization: produce a list of (page_index, image_path) in order
# --------------------------------------------------------------------------

def pages_from_pdf(pdf_path, out_dir, dpi=200):
    if fitz is None:
        sys.exit("PyMuPDF (fitz) is required for PDF input. Install with: "
                  "pip install pymupdf")
    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    page_paths = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=matrix)
        out_path = os.path.join(out_dir, f"page_{i+1:04d}.png")
        pix.save(out_path)
        page_paths.append(out_path)
    doc.close()
    return page_paths


def pages_from_zip(zip_path, out_dir):
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist()
                 if Path(n).suffix.lower() in IMAGE_EXTS and not n.endswith("/")]
        names.sort()  # rely on natural/lexical ordering used by most scanners
        page_paths = []
        for i, name in enumerate(names):
            data = zf.read(name)
            ext = Path(name).suffix.lower()
            out_path = os.path.join(out_dir, f"page_{i+1:04d}{ext}")
            with open(out_path, "wb") as f:
                f.write(data)
            page_paths.append(out_path)
    return page_paths


def get_page_images(input_path, work_dir, dpi=200):
    ext = Path(input_path).suffix.lower()
    if ext == ".pdf":
        return pages_from_pdf(input_path, work_dir, dpi=dpi)
    elif ext in (".cbz", ".zip"):
        return pages_from_zip(input_path, work_dir)
    elif ext == ".cbr":
        sys.exit("CBR (RAR) is not supported by this script. Convert to CBZ first.")
    else:
        sys.exit(f"Unsupported input type: {ext}")


# --------------------------------------------------------------------------
# Panel detection
# --------------------------------------------------------------------------

def detect_panels(image_bgr, min_area_frac=0.02, max_area_frac=0.95,
                   gutter_dilate=15, border_pad=2):
    """
    Detect panel bounding boxes in a page image.

    Strategy: identify the "gutter" (background) region by flood-filling
    from the page border, then treat everything else as panel content.
    This is robust to both thin-bordered panels and borderless (bled)
    panels, as long as there's a reasonably uniform-colored gutter.

    Returns a list of (x, y, w, h) boxes in pixel coordinates.
    """
    h_img, w_img = image_bgr.shape[:2]
    page_area = h_img * w_img

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Binarize with Otsu; sign is normalized below.
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure background (gutter) is white (255) and content is black (0):
    # majority of border pixels should be background.
    border_pixels = np.concatenate([
        thresh[0, :], thresh[-1, :], thresh[:, 0], thresh[:, -1]
    ])
    if np.mean(border_pixels) < 127:
        thresh = cv2.bitwise_not(thresh)

    # Flood-fill from all border points that are still background-colored,
    # so we capture the *connected* gutter region even if content touches
    # part of the border. This avoids treating page-edge-bleeding panels
    # as gutter.
    flood_mask = np.zeros((h_img + 2, w_img + 2), dtype=np.uint8)
    gutter = thresh.copy()
    ff_flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    for x in range(0, w_img, max(1, w_img // 50)):
        for y in (0, h_img - 1):
            if gutter[y, x] == 255:
                cv2.floodFill(gutter, flood_mask, (x, y), 128, flags=ff_flags)
    for y in range(0, h_img, max(1, h_img // 50)):
        for x in (0, w_img - 1):
            if gutter[y, x] == 255:
                cv2.floodFill(gutter, flood_mask, (x, y), 128, flags=ff_flags)

    gutter_region = (flood_mask[1:-1, 1:-1] > 0)

    # Panel mask = everything that is NOT connected background gutter.
    panel_mask = np.where(gutter_region, 0, 255).astype(np.uint8)

    # Close small internal gaps (speech bubbles touching gutter, thin
    # borders, anti-aliasing) so each panel becomes one solid blob.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gutter_dilate, gutter_dilate))
    closed = cv2.morphologyEx(panel_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    closed = cv2.dilate(closed, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        frac = area / page_area
        if frac < min_area_frac or frac > max_area_frac:
            continue
        # discard slivers (likely gutter noise / page edge artifacts)
        if w < 0.03 * w_img or h < 0.03 * h_img:
            continue
        x0 = max(0, x - border_pad)
        y0 = max(0, y - border_pad)
        x1 = min(w_img, x + w + border_pad)
        y1 = min(h_img, y + h + border_pad)
        boxes.append((x0, y0, x1 - x0, y1 - y0))

    boxes = _remove_nested_boxes(boxes)

    if not boxes:
        # Fallback: treat the whole page as a single panel
        boxes = [(0, 0, w_img, h_img)]

    return boxes


def _remove_nested_boxes(boxes):
    """Drop boxes that are ~fully contained inside a larger box."""
    def area(b):
        return b[2] * b[3]

    boxes = sorted(boxes, key=area, reverse=True)
    keep = []
    for b in boxes:
        bx, by, bw, bh = b
        contained = False
        for k in keep:
            kx, ky, kw, kh = k
            # intersection
            ix0, iy0 = max(bx, kx), max(by, ky)
            ix1, iy1 = min(bx + bw, kx + kw), min(by + bh, ky + kh)
            iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
            inter = iw * ih
            if inter >= 0.9 * area(b):
                contained = True
                break
        if not contained:
            keep.append(b)
    return keep


def sort_reading_order(boxes, row_tol_frac=0.03, page_height=1000, rtl=False):
    """
    Sort boxes into comic reading order: rows top-to-bottom, and within a
    row left-to-right (or right-to-left for manga/RTL).
    """
    if not boxes:
        return boxes

    row_tol = row_tol_frac * page_height
    # sort by y first
    boxes_sorted = sorted(boxes, key=lambda b: b[1])

    rows = []
    current_row = [boxes_sorted[0]]
    current_y = boxes_sorted[0][1]

    for b in boxes_sorted[1:]:
        if abs(b[1] - current_y) <= row_tol:
            current_row.append(b)
        else:
            rows.append(current_row)
            current_row = [b]
            current_y = b[1]
    rows.append(current_row)

    ordered = []
    for row in rows:
        row_sorted = sorted(row, key=lambda b: b[0], reverse=rtl)
        ordered.extend(row_sorted)

    return ordered


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def process_page(image_path, out_dir, page_num, args):
    image = cv2.imread(image_path)
    if image is None:
        print(f"  [warn] could not read {image_path}, skipping")
        return 0

    boxes = detect_panels(
        image,
        min_area_frac=args.min_area_frac,
        max_area_frac=args.max_area_frac,
        gutter_dilate=args.gutter_dilate,
    )
    boxes = sort_reading_order(
        boxes, page_height=image.shape[0], rtl=args.rtl
    )

    for i, (x, y, w, h) in enumerate(boxes, start=1):
        crop = image[y:y + h, x:x + w]
        out_name = f"page{page_num:04d}_panel{i:02d}.png"
        cv2.imwrite(os.path.join(out_dir, out_name), crop)

    return len(boxes)


def main():
    parser = argparse.ArgumentParser(
        description="Extract comic panels from a PDF, CBZ, or ZIP file."
    )
    parser.add_argument("input", help="Path to input .pdf, .cbz, or .zip file")
    parser.add_argument("-o", "--output", default="panels",
                         help="Output directory for extracted panels (default: panels/)")
    parser.add_argument("--dpi", type=int, default=200,
                         help="Render DPI for PDF pages (default: 200)")
    parser.add_argument("--min-area-frac", type=float, default=0.02,
                         help="Minimum panel area as fraction of page area (default: 0.02)")
    parser.add_argument("--max-area-frac", type=float, default=0.95,
                         help="Maximum panel area as fraction of page area (default: 0.95)")
    parser.add_argument("--gutter-dilate", type=int, default=15,
                         help="Kernel size used to close gutters between panels (default: 15)")
    parser.add_argument("--rtl", action="store_true",
                         help="Right-to-left reading order (e.g. manga)")
    parser.add_argument("--keep-pages", action="store_true",
                         help="Also keep the extracted/rendered full page images")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"Input file not found: {input_path}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        print(f"Extracting pages from {input_path.name} ...")
        page_paths = get_page_images(str(input_path), tmp_dir, dpi=args.dpi)
        if not page_paths:
            sys.exit("No pages/images found in input file.")
        print(f"Found {len(page_paths)} page(s).")

        if args.keep_pages:
            pages_dir = out_dir / "pages"
            pages_dir.mkdir(exist_ok=True)
            for p in page_paths:
                shutil.copy(p, pages_dir / Path(p).name)

        total_panels = 0
        for idx, page_path in enumerate(page_paths, start=1):
            n = process_page(page_path, str(out_dir), idx, args)
            total_panels += n
            print(f"  page {idx}/{len(page_paths)}: {n} panel(s)")

    print(f"\nDone. Extracted {total_panels} panels to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
