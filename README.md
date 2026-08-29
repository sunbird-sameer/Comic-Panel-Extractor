# Comic Panel Extractor

A Python script that splits a comic file (PDF, CBZ, or ZIP of images) into its
individual panels as separate image files.

It uses classic image processing — no ML model required — by flood-filling
the background "gutter" between panels from the page edges, then treating
everything else as panel content.

## Features

- Accepts **PDF**, **CBZ**, or plain **ZIP** (of images) as input
- Works with both white-gutter and black-gutter layouts
- Sorts panels into proper reading order (top-to-bottom, left-to-right)
- Supports **right-to-left** reading order for manga (`--rtl`)
- Tunable detection thresholds for unusual page layouts
- Optionally keeps the full rendered/extracted page images

## Requirements

- Python 3.8+
- [PyMuPDF](https://pypi.org/project/PyMuPDF/) (`fitz`) — for PDF rendering
- [OpenCV](https://pypi.org/project/opencv-python-headless/) — for panel detection
- NumPy

### Install

```bash
pip install pymupdf opencv-python-headless numpy
```

## Usage

```bash
python comic_panel_extractor.py INPUT_FILE [-o OUTPUT_DIR] [options]
```

### Examples

```bash
# Extract panels from a CBZ into ./panels/
python comic_panel_extractor.py issue01.cbz -o panels/

# Extract panels from a PDF at higher render resolution
python comic_panel_extractor.py issue01.pdf --dpi 300

# Manga (right-to-left reading order)
python comic_panel_extractor.py manga_ch01.cbz -o panels/ --rtl

# Keep the source page images alongside the extracted panels
python comic_panel_extractor.py issue01.pdf -o panels/ --keep-pages
```

## Output

Panels are saved as PNGs named:

```
page0001_panel01.png
page0001_panel02.png
page0002_panel01.png
...
```

Numbering follows page order, then reading order within each page.

If `--keep-pages` is used, the full page images are saved under
`OUTPUT_DIR/pages/`.

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `-o`, `--output` | `panels` | Output directory for extracted panels |
| `--dpi` | `200` | Render resolution for PDF pages |
| `--min-area-frac` | `0.02` | Minimum panel size as a fraction of page area — raise this to discard tiny false-positive fragments |
| `--max-area-frac` | `0.95` | Maximum panel size as a fraction of page area — lower this to discard near-full-page false positives |
| `--gutter-dilate` | `15` | Kernel size (px) used to close small internal gaps (e.g. speech bubbles touching a panel edge). Increase if panels are being split incorrectly; decrease if separate panels are being merged into one |
| `--rtl` | off | Sort panels right-to-left within each row (for manga) |
| `--keep-pages` | off | Also save the full extracted/rendered page images |

## How It Works

1. **Input normalization**
   - **PDF** — each page is rendered to an image with PyMuPDF at the given DPI.
   - **CBZ/ZIP** — image files inside the archive are extracted in sorted
     filename order.

2. **Panel detection** (per page)
   - Convert to grayscale and binarize with Otsu thresholding.
   - Flood-fill the background starting from points along the page border,
     capturing the connected "gutter" region — this works regardless of
     whether the gutter is black or white.
   - Everything *not* part of the connected gutter is treated as panel
     content.
   - Morphological closing merges small internal gaps (thin borders,
     text/art touching edges) so each panel forms a single solid region.
   - Contours are extracted, filtered by size (`--min-area-frac` /
     `--max-area-frac`), and nested/duplicate boxes are removed.

3. **Reading order**
   - Panels are grouped into rows based on vertical position.
   - Within each row, panels are sorted left-to-right (or right-to-left
     with `--rtl`).

4. **Export**
   - Each detected panel is cropped from the original page image and saved
     as its own PNG file.

## Limitations

- This is a heuristic, not a trained panel-segmentation model. It works
  well for typical grid layouts with clear gutters, but may struggle with:
  - Borderless / bleeding panels with no gutter at all
  - Heavily overlapping or diagonal panel layouts
  - Panels with busy art touching the page edge
- CBR (RAR-based comic archives) is **not** supported — convert to CBZ
  first (e.g. by re-zipping the extracted images).
- If detection is off for a particular book, try adjusting
  `--min-area-frac`, `--max-area-frac`, and `--gutter-dilate` before
  falling back to manual cropping.

## License

Use freely and modify as needed for your own projects.
