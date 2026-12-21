# Local Photo Cleanup

A Streamlit app to scan a local folder for image files, detect exact duplicates and visually similar photos, and safely move selected images into a `_Quarantine` subfolder.

## Features

- Scan local folders for `.jpg`, `.jpeg`, `.png`, and `.webp` images.
- Skip videos and other unsupported file types without errors.
- Detect exact duplicates with MD5 hashing.
- Group visually similar photos using perceptual hashing (`imagehash`).
- Calculate blur scores using OpenCV Laplacian variance.
- Auto-select lower-quality/blurry images and keep the best candidate in each group.
- Show side-by-side previews, selection checkboxes, and estimated MB savings.
- Move selected files safely to `_Quarantine` instead of deleting them.

## Usage

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the app:

```bash
streamlit run streamlit_app.py
```

3. Paste a local folder path in the app, review the groups, and click `Move Selected to Quarantine`.
