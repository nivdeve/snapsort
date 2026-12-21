import hashlib
import io
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2
import imagehash
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi"}
MAX_IMAGE_WARNING = 1200
PREVIEW_LIMIT = 50


def selection_key(path: Path) -> str:
    return f"select_{hashlib.md5(str(path).encode('utf-8')).hexdigest()}"


def is_selected(path: Path, default: bool) -> bool:
    key = selection_key(path)
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def render_preview_gallery(image_info_list: List["ImageInfo"], limit: int = PREVIEW_LIMIT, dev_mode: bool = False) -> None:
    if not image_info_list:
        st.info("No images available for gallery preview.")
        return

    st.subheader(f"Preview gallery — first {min(limit, len(image_info_list))} images")
    grid_cols = st.columns(5)
    for idx, info in enumerate(image_info_list[:limit]):
        col = grid_cols[idx % len(grid_cols)]
        with col:
            # Quick pre-check for placeholder/empty files
            try:
                size_bytes = info.path.stat().st_size
            except Exception:
                size_bytes = -1

            if size_bytes == 0:
                col.write(info.display_name)
                col.write("(file not available locally — make available offline to preview)")
                continue

            last_exc = None
            # Try reading file bytes first
            try:
                data = info.path.read_bytes()
                if data:
                    img = Image.open(io.BytesIO(data))
                    img = img.convert("RGB")
                    img.thumbnail((200, 200))
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    buf.seek(0)
                    col.image(buf.getvalue(), caption=f"{info.display_name}\n{info.width}×{info.height}\n{info.size_mb:.2f} MB", use_container_width=True)
                    continue
            except Exception as ex:
                last_exc = f"bytes->PIL: {ex.__class__.__name__}: {ex}"

            # Try opening directly with PIL
            try:
                with Image.open(info.path) as preview:
                    preview = preview.convert("RGB")
                    preview.thumbnail((200, 200))
                    buf = io.BytesIO()
                    preview.save(buf, format="PNG")
                    buf.seek(0)
                    col.image(buf.getvalue(), caption=f"{info.display_name}\n{info.width}×{info.height}\n{info.size_mb:.2f} MB", use_container_width=True)
                    continue
            except Exception as ex:
                last_exc = f"PIL->open path: {ex.__class__.__name__}: {ex}"

            # Temp-copy fallback: write bytes to a local temp file and try opening
            try:
                import tempfile
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=info.path.suffix) as tmp:
                        tmp.write(info.path.read_bytes())
                        tmp.flush()
                        tmp_path = Path(tmp.name)
                    with Image.open(tmp_path) as tmp_img:
                        tmp_img = tmp_img.convert("RGB")
                        tmp_img.thumbnail((200, 200))
                        buf = io.BytesIO()
                        tmp_img.save(buf, format="PNG")
                        buf.seek(0)
                        col.image(buf.getvalue(), caption=f"{info.display_name}\n{info.width}×{info.height}\n{info.size_mb:.2f} MB", use_container_width=True)
                        continue
                finally:
                    try:
                        if tmp_path and tmp_path.exists():
                            tmp_path.unlink()
                    except Exception:
                        pass
            except Exception:
                pass

            # Final fallback: let Streamlit try the path
            try:
                col.image(str(info.path), caption=info.display_name, use_container_width=True)
            except Exception as ex:
                last_exc = last_exc or f"st.image(path): {ex.__class__.__name__}: {ex}"
                col.write(info.display_name)

            if dev_mode and last_exc:
                col.caption(f"Preview error: {last_exc}")


def run_preview_diagnostics(image_info_list: List[ImageInfo]) -> List[Dict[str, str]]:
    """
    Try multiple preview approaches for each image and capture any exceptions.
    Returns a list of dicts with diagnostic info for display in the UI.
    """
    results: List[Dict[str, str]] = []
    for info in image_info_list:
        row: Dict[str, str] = {
            "path": str(info.path),
            "size_bytes": str(info.size_bytes),
            "read_bytes": "ok",
            "pil_open_bytes": "ok",
            "pil_open_path": "ok",
            "st_image_path": "ok",
            "error": "",
        }

        # read bytes
        try:
            data = info.path.read_bytes()
            if not data:
                row["read_bytes"] = "empty"
        except Exception as ex:
            row["read_bytes"] = f"error: {ex.__class__.__name__}: {ex}"
            row["error"] = row["read_bytes"]

        # try PIL from bytes
        if row["read_bytes"].startswith("error") is False and row["read_bytes"] != "empty":
            try:
                Image.open(io.BytesIO(data)).verify()
                row["pil_open_bytes"] = "ok"
            except Exception as ex:
                row["pil_open_bytes"] = f"error: {ex.__class__.__name__}: {ex}"
                row["error"] = row["error"] or row["pil_open_bytes"]

        # try PIL from path
        try:
            Image.open(info.path).verify()
            row["pil_open_path"] = "ok"
        except Exception as ex:
            row["pil_open_path"] = f"error: {ex.__class__.__name__}: {ex}"
            row["error"] = row["error"] or row["pil_open_path"]

        # let Streamlit try the path (we don't actually render, just test if it can read)
        try:
            _ = info.path.exists()
            row["st_image_path"] = "exists" if info.path.exists() else "missing"
        except Exception as ex:
            row["st_image_path"] = f"error: {ex.__class__.__name__}: {ex}"
            row["error"] = row["error"] or row["st_image_path"]

        # include a small prefix of bytes for manual inspection
        try:
            prefix = info.path.read_bytes()[:64]
            row["first_bytes_hex"] = prefix.hex()
        except Exception:
            row["first_bytes_hex"] = ""

        results.append(row)

    return results


@dataclass
class ImageInfo:
    path: Path
    md5: str
    phash: imagehash.ImageHash
    blur_score: float
    width: int
    height: int
    size_bytes: int

    @property
    def resolution(self) -> int:
        return self.width * self.height

    @property
    def quality_score(self) -> float:
        resolution_score = math.log1p(self.resolution)
        return self.blur_score * 0.7 + resolution_score * 0.3

    @property
    def display_name(self) -> str:
        return self.path.name

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 ** 2)


@st.cache_data
def scan_image_paths(folder: Path) -> List[Path]:
    image_paths: List[Path] = []
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in IMAGE_EXTS:
            image_paths.append(path)
    return sorted(image_paths)


@st.cache_data
def compute_md5(path: Path) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_phash_from_image(image: Image.Image) -> imagehash.ImageHash:
    try:
        return imagehash.phash(image)
    except Exception:
        return imagehash.ImageHash(np.zeros((8, 8), dtype=bool))


@st.cache_data
def compute_image_info(paths: List[Path]) -> List[ImageInfo]:
    info_list: List[ImageInfo] = []
    for path in paths:
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                width, height = img.size
                blur = compute_blur(img)
                phash = compute_phash_from_image(img)
        except (UnidentifiedImageError, OSError):
            continue

        info_list.append(
            ImageInfo(
                path=path,
                md5=compute_md5(path),
                phash=phash,
                blur_score=blur,
                width=width,
                height=height,
                size_bytes=path.stat().st_size,
            )
        )
    return info_list


def compute_blur(image: Image.Image) -> float:
    np_image = np.array(image)
    if np_image.ndim == 3 and np_image.shape[2] == 3:
        gray = cv2.cvtColor(np_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = np_image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class DisjointSet:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def group_exact_duplicates(image_info: List[ImageInfo]) -> List[List[ImageInfo]]:
    duplicates: Dict[str, List[ImageInfo]] = {}
    for info in image_info:
        duplicates.setdefault(info.md5, []).append(info)
    return [group for group in duplicates.values() if len(group) > 1]


def group_similar_images(image_info: List[ImageInfo], threshold: int) -> List[List[ImageInfo]]:
    if threshold <= 0 or len(image_info) < 2:
        return []

    # Use only one representative per exact duplicate set when grouping similar images.
    md5_groups: Dict[str, ImageInfo] = {}
    for info in image_info:
        if info.md5 not in md5_groups or info.quality_score > md5_groups[info.md5].quality_score:
            md5_groups[info.md5] = info

    reps = list(md5_groups.values())
    if len(reps) < 2:
        return []

    ds = DisjointSet(len(reps))
    for i in range(len(reps)):
        for j in range(i + 1, len(reps)):
            distance = reps[i].phash - reps[j].phash
            if distance <= threshold:
                ds.union(i, j)

    grouped: Dict[int, List[ImageInfo]] = {}
    for index, rep in enumerate(reps):
        root = ds.find(index)
        grouped.setdefault(root, []).append(rep)

    return [group for group in grouped.values() if len(group) > 1]


def auto_select_group(group: List[ImageInfo], strictness: float = 0.2) -> Dict[str, bool]:
    """
    Recommend selections for a group. Returns a dict mapping selection_key -> bool (True means mark for quarantine).
    `strictness` is the relative quality delta required to mark an item for quarantine. Higher = stricter (fewer items selected).
    """
    best = max(group, key=lambda item: (item.quality_score, item.blur_score, item.resolution))
    recommendations: Dict[str, bool] = {}
    best_score = best.quality_score if best.quality_score != 0 else 1.0
    for item in group:
        if item.path == best.path:
            recommendations[selection_key(item.path)] = False
            continue
        diff = (best_score - item.quality_score) / best_score
        # select (quarantine) this item only if it's meaningfully worse than best
        recommendations[selection_key(item.path)] = diff >= strictness
    return recommendations


def ensure_selection_state(path: Path, default: bool) -> bool:
    key = f"selected_{str(path)}"
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def make_quarantine_path(target_folder: Path, original: Path) -> Path:
    quarantine_dir = target_folder / "_Quarantine"
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    candidate = quarantine_dir / original.name
    counter = 1
    while candidate.exists():
        candidate = quarantine_dir / f"{original.stem}_{counter}{original.suffix}"
        counter += 1
    return candidate


def move_selected_to_quarantine(selected_paths: List[Path], base_folder: Path) -> int:
    moved_count = 0
    for path in selected_paths:
        try:
            destination = make_quarantine_path(base_folder, path)
            shutil.move(str(path), str(destination))
            moved_count += 1
        except Exception:
            continue
    return moved_count


def render_group(group: List[ImageInfo], group_label: str, blur_threshold: float) -> None:
    # auto-select strictness from slider
    strict_pct = float(st.session_state.get("auto_select_percent", 20))
    strictness = max(0.0, min(1.0, strict_pct / 100.0))
    recommended = auto_select_group(group, strictness=strictness)
    # compute potential MB savings (sum of all except best)
    best = max(group, key=lambda item: (item.quality_score, item.blur_score, item.resolution))
    total_mb = sum(item.size_mb for item in group)
    savings_mb = total_mb - best.size_mb
    container = st.expander(f"{group_label} ({len(group)} items) — potential savings: {savings_mb:.2f} MB")
    with container:
        dev_mode = bool(st.session_state.get("dev_mode", False))
        # Group-level actions
        action_cols = st.columns([1, 1, 1])
        import hashlib as _hashlib
        instance_suffix = _hashlib.md5(group_label.encode("utf-8")).hexdigest()[:8]

        if action_cols[0].button("Select all in group", key=f"select_all_{group_label}"):
            for it in group:
                st.session_state[selection_key(it.path)] = True
                st.session_state[f"{selection_key(it.path)}__{instance_suffix}"] = True
        if action_cols[1].button("Clear selection in group", key=f"clear_all_{group_label}"):
            for it in group:
                st.session_state[selection_key(it.path)] = False
                st.session_state[f"{selection_key(it.path)}__{instance_suffix}"] = False
        if action_cols[2].button("Select all except best", key=f"select_except_best_{group_label}"):
            for it in group:
                val = (it.path != best.path)
                st.session_state[selection_key(it.path)] = val
                st.session_state[f"{selection_key(it.path)}__{instance_suffix}"] = val

        for info in sorted(group, key=lambda item: item.quality_score, reverse=True):
            caption = []
            if info.blur_score < blur_threshold:
                caption.append(f"Blurry ({info.blur_score:.1f})")
            caption.append(f"{info.width}×{info.height}")
            caption.append(f"{info.size_mb:.2f} MB")
            caption_text = " — ".join(caption)
            key = selection_key(info.path)
            # recommended may not contain every key in edge cases
            recommended_default = recommended.get(key, False)
            selected = is_selected(info.path, recommended_default)

            cols = st.columns([1, 2, 2])
            with cols[0]:
                # Create a per-instance unique widget key using the group label
                import hashlib as _hashlib

                instance_suffix = _hashlib.md5(group_label.encode("utf-8")).hexdigest()[:8]
                widget_key = f"{selection_key(info.path)}__{instance_suffix}"
                checked = st.checkbox("Move to Quarantine", value=selected, key=widget_key)
                # synchronize into a stable session-state entry used elsewhere
                st.session_state[selection_key(info.path)] = checked
            with cols[1]:
                st.write(info.display_name)
                st.write(caption_text)
            with cols[2]:
                preview_shown = False
                last_exc = None
                # Quick pre-check for placeholder/empty files
                try:
                    size_bytes = info.path.stat().st_size
                except Exception:
                    size_bytes = -1

                if size_bytes == 0:
                    st.write("(file not available locally — make available offline to preview)")
                    preview_shown = False
                else:
                    # Preferred: open with PIL, resize, and send bytes to Streamlit
                    # Try reading bytes first (helps when direct PIL open fails)
                    try:
                        data = info.path.read_bytes()
                        if data:
                            img = Image.open(io.BytesIO(data))
                            img = img.convert("RGB")
                            img.thumbnail((320, 320))
                            buf = io.BytesIO()
                            img.save(buf, format="PNG")
                            buf.seek(0)
                            st.image(buf.getvalue(), caption=None, use_container_width=True)
                            preview_shown = True
                        else:
                            preview_shown = False
                    except Exception as ex:
                        last_exc = f"bytes->PIL: {ex.__class__.__name__}: {ex}"
                        preview_shown = False

                    # Next try opening directly
                    if not preview_shown:
                        try:
                            with Image.open(info.path) as img:
                                img = img.convert("RGB")
                                img.thumbnail((320, 320))
                                buf = io.BytesIO()
                                img.save(buf, format="PNG")
                                buf.seek(0)
                                st.image(buf.getvalue(), caption=None, use_container_width=True)
                                preview_shown = True
                        except Exception as ex:
                            last_exc = last_exc or f"PIL->open path: {ex.__class__.__name__}: {ex}"
                            preview_shown = False

                    # Temp-copy fallback: copy bytes to a local temp file and try
                    if not preview_shown:
                        try:
                            import tempfile
                            tmp_path = None
                            try:
                                with tempfile.NamedTemporaryFile(delete=False, suffix=info.path.suffix) as tmp:
                                    tmp.write(info.path.read_bytes())
                                    tmp.flush()
                                    tmp_path = Path(tmp.name)
                                with Image.open(tmp_path) as img:
                                    img = img.convert("RGB")
                                    img.thumbnail((320, 320))
                                    buf = io.BytesIO()
                                    img.save(buf, format="PNG")
                                    buf.seek(0)
                                    st.image(buf.getvalue(), caption=None, use_container_width=True)
                                    preview_shown = True
                            finally:
                                try:
                                    if tmp_path and tmp_path.exists():
                                        tmp_path.unlink()
                                except Exception:
                                    pass
                        except Exception as ex:
                            last_exc = last_exc or f"temp-copy: {ex.__class__.__name__}: {ex}"
                            preview_shown = False

                    # Final fallback: let Streamlit try the path
                    if not preview_shown:
                        try:
                            st.image(str(info.path), caption=None, use_container_width=True)
                            preview_shown = True
                        except Exception as ex:
                            last_exc = last_exc or f"st.image(path): {ex.__class__.__name__}: {ex}"
                            preview_shown = False

                if not preview_shown:
                    st.write("Unable to preview image")
                    if dev_mode and last_exc:
                        st.caption(f"Preview error: {last_exc}")


def main() -> None:
    st.set_page_config(page_title="Local Photo Cleanup", layout="wide")
    st.title("Local Photo Cleanup")
    st.write(
        "Paste a local folder path containing your photos, review duplicates and similar shots, and move selected files into a safe `_Quarantine` folder."
    )

    folder_input = st.text_input("Local folder path", value="", placeholder="C:\\Users\\you\\Pictures\\MyAlbum")
    similarity_threshold = st.slider("Similarity threshold", 0, 64, 16)
    blur_threshold = st.slider("Blur detection threshold", 0.0, 200.0, 45.0)
    st.caption("Blur score below this threshold is flagged as blurry. Lower values mean sharper images; higher values flag more images.")
    auto_select_percent = st.slider("Auto-select strictness (%)", 0, 100, 20)
    st.caption("Higher values make auto-selection stricter: only items clearly worse than the best are pre-selected for quarantine.")
    view_mode = st.radio(
        "Review mode",
        ["Exact duplicates", "Similar photos", "Blurry images", "Gallery", "All"],
        horizontal=True,
    )
    dev_mode = st.checkbox("Developer mode", value=False, key="dev_mode")

    if not folder_input:
        st.info("Enter a local folder path to begin scanning images.")
        return

    folder = Path(folder_input).expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        st.error("Path does not exist or is not a directory.")
        return

    image_paths = scan_image_paths(folder)
    if not image_paths:
        st.warning("No supported image files found in this folder.")
        return

    st.info(f"Found {len(image_paths)} supported image file(s) in this folder and its subfolders.")
    if len(image_paths) > MAX_IMAGE_WARNING:
        st.warning(
            "This folder contains a large number of images. Analysis may take several minutes. "
            "If you want faster results, try a smaller subfolder or a narrower selection."
        )

    with st.spinner("Computing image hashes and blur scores..."):
        image_info_list = compute_image_info(image_paths)

    st.success(f"Analyzed {len(image_info_list)} images successfully.")
    duplicate_groups = group_exact_duplicates(image_info_list)
    similar_groups = group_similar_images(image_info_list, similarity_threshold)
    blurry_images = [info for info in image_info_list if info.blur_score < blur_threshold]

    st.markdown(
        f"**Detected:** {len(duplicate_groups)} duplicate group(s), {len(similar_groups)} similar group(s), {len(blurry_images)} blurry image(s)."
    )

    if view_mode == "Gallery":
        render_preview_gallery(image_info_list, dev_mode=dev_mode)

    # Diagnostic controls (developer only)
    if dev_mode:
        if st.button("Run preview diagnostics"):
            with st.spinner("Running preview diagnostics on files..."):
                diag = run_preview_diagnostics(image_info_list)
            # show summary and details
            errors = [r for r in diag if r.get("error")]
            st.markdown(f"**Diagnostics:** {len(diag)} files checked, {len(errors)} had errors.")
            st.dataframe(diag)

        # Debug: render a single image as a raw data-URI to test browser rendering
        if st.button("Show sample as data URI"):
            sample = None
            for info in image_info_list:
                try:
                    data = info.path.read_bytes()
                    if data:
                        sample = (info, data)
                        break
                except Exception:
                    continue

            if sample is None:
                st.error("No readable image bytes found to test.")
            else:
                info, data = sample
                import base64

                b64 = base64.b64encode(data).decode("ascii")
                mime = "image/png"
                # try to detect JPEG signature
                if data[:2] == b"\xff\xd8":
                    mime = "image/jpeg"

                data_uri = f"data:{mime};base64,{b64}"
                st.markdown("**Data-URI sample (renders directly in browser):**")
                st.markdown(f'<img src="{data_uri}" style="max-width:320px;"/>', unsafe_allow_html=True)
                st.write(f"Path: {info.path}")
                st.write(f"Bytes: {len(data)}")

    displayed_images: List[ImageInfo] = []
    if view_mode == "Exact duplicates" or view_mode == "All":
        displayed_images.extend([info for group in duplicate_groups for info in group])
    if view_mode == "Similar photos" or view_mode == "All":
        displayed_images.extend([info for group in similar_groups for info in group])
    if view_mode == "Blurry images" or view_mode == "All":
        displayed_images.extend(blurry_images)
    if view_mode == "Gallery":
        displayed_images = image_info_list[:PREVIEW_LIMIT]

    if view_mode != "Gallery":
        action_cols = st.columns([1, 1, 1])
        if action_cols[0].button("Select all shown"):
            for info in displayed_images:
                st.session_state[selection_key(info.path)] = True
        if action_cols[1].button("Clear selection shown"):
            for info in displayed_images:
                st.session_state[selection_key(info.path)] = False
        if action_cols[2].button("Select all except best per group"):
            # apply to duplicate and similar groups that are visible under current view
            import hashlib as _hashlib

            groups_to_apply: List[List[ImageInfo]] = []
            if view_mode in ["Exact duplicates", "All"]:
                groups_to_apply.extend(duplicate_groups)
            if view_mode in ["Similar photos", "All"]:
                groups_to_apply.extend(similar_groups)

            for group in groups_to_apply:
                if not group:
                    continue
                best = max(group, key=lambda item: (item.quality_score, item.blur_score, item.resolution))
                # compute instance suffix for this group label so per-widget keys update too
                # we don't know the exact group_label text here, but the same hash function and group order
                # will produce the same suffix used when rendering groups (hash of group label string).
                # To be safe, build a representative label from group contents
                group_label = f"group_{_hashlib.md5((str(group[0].path) + str(len(group))).encode('utf-8')).hexdigest()[:8]}"
                instance_suffix = _hashlib.md5(group_label.encode("utf-8")).hexdigest()[:8]
                for it in group:
                    val = (it.path != best.path)
                    st.session_state[selection_key(it.path)] = val
                    # update per-widget key if present
                    st.session_state[f"{selection_key(it.path)}__{instance_suffix}"] = val

    total_recommended_mb = 0.0
    selected_paths: List[Path] = []

    if view_mode in ["Exact duplicates", "All"] and duplicate_groups:
        st.subheader("Exact duplicates")
        for idx, group in enumerate(duplicate_groups, start=1):
            group_label = f"Duplicate group {idx}"
            render_group(group, group_label, blur_threshold)

    if view_mode in ["Similar photos", "All"] and similar_groups:
        st.subheader("Similar photos")
        for idx, group in enumerate(similar_groups, start=1):
            group_label = f"Similar group {idx}"
            render_group(group, group_label, blur_threshold)

    if view_mode in ["Blurry images", "All"] and blurry_images:
        st.subheader("Blurry images")
        for info in sorted(blurry_images, key=lambda x: x.blur_score):
            group_label = f"Blurry image: {info.display_name}"
            render_group([info], group_label, blur_threshold)

    for info in image_info_list:
        if is_selected(info.path, False):
            selected_paths.append(info.path)
            total_recommended_mb += info.size_mb

    st.markdown(f"### Selected for quarantine: {len(selected_paths)} files ({total_recommended_mb:.2f} MB)")
    move_button = st.button("Move Selected to Quarantine")
    if move_button:
        if not selected_paths:
            st.warning("No files are selected for quarantine.")
        else:
            moved_count = move_selected_to_quarantine(selected_paths, folder)
            if moved_count > 0:
                st.success(f"Moved {moved_count} file(s) to `{folder / '_Quarantine'}`.")
                if hasattr(st, "experimental_rerun"):
                    st.experimental_rerun()
                else:
                    st.info("Refresh the page or change a setting to refresh the scan results.")
            else:
                st.error("Failed to move selected files. Check file permissions and try again.")

    st.info(
        "This app never deletes files permanently. Selected items are moved into a `_Quarantine` folder inside the chosen folder."
    )


if __name__ == "__main__":
    main()
