#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import colorsys
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import h5py
import numpy as np
from PIL import Image

BOX_SCALE = 2000
DEFAULT_CANVAS_SIZE = 6000
DEFAULT_LINE_WIDTH = 2
DEFAULT_LABEL_FONT_SCALE = 0.45
DEFAULT_LABEL_THICKNESS = 1
KEY_CLASS_COLOR_OVERRIDES = {
    "ship": "#e74c3c",
    "dock": "#f4b400",
    "crane": "#7cb342",
    "tank": "#4fc3f7",
}

try:
    from mmrotate.core import poly2obb_np as _poly2obb_np
except Exception:
    _poly2obb_np = None

try:
    import yaml
except Exception:
    yaml = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize STAR dataset GT OBBs with fixed per-class colors."
    )
    parser.add_argument(
        "--img-dir",
        required=True,
        help="Directory containing STAR images.",
    )
    parser.add_argument(
        "--roidb-file",
        default=None,
        help="Path to STAR-SGG-with-attri.h5. If omitted, infer from img-dir parent.",
    )
    parser.add_argument(
        "--dict-file",
        default=None,
        help="Path to STAR-SGG-dicts-with-attri.json. If omitted, infer from img-dir parent.",
    )
    parser.add_argument(
        "--image-file",
        default=None,
        help="Path to STAR_image_data_v1.json. If omitted, infer from img-dir parent.",
    )
    parser.add_argument(
        "--image-id",
        type=int,
        default=None,
        help="Select one image by image_id.",
    )
    parser.add_argument(
        "--json-index",
        type=int,
        default=None,
        help="Select one image by the original image_file JSON index.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output image path.",
    )
    parser.add_argument(
        "--show-labels",
        action="store_true",
        help="Draw class names on boxes.",
    )
    parser.add_argument(
        "--label-object-indices",
        nargs="*",
        type=int,
        default=None,
        help="Optional global object indices whose class labels should be drawn.",
    )
    parser.add_argument(
        "--label-scope",
        choices=("full", "zoom", "both"),
        default="zoom",
        help="Where to draw labels when --show-labels is enabled.",
    )
    parser.add_argument(
        "--show-legend",
        action="store_true",
        help="Draw class legend.",
    )
    parser.add_argument(
        "--legend-mode",
        choices=("present", "all"),
        default="present",
        help="Legend classes: only classes present in this image, or all dataset classes.",
    )
    parser.add_argument(
        "--with-zoom",
        action="store_true",
        help="Create a full-image + local zoom panel.",
    )
    parser.add_argument(
        "--zoom",
        nargs=4,
        type=int,
        metavar=("X1", "Y1", "X2", "Y2"),
        default=None,
        help="Manual zoom window in image coordinates.",
    )
    parser.add_argument(
        "--zoom-size",
        nargs=2,
        type=int,
        metavar=("W", "H"),
        default=(1600, 1600),
        help="Auto-zoom window size when --with-zoom is enabled and --zoom is not set.",
    )
    parser.add_argument(
        "--coord-frame",
        choices=("loader6000", "image_size"),
        default="loader6000",
        help=(
            "Coordinate recovery mode. For STAR OBB GT, use loader6000: it matches the "
            "dataset loader's global-coordinate logic. image_size additionally rescales "
            "from the 6000 global canvas to the raw image width/height and may misalign "
            "boxes on STAR_img."
        ),
    )
    parser.add_argument(
        "--full-max-size",
        type=int,
        default=0,
        help="Max side length used when rendering the full image panel. 0 disables resize.",
    )
    parser.add_argument(
        "--zoom-max-size",
        type=int,
        default=0,
        help="Max side length used when rendering the zoom panel. 0 disables resize.",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=DEFAULT_LINE_WIDTH,
        help="OBB line width in pixels.",
    )
    parser.add_argument(
        "--font-scale",
        type=float,
        default=DEFAULT_LABEL_FONT_SCALE,
        help="cv2 font scale for labels.",
    )
    parser.add_argument(
        "--present-only",
        action="store_true",
        help="Only draw boxes whose classes appear in the selected image. Kept for explicitness.",
    )
    parser.add_argument(
        "--show-gt-relations",
        action="store_true",
        help="Draw GT predicate edges and export a matching relation text panel.",
    )
    parser.add_argument(
        "--show-instance-tags",
        action="store_true",
        help="Draw relation-linked instance tags such as ship1 and dock1 without requiring visible edges.",
    )
    parser.add_argument(
        "--hide-relation-edges",
        action="store_true",
        help="Keep relation instance tags for document matching, but do not draw relation edges.",
    )
    parser.add_argument(
        "--instance-tag-color-mode",
        choices=("class", "relation"),
        default="relation",
        help="Color mode for relation-linked instance tags. Use class for stable category colors.",
    )
    parser.add_argument(
        "--gt-rel-scope",
        choices=("zoom", "full", "both"),
        default="zoom",
        help="Where to draw GT relation edges.",
    )
    parser.add_argument(
        "--max-relations",
        type=int,
        default=8,
        help="Maximum number of GT relations to display in one figure. 0 means show all.",
    )
    parser.add_argument(
        "--hide-negative-preds",
        action="store_true",
        help="Hide GT predicates whose names start with 'not '.",
    )
    parser.add_argument(
        "--rel-config",
        default=None,
        help="Optional semantic relation config, e.g. configs/semantic_rel_vis/port_groups.json",
    )
    parser.add_argument(
        "--rel-group",
        default=None,
        help="Optional relation group name from --rel-config, e.g. port_ship_dock",
    )
    parser.add_argument(
        "--predicate-name-style",
        choices=("short", "full"),
        default="short",
        help="Use pretty predicate aliases when available, or full predicate names.",
    )
    parser.add_argument(
        "--rel-panel-width",
        type=int,
        default=1100,
        help="Width of the GT relation text panel in pixels.",
    )
    parser.add_argument(
        "--relation-report",
        default=None,
        help=(
            "Optional path to export the selected GT predicates. Supported suffixes: "
            ".md, .txt, .csv, .json. If no suffix is given, .md is used."
        ),
    )
    parser.add_argument(
        "--focus-object-indices",
        nargs="*",
        type=int,
        default=None,
        help="Optional global object whitelist for GT relation/tag/report filtering.",
    )
    parser.add_argument(
        "--focus-relation",
        action="append",
        default=[],
        help=(
            "Optional exact GT relation filter like "
            "'14:ship -> 33:dock | parallelly docked at'. Repeatable."
        ),
    )
    return parser.parse_args()


def resolve_dataset_paths(args: argparse.Namespace) -> Tuple[Path, Path, Path]:
    img_dir = Path(args.img_dir).expanduser().resolve()
    base_dir = img_dir.parent

    roidb_file = Path(args.roidb_file).expanduser().resolve() if args.roidb_file else base_dir / "STAR-SGG-with-attri.h5"
    dict_file = Path(args.dict_file).expanduser().resolve() if args.dict_file else base_dir / "STAR-SGG-dicts-with-attri.json"
    image_file = Path(args.image_file).expanduser().resolve() if args.image_file else base_dir / "STAR_image_data_v1.json"

    missing = [str(p) for p in (roidb_file, dict_file, image_file) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required STAR dataset files are missing:\n  - " + "\n  - ".join(missing)
        )
    if not img_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    return roidb_file, dict_file, image_file


def load_taxonomy(dict_file: Path) -> Tuple[List[str], Dict[int, str], List[str], Dict[int, str]]:
    with dict_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    idx_to_label = data.get("idx_to_label", {})
    if idx_to_label:
        max_idx = max(int(k) for k in idx_to_label.keys())
        classes = [idx_to_label[str(i)] for i in range(1, max_idx + 1)]
    else:
        label_to_idx = data["label_to_idx"]
        classes = [""] * len(label_to_idx)
        for name, idx in label_to_idx.items():
            if idx == 0:
                continue
            classes[idx - 1] = name

    idx_to_predicate = data.get("idx_to_predicate", {})
    if idx_to_predicate:
        max_idx = max(int(k) for k in idx_to_predicate.keys())
        predicates = [idx_to_predicate[str(i)] for i in range(1, max_idx + 1)]
    else:
        predicate_to_idx = data["predicate_to_idx"]
        predicates = [""] * len(predicate_to_idx)
        for name, idx in predicate_to_idx.items():
            if idx == 0:
                continue
            predicates[idx - 1] = name

    return (
        classes,
        {i + 1: name for i, name in enumerate(classes)},
        predicates,
        {i + 1: name for i, name in enumerate(predicates)},
    )


def normalize_name(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def slugify_name(name: str) -> str:
    normalized = normalize_name(name)
    chars = []
    for ch in normalized:
        if ch.isalnum():
            chars.append(ch)
        elif ch in {" ", "-", "/"}:
            chars.append("_")
    slug = "".join(chars)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "item"


def parse_focus_relation_spec(spec: str) -> Tuple[int, int, str]:
    text = str(spec).strip()
    if "|" not in text or "->" not in text:
        raise ValueError(
            f"Invalid focus relation spec '{spec}'. Expected format like "
            "'14:ship -> 33:dock | parallelly docked at'."
        )
    pair_text, predicate_text = text.split("|", 1)
    sub_text, obj_text = pair_text.split("->", 1)
    sub_idx = int(sub_text.split(":", 1)[0].strip())
    obj_idx = int(obj_text.split(":", 1)[0].strip())
    predicate_name = normalize_name(predicate_text)
    if not predicate_name:
        raise ValueError(f"Invalid focus relation spec '{spec}': empty predicate.")
    return sub_idx, obj_idx, predicate_name


def parse_focus_relation_specs(specs: Sequence[str]) -> List[Tuple[int, int, str]]:
    parsed: List[Tuple[int, int, str]] = []
    seen: Set[Tuple[int, int, str]] = set()
    for spec in specs:
        entry = parse_focus_relation_spec(spec)
        if entry in seen:
            continue
        parsed.append(entry)
        seen.add(entry)
    return parsed


def build_alias_map(alias_spec: Optional[dict]) -> Dict[str, str]:
    alias_map: Dict[str, str] = {}
    if not isinstance(alias_spec, dict):
        return alias_map
    for canonical_name, aliases in alias_spec.items():
        canonical_norm = normalize_name(canonical_name)
        alias_map[canonical_norm] = canonical_norm
        if isinstance(aliases, (list, tuple)):
            entries = aliases
        elif aliases is None:
            entries = []
        else:
            entries = [aliases]
        for alias in entries:
            alias_map[normalize_name(alias)] = canonical_norm
    return alias_map


def load_relation_config(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path:
        return {
            "path": None,
            "object_alias_map": {},
            "predicate_alias_map": {},
            "predicate_pretty_map": {},
            "groups_by_name": {},
        }

    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Relation config not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    elif suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise ImportError("PyYAML is required to load YAML relation configs.")
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported relation config suffix: {path.suffix}")

    raw = raw or {}
    pretty_map_raw = raw.get("predicate_pretty_map", {}) or {}
    pretty_map = {
        normalize_name(key): str(value).strip()
        for key, value in pretty_map_raw.items()
    }
    groups = raw.get("groups", []) or []
    groups_by_name = {str(group.get("name")): group for group in groups if group.get("name")}

    return {
        "path": path,
        "object_alias_map": build_alias_map(raw.get("object_aliases", {})),
        "predicate_alias_map": build_alias_map(raw.get("predicate_aliases", {})),
        "predicate_pretty_map": pretty_map,
        "groups_by_name": groups_by_name,
    }


def canonicalize_name(name: str, alias_map: Dict[str, str]) -> str:
    normalized = normalize_name(name)
    return alias_map.get(normalized, normalized)


def is_negative_predicate(predicate_name: str) -> bool:
    return normalize_name(predicate_name).startswith("not ")


def predicate_display_name(
    predicate_name: str,
    pretty_map: Dict[str, str],
    style: str,
) -> str:
    normalized = normalize_name(predicate_name)
    if style == "short":
        pretty = pretty_map.get(normalized)
        if pretty:
            return pretty
        return slugify_name(predicate_name)
    return predicate_name


def relation_matches_group(
    subject_name: str,
    object_name: str,
    predicate_name: str,
    rel_cfg: Dict[str, Any],
    group_name: Optional[str],
) -> bool:
    if not group_name:
        return True

    groups_by_name = rel_cfg.get("groups_by_name", {})
    group = groups_by_name.get(group_name)
    if group is None:
        available = ", ".join(sorted(groups_by_name.keys())) or "<none>"
        raise KeyError(f"Relation group '{group_name}' not found. Available groups: {available}")

    object_alias_map = rel_cfg.get("object_alias_map", {})
    predicate_alias_map = rel_cfg.get("predicate_alias_map", {})

    subject_key = canonicalize_name(subject_name, object_alias_map)
    object_key = canonicalize_name(object_name, object_alias_map)
    predicate_key = canonicalize_name(predicate_name, predicate_alias_map)

    rules = group.get("rules", []) or []
    for rule in rules:
        subject_names = rule.get("subject_names", []) or []
        object_names = rule.get("object_names", []) or []
        predicate_names = rule.get("predicate_names", []) or []

        subject_set = {
            canonicalize_name(name, object_alias_map) for name in subject_names
        } or {subject_key}
        object_set = {
            canonicalize_name(name, object_alias_map) for name in object_names
        } or {object_key}
        predicate_set = {
            canonicalize_name(name, predicate_alias_map) for name in predicate_names
        } or {predicate_key}

        if (
            subject_key in subject_set
            and object_key in object_set
            and predicate_key in predicate_set
        ):
            return True

    return False


def relation_color_bgr(rel_idx: int) -> Tuple[int, int, int]:
    hue = (0.11 + rel_idx * 0.61803398875) % 1.0
    sat = 0.75
    val = 0.95
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return int(round(b * 255)), int(round(g * 255)), int(round(r * 255))


def hex_to_bgr(color_hex: str) -> Tuple[int, int, int]:
    color_hex = color_hex.lstrip("#")
    r = int(color_hex[0:2], 16)
    g = int(color_hex[2:4], 16)
    b = int(color_hex[4:6], 16)
    return b, g, r


def build_fixed_class_colors(classes: Sequence[str]) -> Tuple[Dict[int, Tuple[int, int, int]], Dict[int, str]]:
    colors_bgr: Dict[int, Tuple[int, int, int]] = {}
    colors_hex: Dict[int, str] = {}

    for idx, name in enumerate(classes, start=1):
        override_hex = KEY_CLASS_COLOR_OVERRIDES.get(name.lower())
        if override_hex is not None:
            colors_hex[idx] = override_hex
            colors_bgr[idx] = hex_to_bgr(override_hex)
            continue

        hue = (idx * 0.61803398875) % 1.0
        sat = 0.65
        val = 0.92
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        color_hex = "#{:02x}{:02x}{:02x}".format(int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
        colors_hex[idx] = color_hex
        colors_bgr[idx] = hex_to_bgr(color_hex)

    return colors_bgr, colors_hex


def load_image_meta(image_file: Path) -> List[dict]:
    with image_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def select_image_meta(image_meta: Sequence[dict], image_id: Optional[int], json_index: Optional[int]) -> Tuple[int, dict]:
    if image_id is None and json_index is None:
        raise ValueError("One of --image-id or --json-index must be provided.")
    if image_id is not None and json_index is not None:
        raise ValueError("Use only one of --image-id or --json-index.")

    if json_index is not None:
        if json_index < 0 or json_index >= len(image_meta):
            raise IndexError(f"--json-index out of range: {json_index}")
        return json_index, image_meta[json_index]

    for idx, meta in enumerate(image_meta):
        if int(meta["image_id"]) == int(image_id):
            return idx, meta
    raise KeyError(f"image_id {image_id} not found in image metadata.")


def load_rgb_image(img_dir: Path, meta: dict) -> np.ndarray:
    basename = str(meta["image_id"]).zfill(4) + ".png"
    image_path = img_dir / basename
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    return np.array(Image.open(image_path).convert("RGB"))


def normalize_poly_entry(poly_entry: np.ndarray) -> np.ndarray:
    arr = np.asarray(poly_entry, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    arr = arr.reshape(-1)
    if arr.shape[0] != 8:
        raise ValueError(f"Unexpected polygon shape: {arr.shape}")
    return arr


def poly8_to_obb_le90(poly8: np.ndarray) -> np.ndarray:
    pts = normalize_poly_entry(poly8).reshape(4, 2).astype(np.float32)
    if _poly2obb_np is not None:
        cx, cy, w, h, angle = _poly2obb_np(pts.reshape(-1), "le90")
        return np.array([cx, cy, w, h, angle], dtype=np.float32)

    rect = cv2.minAreaRect(pts)
    (cx, cy), (w, h), angle_deg = rect
    if w <= 0:
        w = 1.0
    if h <= 0:
        h = 1.0
    if w < h:
        w, h = h, w
        angle_deg += 90.0
    angle_rad = math.radians(angle_deg)
    while angle_rad > 0:
        angle_rad -= math.pi / 2.0
    while angle_rad <= -math.pi / 2.0:
        angle_rad += math.pi / 2.0
    return np.array([cx, cy, w, h, angle_rad], dtype=np.float32)


def recover_polygons_and_obbs(
    roidb_file: Path,
    meta_index: int,
    image_w: int,
    image_h: int,
    coord_frame: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(str(roidb_file), "r") as h5:
        first_box = int(h5["img_to_first_box"][meta_index])
        last_box = int(h5["img_to_last_box"][meta_index])
        first_rel = int(h5["img_to_first_rel"][meta_index])
        last_rel = int(h5["img_to_last_rel"][meta_index])
        if first_box < 0 or last_box < first_box:
            return (
                np.zeros((0, 8), dtype=np.float32),
                np.zeros((0, 5), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0, 3), dtype=np.int64),
            )

        labels = h5["labels"][first_box:last_box + 1, 0].astype(np.int64)
        seg_key = f"segmentation_{BOX_SCALE}"
        raw_polys = h5[seg_key][first_box:last_box + 1]
        if first_rel >= 0 and last_rel >= first_rel:
            raw_relations = h5["relationships"][first_rel:last_rel + 1].astype(np.int64)
            raw_predicates = h5["predicates"][first_rel:last_rel + 1, 0].astype(np.int64)
        else:
            raw_relations = np.zeros((0, 2), dtype=np.int64)
            raw_predicates = np.zeros((0,), dtype=np.int64)

    polys = []
    obbs = []
    for raw in raw_polys:
        poly = normalize_poly_entry(raw)
        poly = poly / float(BOX_SCALE) * float(DEFAULT_CANVAS_SIZE)

        if coord_frame == "image_size":
            poly_xy = poly.reshape(4, 2)
            poly_xy[:, 0] *= float(image_w) / float(DEFAULT_CANVAS_SIZE)
            poly_xy[:, 1] *= float(image_h) / float(DEFAULT_CANVAS_SIZE)
            poly = poly_xy.reshape(-1)

        obb = poly8_to_obb_le90(poly)
        polys.append(poly.astype(np.float32))
        obbs.append(obb.astype(np.float32))

    if first_rel >= 0 and last_rel >= first_rel:
        predicates = raw_predicates.astype(np.int64)
        obj_idx = raw_relations.astype(np.int64) - int(first_box)
        relations = np.column_stack((obj_idx, predicates)).astype(np.int64)
    else:
        relations = np.zeros((0, 3), dtype=np.int64)

    return np.stack(polys, axis=0), np.stack(obbs, axis=0), labels, relations


def obb_to_poly(obb: np.ndarray) -> np.ndarray:
    xc, yc, w, h, angle = obb.astype(np.float32)
    corners = np.array(
        [
            [-w / 2.0, -h / 2.0],
            [w / 2.0, -h / 2.0],
            [w / 2.0, h / 2.0],
            [-w / 2.0, h / 2.0],
        ],
        dtype=np.float32,
    )
    cos_t = math.cos(float(angle))
    sin_t = math.sin(float(angle))
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)
    pts = corners @ rot.T
    pts += np.array([xc, yc], dtype=np.float32)
    return pts


def draw_dashed_line(
    image: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 14,
    gap_len: int = 8,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist <= 1e-6:
        return
    vx = (x2 - x1) / dist
    vy = (y2 - y1) / dist
    cursor = 0.0
    while cursor < dist:
        seg_start = cursor
        seg_end = min(cursor + dash_len, dist)
        sx = int(round(x1 + vx * seg_start))
        sy = int(round(y1 + vy * seg_start))
        ex = int(round(x1 + vx * seg_end))
        ey = int(round(y1 + vy * seg_end))
        cv2.line(image, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
        cursor += dash_len + gap_len


def draw_dashed_rect(
    image: np.ndarray,
    rect: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = rect
    draw_dashed_line(image, (x1, y1), (x2, y1), color, thickness)
    draw_dashed_line(image, (x2, y1), (x2, y2), color, thickness)
    draw_dashed_line(image, (x2, y2), (x1, y2), color, thickness)
    draw_dashed_line(image, (x1, y2), (x1, y1), color, thickness)


def label_anchor(poly_xy: np.ndarray) -> Tuple[int, int]:
    idx = int(np.argmin(poly_xy[:, 1]))
    x = int(round(poly_xy[idx, 0]))
    y = int(round(poly_xy[idx, 1]))
    return x, y


def draw_label(
    image: np.ndarray,
    text: str,
    anchor: Tuple[int, int],
    color_bgr: Tuple[int, int, int],
    font_scale: float,
    thickness: int,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = anchor
    x = max(0, x)
    y = max(th + baseline + 2, y)
    box_y1 = max(0, y - th - baseline - 4)
    box_y2 = min(image.shape[0] - 1, y)
    box_x1 = x
    box_x2 = min(image.shape[1] - 1, x + tw + 6)
    cv2.rectangle(image, (box_x1, box_y1), (box_x2, box_y2), color_bgr, -1)
    cv2.putText(
        image,
        text,
        (x + 3, y - baseline - 2),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def fit_image(image: np.ndarray, max_size: int) -> Tuple[np.ndarray, float]:
    if max_size is None or int(max_size) <= 0:
        return image.copy(), 1.0
    h, w = image.shape[:2]
    scale = min(1.0, float(max_size) / float(max(h, w)))
    if scale >= 0.9999:
        return image.copy(), 1.0
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def poly_center(poly8: np.ndarray) -> np.ndarray:
    return normalize_poly_entry(poly8).reshape(4, 2).mean(axis=0)


def draw_boxed_text(
    image_bgr: np.ndarray,
    text: str,
    anchor: Tuple[int, int],
    font_scale: float,
    thickness: int,
    fill_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int],
    border_color: Optional[Tuple[int, int, int]] = None,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = anchor
    x = max(0, int(x))
    y = max(th + baseline + 4, int(y))
    pad_x = 6
    pad_y = 4
    box_x1 = max(0, x)
    box_y1 = max(0, y - th - baseline - pad_y)
    box_x2 = min(image_bgr.shape[1] - 1, x + tw + pad_x * 2)
    box_y2 = min(image_bgr.shape[0] - 1, y + pad_y // 2)
    cv2.rectangle(image_bgr, (box_x1, box_y1), (box_x2, box_y2), fill_color, -1)
    if border_color is not None:
        cv2.rectangle(image_bgr, (box_x1, box_y1), (box_x2, box_y2), border_color, 1)
    cv2.putText(
        image_bgr,
        text,
        (box_x1 + pad_x, box_y2 - baseline - 2),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def build_instance_names(
    relation_entries: Sequence[Dict[str, Any]],
    labels: np.ndarray,
    idx_to_label: Dict[int, str],
) -> Dict[int, str]:
    counters: Dict[str, int] = defaultdict(int)
    object_indices = sorted(
        {
            int(entry["sub_idx"])
            for entry in relation_entries
        }.union(
            {
                int(entry["obj_idx"])
                for entry in relation_entries
            }
        )
    )
    instance_names: Dict[int, str] = {}
    for obj_idx in object_indices:
        class_name = idx_to_label[int(labels[obj_idx])]
        base_name = slugify_name(class_name)
        counters[base_name] += 1
        instance_names[obj_idx] = f"{base_name}{counters[base_name]}"
    return instance_names


def wrap_text_for_panel(
    text: str,
    max_width_px: int,
    font_scale: float,
    thickness: int,
) -> List[str]:
    font = cv2.FONT_HERSHEY_SIMPLEX
    words = text.split()
    if not words:
        return [""]

    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = current + " " + word
        (cand_w, _), _ = cv2.getTextSize(candidate, font, font_scale, thickness)
        if cand_w <= max_width_px:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def build_relation_panel(
    relation_entries: Sequence[Dict[str, Any]],
    panel_width: int,
    panel_title: str,
) -> np.ndarray:
    panel_width = max(640, int(panel_width))
    pad_x = 26
    pad_y = 24
    title_gap = 18
    row_gap = 12
    chip_w = 26
    chip_h = 14
    text_x = pad_x + chip_w + 16
    max_text_w = panel_width - text_x - pad_x
    title_font_scale = 0.72
    title_thickness = 2
    body_font_scale = 0.58
    body_thickness = 1
    line_h = 26

    lines_per_relation: List[List[str]] = []
    for entry in relation_entries:
        line = f"[R{entry['rel_id']}] {entry['subject_inst']} --{entry['predicate_display']}--> {entry['object_inst']}"
        wrapped = wrap_text_for_panel(line, max_text_w, body_font_scale, body_thickness)
        lines_per_relation.append(wrapped)

    header_h = 38
    if relation_entries:
        body_h = 0
        for wrapped in lines_per_relation:
            body_h += max(1, len(wrapped)) * line_h + row_gap
        panel_h = pad_y * 2 + header_h + title_gap + body_h
    else:
        panel_h = 220

    panel = np.full((panel_h, panel_width, 3), 255, dtype=np.uint8)
    cv2.putText(
        panel,
        panel_title,
        (pad_x, pad_y + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        title_font_scale,
        (0, 0, 0),
        title_thickness,
        cv2.LINE_AA,
    )

    if not relation_entries:
        cv2.putText(
            panel,
            "No GT predicates matched the current filters.",
            (pad_x, pad_y + 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )
        return cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)

    cursor_y = pad_y + header_h + title_gap
    for entry, wrapped_lines in zip(relation_entries, lines_per_relation):
        color = tuple(int(v) for v in entry["color_bgr"])
        chip_y = cursor_y + 4
        cv2.rectangle(panel, (pad_x, chip_y), (pad_x + chip_w, chip_y + chip_h), color, -1)
        cv2.rectangle(panel, (pad_x, chip_y), (pad_x + chip_w, chip_y + chip_h), (90, 90, 90), 1)

        for line_idx, line in enumerate(wrapped_lines):
            baseline_y = cursor_y + 16 + line_idx * line_h
            cv2.putText(
                panel,
                line,
                (text_x, baseline_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                body_font_scale,
                (0, 0, 0),
                body_thickness,
                cv2.LINE_AA,
            )
        cursor_y += max(1, len(wrapped_lines)) * line_h + row_gap

    return cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)


def select_gt_relations(
    relations: np.ndarray,
    labels: np.ndarray,
    idx_to_label: Dict[int, str],
    idx_to_predicate: Dict[int, str],
    visible_object_indices: Sequence[int],
    rel_cfg: Dict[str, Any],
    group_name: Optional[str],
    hide_negative_preds: bool,
    predicate_name_style: str,
    max_relations: int,
    focus_object_indices: Optional[Set[int]] = None,
    focus_relation_specs: Optional[Sequence[Tuple[int, int, str]]] = None,
) -> List[Dict[str, Any]]:
    visible_set: Set[int] = {int(idx) for idx in visible_object_indices}
    pretty_map = rel_cfg.get("predicate_pretty_map", {})
    selected: List[Dict[str, Any]] = []
    seen_triplets: Set[Tuple[int, int, int]] = set()
    focus_relation_rank: Dict[Tuple[int, int, str], int] = {}
    if focus_relation_specs:
        focus_relation_rank = {
            (int(sub_idx), int(obj_idx), normalize_name(predicate_name)): rank
            for rank, (sub_idx, obj_idx, predicate_name) in enumerate(focus_relation_specs)
        }

    for rel_triplet in relations:
        sub_idx = int(rel_triplet[0])
        obj_idx = int(rel_triplet[1])
        pred_idx = int(rel_triplet[2])
        if sub_idx not in visible_set or obj_idx not in visible_set:
            continue
        if focus_object_indices is not None:
            if sub_idx not in focus_object_indices or obj_idx not in focus_object_indices:
                continue
        if (sub_idx, obj_idx, pred_idx) in seen_triplets:
            continue

        subject_name = idx_to_label[int(labels[sub_idx])]
        object_name = idx_to_label[int(labels[obj_idx])]
        predicate_name = idx_to_predicate.get(pred_idx, str(pred_idx))
        predicate_name_norm = normalize_name(predicate_name)

        if hide_negative_preds and is_negative_predicate(predicate_name):
            continue
        if not relation_matches_group(subject_name, object_name, predicate_name, rel_cfg, group_name):
            continue
        if focus_relation_rank:
            if (sub_idx, obj_idx, predicate_name_norm) not in focus_relation_rank:
                continue

        selected.append(
            {
                "sub_idx": sub_idx,
                "obj_idx": obj_idx,
                "pred_idx": pred_idx,
                "subject_class": subject_name,
                "object_class": object_name,
                "predicate_name": predicate_name,
                "predicate_display": predicate_display_name(
                    predicate_name,
                    pretty_map,
                    predicate_name_style,
                ),
            }
        )
        seen_triplets.add((sub_idx, obj_idx, pred_idx))
        if max_relations > 0 and len(selected) >= max_relations and not focus_relation_rank:
            break

    if focus_relation_rank:
        selected.sort(
            key=lambda entry: (
                focus_relation_rank.get(
                    (
                        int(entry["sub_idx"]),
                        int(entry["obj_idx"]),
                        normalize_name(entry["predicate_name"]),
                    ),
                    10**9,
                ),
                int(entry["sub_idx"]),
                int(entry["obj_idx"]),
                int(entry["pred_idx"]),
            )
        )
        if max_relations > 0:
            selected = selected[:max_relations]

    instance_names = build_instance_names(selected, labels, idx_to_label)
    for rel_id, entry in enumerate(selected, start=1):
        entry["rel_id"] = rel_id
        entry["subject_inst"] = instance_names[int(entry["sub_idx"])]
        entry["object_inst"] = instance_names[int(entry["obj_idx"])]
        entry["color_bgr"] = relation_color_bgr(rel_id)

    return selected


def draw_relation_overlay(
    image_rgb: np.ndarray,
    panel_polys: np.ndarray,
    panel_index_lookup: Dict[int, int],
    relation_entries: Sequence[Dict[str, Any]],
    line_width: int,
    draw_edges: bool = True,
    draw_instance_tags: bool = True,
    global_labels: Optional[np.ndarray] = None,
    class_colors_bgr: Optional[Dict[int, Tuple[int, int, int]]] = None,
    instance_tag_color_mode: str = "relation",
) -> np.ndarray:
    if not relation_entries:
        return image_rgb.copy()

    image_bgr = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
    if draw_edges:
        pair_groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        for entry in relation_entries:
            sub_idx = int(entry["sub_idx"])
            obj_idx = int(entry["obj_idx"])
            if sub_idx in panel_index_lookup and obj_idx in panel_index_lookup:
                pair_groups[(sub_idx, obj_idx)].append(entry)

        for pair_entries in pair_groups.values():
            num_edges = len(pair_entries)
            for edge_idx, entry in enumerate(pair_entries):
                sub_panel_idx = panel_index_lookup[int(entry["sub_idx"])]
                obj_panel_idx = panel_index_lookup[int(entry["obj_idx"])]
                sub_center = poly_center(panel_polys[sub_panel_idx])
                obj_center = poly_center(panel_polys[obj_panel_idx])
                direction = obj_center - sub_center
                length = float(np.linalg.norm(direction))
                if length < 1e-6:
                    continue
                normal = np.array([-direction[1], direction[0]], dtype=np.float32) / length
                offset = (edge_idx - (num_edges - 1) / 2.0) * 18.0
                start = sub_center + normal * offset
                end = obj_center + normal * offset
                color = tuple(int(v) for v in entry["color_bgr"])
                start_xy = tuple(np.round(start).astype(np.int32).tolist())
                end_xy = tuple(np.round(end).astype(np.int32).tolist())
                cv2.arrowedLine(
                    image_bgr,
                    start_xy,
                    end_xy,
                    color,
                    max(2, int(line_width)),
                    cv2.LINE_AA,
                    tipLength=0.03,
                )

                mid = (start + end) / 2.0 + normal * 8.0
                badge_anchor = (int(round(mid[0] - 18)), int(round(mid[1] - 6)))
                draw_boxed_text(
                    image_bgr,
                    f"R{entry['rel_id']}",
                    badge_anchor,
                    font_scale=0.52,
                    thickness=1,
                    fill_color=(255, 255, 255),
                    text_color=(0, 0, 0),
                    border_color=color,
                )

    if draw_instance_tags:
        instance_label_lookup: Dict[int, str] = {}
        instance_color_lookup: Dict[int, Tuple[int, int, int]] = {}
        for entry in relation_entries:
            sub_idx = int(entry["sub_idx"])
            obj_idx = int(entry["obj_idx"])
            instance_label_lookup[sub_idx] = entry["subject_inst"]
            instance_label_lookup[obj_idx] = entry["object_inst"]
            if instance_tag_color_mode == "relation":
                instance_color_lookup.setdefault(sub_idx, tuple(int(v) for v in entry["color_bgr"]))
                instance_color_lookup.setdefault(obj_idx, tuple(int(v) for v in entry["color_bgr"]))

        used_object_indices = sorted(
            {
                int(entry["sub_idx"])
                for entry in relation_entries
            }.union(
                {
                    int(entry["obj_idx"])
                    for entry in relation_entries
                }
            )
        )
        for obj_idx in used_object_indices:
            if obj_idx not in panel_index_lookup:
                continue
            local_idx = panel_index_lookup[obj_idx]
            poly_xy = np.round(panel_polys[local_idx].reshape(4, 2)).astype(np.int32)
            color = instance_color_lookup.get(obj_idx, (40, 40, 40))
            if instance_tag_color_mode == "class":
                if global_labels is not None and class_colors_bgr is not None:
                    label_id = int(global_labels[obj_idx])
                    color = class_colors_bgr.get(label_id, color)
            draw_boxed_text(
                image_bgr,
                instance_label_lookup[obj_idx],
                label_anchor(poly_xy),
                font_scale=0.56,
                thickness=1,
                fill_color=(255, 255, 255),
                text_color=(0, 0, 0),
                border_color=color,
            )

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def filter_objects_in_rect(polys: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = rect
    keep = []
    for poly in polys:
        poly_xy = poly.reshape(4, 2)
        px1 = float(np.min(poly_xy[:, 0]))
        py1 = float(np.min(poly_xy[:, 1]))
        px2 = float(np.max(poly_xy[:, 0]))
        py2 = float(np.max(poly_xy[:, 1]))
        inter_w = max(0.0, min(px2, x2) - max(px1, x1))
        inter_h = max(0.0, min(py2, y2) - max(py1, y1))
        keep.append((inter_w > 0.0) and (inter_h > 0.0))
    return np.asarray(keep, dtype=bool)


def auto_zoom_rect(polys: np.ndarray, image_w: int, image_h: int, zoom_w: int, zoom_h: int) -> Tuple[int, int, int, int]:
    if polys.shape[0] == 0:
        return (0, 0, min(image_w, zoom_w), min(image_h, zoom_h))

    centers = polys.reshape(-1, 4, 2).mean(axis=1)
    best_score = -1
    best_rect = None
    for center in centers:
        cx, cy = float(center[0]), float(center[1])
        x1 = int(round(cx - zoom_w / 2.0))
        y1 = int(round(cy - zoom_h / 2.0))
        x1 = max(0, min(x1, image_w - zoom_w))
        y1 = max(0, min(y1, image_h - zoom_h))
        x2 = min(image_w, x1 + zoom_w)
        y2 = min(image_h, y1 + zoom_h)
        mask = filter_objects_in_rect(polys, (x1, y1, x2, y2))
        score = int(mask.sum())
        if score > best_score:
            best_score = score
            best_rect = (x1, y1, x2, y2)

    if best_rect is None:
        return (0, 0, min(image_w, zoom_w), min(image_h, zoom_h))
    return best_rect


def draw_obb_scene(
    image_rgb: np.ndarray,
    obbs: np.ndarray,
    polys: np.ndarray,
    labels: np.ndarray,
    idx_to_label: Dict[int, str],
    class_colors_bgr: Dict[int, Tuple[int, int, int]],
    show_labels: bool,
    line_width: int,
    font_scale: float,
    label_thickness: int,
    object_indices: Optional[Sequence[int]] = None,
    label_object_indices: Optional[Set[int]] = None,
) -> np.ndarray:
    image_bgr = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
    if object_indices is None:
        object_indices = list(range(len(labels)))

    for local_idx, (obb, poly8, label) in enumerate(zip(obbs, polys, labels)):
        del obb
        color = class_colors_bgr[int(label)]
        poly_xy = np.round(poly8.reshape(4, 2)).astype(np.int32)
        cv2.polylines(image_bgr, [poly_xy], True, color, line_width, cv2.LINE_AA)
        obj_idx = int(object_indices[local_idx])
        draw_this_label = show_labels and (
            label_object_indices is None or obj_idx in label_object_indices
        )
        if draw_this_label:
            draw_label(
                image_bgr,
                idx_to_label[int(label)],
                label_anchor(poly_xy),
                color,
                font_scale,
                label_thickness,
            )

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def crop_scene(
    image_rgb: np.ndarray,
    polys: np.ndarray,
    labels: np.ndarray,
    rect: Tuple[int, int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = rect
    crop = image_rgb[y1:y2, x1:x2].copy()
    mask = filter_objects_in_rect(polys, rect)
    visible_indices = np.flatnonzero(mask).astype(np.int64)
    crop_polys = polys[mask].copy()
    crop_labels = labels[mask].copy()
    if crop_polys.shape[0] > 0:
        crop_xy = crop_polys.reshape(-1, 4, 2)
        crop_xy[:, :, 0] -= float(x1)
        crop_xy[:, :, 1] -= float(y1)
        crop_polys = crop_xy.reshape(-1, 8)
    crop_obbs = np.stack([poly8_to_obb_le90(poly) for poly in crop_polys], axis=0) if crop_polys.shape[0] > 0 else np.zeros((0, 5), dtype=np.float32)
    return (
        crop,
        crop_polys,
        crop_labels if crop_labels.shape[0] > 0 else np.zeros((0,), dtype=np.int64),
        crop_obbs,
        visible_indices,
    )


def put_text_center(
    image_bgr: np.ndarray,
    text: str,
    center_x: int,
    y_baseline: int,
    font_scale: float = 0.9,
    thickness: int = 2,
    color: Tuple[int, int, int] = (0, 0, 0),
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, _), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = max(0, int(round(center_x - tw / 2.0)))
    cv2.putText(image_bgr, text, (x, y_baseline), font, font_scale, color, thickness, cv2.LINE_AA)


def make_legend_image(
    classes: Sequence[str],
    class_ids: Sequence[int],
    legend_color_hex: Dict[int, str],
) -> np.ndarray:
    if not class_ids:
        return np.full((1, 1, 3), 255, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    swatch_w = 24
    swatch_h = 14
    pad_x = 18
    pad_y = 14
    row_h = 30

    max_text_w = 0
    for class_id in class_ids:
        label = classes[class_id - 1]
        (tw, _), _ = cv2.getTextSize(label, font, font_scale, thickness)
        max_text_w = max(max_text_w, tw)
    item_w = swatch_w + 10 + max_text_w + 18

    if len(class_ids) <= 12:
        ncol = 4
    elif len(class_ids) <= 24:
        ncol = 6
    elif len(class_ids) <= 36:
        ncol = 7
    else:
        ncol = 8
    nrow = int(math.ceil(len(class_ids) / float(ncol)))

    width = pad_x * 2 + item_w * ncol
    height = pad_y * 2 + row_h * nrow
    legend = np.full((height, width, 3), 255, dtype=np.uint8)

    for idx, class_id in enumerate(class_ids):
        row = idx // ncol
        col = idx % ncol
        x = pad_x + col * item_w
        y = pad_y + row * row_h
        color = hex_to_bgr(legend_color_hex[class_id])
        cv2.rectangle(
            legend,
            (x, y + 5),
            (x + swatch_w, y + 5 + swatch_h),
            color,
            -1,
        )
        cv2.rectangle(
            legend,
            (x, y + 5),
            (x + swatch_w, y + 5 + swatch_h),
            (80, 80, 80),
            1,
        )
        cv2.putText(
            legend,
            classes[class_id - 1],
            (x + swatch_w + 10, y + 18),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    return legend


def save_rgb_image(image_rgb: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    pil_img = Image.fromarray(image_rgb)
    if suffix == ".png":
        pil_img.save(str(output_path), compress_level=0)
    elif suffix in {".jpg", ".jpeg"}:
        pil_img.save(str(output_path), quality=100, subsampling=0)
    else:
        pil_img.save(str(output_path))


def poly8_to_point_list(poly8: np.ndarray) -> List[List[float]]:
    pts = normalize_poly_entry(poly8).reshape(4, 2)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]


def poly8_to_compact_str(poly8: np.ndarray) -> str:
    pts = poly8_to_point_list(poly8)
    return "; ".join(f"({x:.2f}, {y:.2f})" for x, y in pts)


def shift_poly8(poly8: np.ndarray, dx: float, dy: float) -> np.ndarray:
    pts = normalize_poly_entry(poly8).reshape(4, 2).copy()
    pts[:, 0] -= float(dx)
    pts[:, 1] -= float(dy)
    return pts.reshape(-1)


def save_relation_report(
    report_path: Path,
    image_id: int,
    rel_scope: str,
    selected_relations: Sequence[Dict[str, Any]],
    polys: np.ndarray,
    zoom_rect: Optional[Tuple[int, int, int, int]],
    rel_group: Optional[str],
    coord_frame: str,
    focus_object_indices: Optional[Sequence[int]] = None,
    focus_relation_specs: Optional[Sequence[str]] = None,
) -> Path:
    report_path = report_path.expanduser().resolve()
    if not report_path.suffix:
        report_path = report_path.with_suffix(".md")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = report_path.suffix.lower()
    header = {
        "image_id": int(image_id),
        "scope": rel_scope,
        "box_coord_frame": coord_frame,
        "zoom_rect": list(zoom_rect) if zoom_rect is not None else None,
        "relation_group": rel_group,
        "num_relations": len(selected_relations),
        "focus_object_indices": None if focus_object_indices is None else [int(v) for v in focus_object_indices],
        "focus_relation_specs": None if focus_relation_specs is None else list(focus_relation_specs),
    }
    rows = []
    for entry in selected_relations:
        subject_poly_global = polys[int(entry["sub_idx"])]
        object_poly_global = polys[int(entry["obj_idx"])]
        subject_poly_zoom = None
        object_poly_zoom = None
        if zoom_rect is not None:
            x1, y1, _, _ = zoom_rect
            subject_poly_zoom = shift_poly8(subject_poly_global, x1, y1)
            object_poly_zoom = shift_poly8(object_poly_global, x1, y1)

        rows.append(
            {
                "rel_id": int(entry["rel_id"]),
                "subject_inst": entry["subject_inst"],
                "subject_class": entry["subject_class"],
                "predicate": entry["predicate_name"],
                "predicate_display": entry["predicate_display"],
                "object_inst": entry["object_inst"],
                "object_class": entry["object_class"],
                "subject_index": int(entry["sub_idx"]),
                "object_index": int(entry["obj_idx"]),
                "predicate_index": int(entry["pred_idx"]),
                "subject_poly_global": poly8_to_point_list(subject_poly_global),
                "object_poly_global": poly8_to_point_list(object_poly_global),
                "subject_poly_global_str": poly8_to_compact_str(subject_poly_global),
                "object_poly_global_str": poly8_to_compact_str(object_poly_global),
                "subject_poly_zoom": None if subject_poly_zoom is None else poly8_to_point_list(subject_poly_zoom),
                "object_poly_zoom": None if object_poly_zoom is None else poly8_to_point_list(object_poly_zoom),
                "subject_poly_zoom_str": None if subject_poly_zoom is None else poly8_to_compact_str(subject_poly_zoom),
                "object_poly_zoom_str": None if object_poly_zoom is None else poly8_to_compact_str(object_poly_zoom),
            }
        )

    if suffix == ".json":
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "meta": header,
                    "relations": rows,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        return report_path

    if suffix == ".csv":
        with report_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "rel_id",
                    "subject_inst",
                    "subject_class",
                    "predicate",
                    "predicate_display",
                    "object_inst",
                    "object_class",
                    "subject_index",
                    "object_index",
                    "predicate_index",
                    "subject_poly_global_str",
                    "object_poly_global_str",
                    "subject_poly_zoom_str",
                    "object_poly_zoom_str",
                ],
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return report_path

    if suffix == ".txt":
        lines = [
            f"image_id: {header['image_id']}",
            f"scope: {header['scope']}",
            f"box_coord_frame: {header['box_coord_frame']}",
            f"zoom_rect: {header['zoom_rect']}",
            f"relation_group: {header['relation_group']}",
            f"num_relations: {header['num_relations']}",
            f"focus_object_indices: {header['focus_object_indices']}",
            f"focus_relation_specs: {header['focus_relation_specs']}",
            "",
        ]
        for row in rows:
            lines.append(
                f"[R{row['rel_id']}] "
                f"{row['subject_inst']} ({row['subject_class']}, idx={row['subject_index']}) "
                f"--{row['predicate']}--> "
                f"{row['object_inst']} ({row['object_class']}, idx={row['object_index']})"
            )
            lines.append(f"  subject_poly_global: {row['subject_poly_global_str']}")
            lines.append(f"  object_poly_global: {row['object_poly_global_str']}")
            if row["subject_poly_zoom_str"] is not None:
                lines.append(f"  subject_poly_zoom: {row['subject_poly_zoom_str']}")
                lines.append(f"  object_poly_zoom: {row['object_poly_zoom_str']}")
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return report_path

    md_lines = [
        f"# GT Predicates Report",
        "",
        f"- image_id: `{header['image_id']}`",
        f"- scope: `{header['scope']}`",
        f"- box_coord_frame: `{header['box_coord_frame']}`",
        f"- zoom_rect: `{header['zoom_rect']}`",
        f"- relation_group: `{header['relation_group']}`",
        f"- num_relations: `{header['num_relations']}`",
        f"- focus_object_indices: `{header['focus_object_indices']}`",
        f"- focus_relation_specs: `{header['focus_relation_specs']}`",
        "",
        "| ID | Subject | S Idx | Predicate | Object | O Idx | Subject Poly Global | Object Poly Global | Subject Poly Zoom | Object Poly Zoom |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        md_lines.append(
            f"| R{row['rel_id']} | "
            f"{row['subject_inst']} ({row['subject_class']}) | "
            f"{row['subject_index']} | "
            f"{row['predicate']} | "
            f"{row['object_inst']} ({row['object_class']}) | "
            f"{row['object_index']} | "
            f"`{row['subject_poly_global_str']}` | "
            f"`{row['object_poly_global_str']}` | "
            f"`{row['subject_poly_zoom_str'] or ''}` | "
            f"`{row['object_poly_zoom_str'] or ''}` |"
        )
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report_path


def compose_figure(
    full_image_rgb: np.ndarray,
    zoom_image_rgb: Optional[np.ndarray],
    relation_panel_rgb: Optional[np.ndarray],
    title: str,
    show_legend: bool,
    legend_mode: str,
    legend_color_hex: Dict[int, str],
    classes: Sequence[str],
    labels_present: Iterable[int],
    output_path: Path,
) -> None:
    pad = 32
    gap = 40
    title_h = 56
    panel_title_h = 34
    bottom_pad = 20

    panels: List[Tuple[str, np.ndarray]] = [
        ("Full Image", cv2.cvtColor(full_image_rgb, cv2.COLOR_RGB2BGR))
    ]
    if zoom_image_rgb is not None:
        panels.append(("Zoom-in (local detail)", cv2.cvtColor(zoom_image_rgb, cv2.COLOR_RGB2BGR)))
    if relation_panel_rgb is not None:
        panels.append(("GT Predicates", cv2.cvtColor(relation_panel_rgb, cv2.COLOR_RGB2BGR)))

    panel_widths = [panel.shape[1] for _, panel in panels]
    panel_heights = [panel.shape[0] for _, panel in panels]
    content_w = sum(panel_widths) + gap * max(0, len(panels) - 1)
    content_h = max(panel_heights)

    legend_img = None
    if show_legend:
        if legend_mode == "all":
            legend_class_ids = list(range(1, len(classes) + 1))
        else:
            legend_class_ids = sorted(set(int(v) for v in labels_present))
        legend_img = make_legend_image(classes, legend_class_ids, legend_color_hex)
    legend_h = 0 if legend_img is None else int(legend_img.shape[0]) + pad

    canvas_w = max(content_w + pad * 2, (legend_img.shape[1] + pad * 2) if legend_img is not None else 0)
    canvas_h = pad + title_h + panel_title_h + content_h + legend_h + bottom_pad
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    put_text_center(canvas, title, canvas_w // 2, pad + 28, font_scale=0.9, thickness=2)

    cursor_x = (canvas_w - content_w) // 2
    content_y = pad + title_h + panel_title_h
    for panel_title, panel_bgr in panels:
        panel_h, panel_w = panel_bgr.shape[:2]
        panel_y = content_y
        canvas[panel_y:panel_y + panel_h, cursor_x:cursor_x + panel_w] = panel_bgr
        put_text_center(
            canvas,
            panel_title,
            cursor_x + panel_w // 2,
            pad + title_h + 24,
            font_scale=0.7,
            thickness=2,
        )
        cursor_x += panel_w + gap

    if legend_img is not None:
        legend_x = (canvas_w - legend_img.shape[1]) // 2
        legend_y = content_y + content_h + pad
        canvas[legend_y:legend_y + legend_img.shape[0], legend_x:legend_x + legend_img.shape[1]] = legend_img

    save_rgb_image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), output_path)


def main() -> None:
    args = parse_args()
    img_dir = Path(args.img_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    roidb_file, dict_file, image_file = resolve_dataset_paths(args)

    if args.coord_frame == "image_size":
        print(
            "[Warn] coord-frame=image_size rescales STAR GT polygons from the loader's "
            "6000 global canvas to raw image width/height. On STAR_img this often causes "
            "box-object misalignment. Prefer --coord-frame loader6000."
        )

    classes, idx_to_label, predicates, idx_to_predicate = load_taxonomy(dict_file)
    del predicates
    class_colors_bgr, class_colors_hex = build_fixed_class_colors(classes)
    rel_cfg = load_relation_config(args.rel_config)
    label_object_indices = None if args.label_object_indices is None else {int(v) for v in args.label_object_indices}
    focus_object_indices = None if args.focus_object_indices is None else {int(v) for v in args.focus_object_indices}
    focus_relation_specs = parse_focus_relation_specs(args.focus_relation)

    image_meta = load_image_meta(image_file)
    meta_index, meta = select_image_meta(image_meta, args.image_id, args.json_index)
    image_rgb = load_rgb_image(img_dir, meta)
    image_h, image_w = image_rgb.shape[:2]

    polys, obbs, labels, relations = recover_polygons_and_obbs(
        roidb_file=roidb_file,
        meta_index=meta_index,
        image_w=image_w,
        image_h=image_h,
        coord_frame=args.coord_frame,
    )

    draw_full_labels = args.show_labels and args.label_scope in {"full", "both"}
    annotated_full = draw_obb_scene(
        image_rgb=image_rgb,
        obbs=obbs,
        polys=polys,
        labels=labels,
        idx_to_label=idx_to_label,
        class_colors_bgr=class_colors_bgr,
        show_labels=draw_full_labels,
        line_width=args.line_width,
        font_scale=args.font_scale,
        label_thickness=DEFAULT_LABEL_THICKNESS,
        object_indices=np.arange(labels.shape[0], dtype=np.int64),
        label_object_indices=label_object_indices,
    )

    zoom_panel = None
    zoom_rect = None
    crop_polys = np.zeros((0, 8), dtype=np.float32)
    crop_labels = np.zeros((0,), dtype=np.int64)
    crop_visible_indices = np.zeros((0,), dtype=np.int64)
    if args.with_zoom:
        if args.zoom is not None:
            x1, y1, x2, y2 = [int(v) for v in args.zoom]
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            zoom_rect = (
                max(0, min(x1, image_w - 1)),
                max(0, min(y1, image_h - 1)),
                max(1, min(x2, image_w)),
                max(1, min(y2, image_h)),
            )
        else:
            zw, zh = int(args.zoom_size[0]), int(args.zoom_size[1])
            zw = max(32, min(zw, image_w))
            zh = max(32, min(zh, image_h))
            zoom_rect = auto_zoom_rect(polys, image_w, image_h, zw, zh)

        full_bgr = cv2.cvtColor(annotated_full, cv2.COLOR_RGB2BGR)
        draw_dashed_rect(full_bgr, zoom_rect, (0, 170, 255), thickness=max(2, args.line_width))
        annotated_full = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2RGB)

        crop_rgb, crop_polys, crop_labels, crop_obbs, crop_visible_indices = crop_scene(
            image_rgb,
            polys,
            labels,
            zoom_rect,
        )
        draw_zoom_labels = args.show_labels and args.label_scope in {"zoom", "both"}
        zoom_panel = draw_obb_scene(
            image_rgb=crop_rgb,
            obbs=crop_obbs,
            polys=crop_polys,
            labels=crop_labels,
            idx_to_label=idx_to_label,
            class_colors_bgr=class_colors_bgr,
            show_labels=draw_zoom_labels,
            line_width=max(2, args.line_width),
            font_scale=max(args.font_scale, 0.5),
            label_thickness=DEFAULT_LABEL_THICKNESS,
            object_indices=crop_visible_indices,
            label_object_indices=label_object_indices,
        )

    relation_panel = None
    relation_report_path = None
    selected_relations: List[Dict[str, Any]] = []
    need_relations = args.show_gt_relations or args.show_instance_tags or (args.relation_report is not None)
    if need_relations:
        full_visible_indices = np.arange(labels.shape[0], dtype=np.int64)
        relation_select_indices = full_visible_indices
        relation_panel_title = "GT Predicates in Full Image"
        if args.with_zoom and args.gt_rel_scope in {"zoom", "both"}:
            relation_select_indices = crop_visible_indices
            relation_panel_title = "GT Predicates in Zoom"

        max_relations = int(args.max_relations)
        if args.rel_group:
            group_cfg = rel_cfg.get("groups_by_name", {}).get(args.rel_group)
            if group_cfg is None:
                available = ", ".join(sorted(rel_cfg.get("groups_by_name", {}).keys())) or "<none>"
                raise KeyError(f"Relation group '{args.rel_group}' not found. Available groups: {available}")
            group_limit = int(group_cfg.get("max_edges_per_panel", max_relations))
            if max_relations > 0 and group_limit > 0:
                max_relations = min(max_relations, group_limit)
            relation_panel_title = f"{relation_panel_title} | {args.rel_group}"

        selected_relations = select_gt_relations(
            relations=relations,
            labels=labels,
            idx_to_label=idx_to_label,
            idx_to_predicate=idx_to_predicate,
            visible_object_indices=relation_select_indices,
            rel_cfg=rel_cfg,
            group_name=args.rel_group,
            hide_negative_preds=args.hide_negative_preds,
            predicate_name_style=args.predicate_name_style,
            max_relations=max_relations,
            focus_object_indices=focus_object_indices,
            focus_relation_specs=focus_relation_specs,
        )

        draw_full_relation_overlay = (args.show_gt_relations and args.gt_rel_scope in {"full", "both"}) or (
            args.show_instance_tags and args.gt_rel_scope in {"full", "both"}
        )
        if draw_full_relation_overlay:
            full_index_lookup = {int(idx): int(idx) for idx in range(polys.shape[0])}
            annotated_full = draw_relation_overlay(
                image_rgb=annotated_full,
                panel_polys=polys,
                panel_index_lookup=full_index_lookup,
                relation_entries=selected_relations,
                line_width=max(2, args.line_width),
                draw_edges=args.show_gt_relations and (not args.hide_relation_edges),
                draw_instance_tags=args.show_gt_relations or args.show_instance_tags,
                global_labels=labels,
                class_colors_bgr=class_colors_bgr,
                instance_tag_color_mode=args.instance_tag_color_mode,
            )

        draw_zoom_relation_overlay = zoom_panel is not None and (
            (args.show_gt_relations and args.gt_rel_scope in {"zoom", "both"})
            or (args.show_instance_tags and args.gt_rel_scope in {"zoom", "both"})
        )
        if draw_zoom_relation_overlay:
            zoom_index_lookup = {
                int(full_idx): int(local_idx)
                for local_idx, full_idx in enumerate(crop_visible_indices.tolist())
            }
            zoom_panel = draw_relation_overlay(
                image_rgb=zoom_panel,
                panel_polys=crop_polys,
                panel_index_lookup=zoom_index_lookup,
                relation_entries=selected_relations,
                line_width=max(2, args.line_width),
                draw_edges=args.show_gt_relations and (not args.hide_relation_edges),
                draw_instance_tags=args.show_gt_relations or args.show_instance_tags,
                global_labels=labels,
                class_colors_bgr=class_colors_bgr,
                instance_tag_color_mode=args.instance_tag_color_mode,
            )

        if args.relation_report is not None:
            relation_report_path = save_relation_report(
                report_path=Path(args.relation_report),
                image_id=int(meta["image_id"]),
                rel_scope=args.gt_rel_scope,
                selected_relations=selected_relations,
                polys=polys,
                zoom_rect=zoom_rect,
                rel_group=args.rel_group,
                coord_frame=args.coord_frame,
                focus_object_indices=None if focus_object_indices is None else sorted(focus_object_indices),
                focus_relation_specs=args.focus_relation,
            )

        if args.show_gt_relations:
            if args.gt_rel_scope == "both" and args.with_zoom:
                relation_panel_title = f"{relation_panel_title} | drawn on full+zoom"
            relation_panel_title = f"{relation_panel_title} | showing {len(selected_relations)}"
            relation_panel = build_relation_panel(
                relation_entries=selected_relations,
                panel_width=args.rel_panel_width,
                panel_title=relation_panel_title,
            )

    if zoom_panel is not None:
        zoom_panel, _ = fit_image(zoom_panel, args.zoom_max_size)

    annotated_full, _ = fit_image(annotated_full, args.full_max_size)

    title = f"STAR GT OBB Visualization | image_id={meta['image_id']}"
    compose_figure(
        full_image_rgb=annotated_full,
        zoom_image_rgb=zoom_panel,
        relation_panel_rgb=relation_panel,
        title=title,
        show_legend=args.show_legend,
        legend_mode=args.legend_mode,
        legend_color_hex=class_colors_hex,
        classes=classes,
        labels_present=labels,
        output_path=output_path,
    )

    print(f"[OK] saved visualization to: {output_path}")
    print(f"[Info] image_id={meta['image_id']}  objects={int(labels.shape[0])}  classes_present={len(set(labels.tolist()))}")
    if need_relations:
        print(f"[Info] gt_relations_total={int(relations.shape[0])}  gt_relations_shown={len(selected_relations)}")
        for entry in selected_relations:
            print(
                f"[GT][R{entry['rel_id']}] "
                f"{entry['subject_inst']} ({entry['subject_class']}) "
                f"--{entry['predicate_name']}--> "
                f"{entry['object_inst']} ({entry['object_class']})"
            )
    if relation_report_path is not None:
        print(f"[OK] saved relation report to: {relation_report_path}")
    if zoom_rect is not None:
        print(f"[Info] zoom_rect={zoom_rect}")


if __name__ == "__main__":
    main()
