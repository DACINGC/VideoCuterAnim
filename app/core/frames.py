"""透明度清理、统一画布、像素化。"""

from __future__ import annotations

from typing import Iterable, Literal

import cv2
import numpy as np

AlignMode = Literal["bottom_center", "center", "keep_position"]
BBox = tuple[int, int, int, int]


def apply_crop(bgr: np.ndarray, crop: BBox | None) -> np.ndarray:
    if not crop:
        return bgr
    x, y, w, h = crop
    ih, iw = bgr.shape[:2]
    x = int(np.clip(x, 0, max(0, iw - 1)))
    y = int(np.clip(y, 0, max(0, ih - 1)))
    w = int(np.clip(w, 1, iw - x))
    h = int(np.clip(h, 1, ih - y))
    return bgr[y : y + h, x : x + w]


def feather_alpha(rgba: np.ndarray, feather: int) -> np.ndarray:
    if feather <= 0:
        return rgba
    out = rgba.copy()
    k = int(feather) * 2 + 1
    out[:, :, 3] = cv2.GaussianBlur(out[:, :, 3], (k, k), 0)
    return out


def clean_alpha(
    rgba: np.ndarray,
    min_alpha: int = 16,
    despeckle: int = 1,
) -> np.ndarray:
    out = rgba.copy()
    alpha = out[:, :, 3]
    binary = (alpha >= int(min_alpha)).astype(np.uint8) * 255
    if despeckle > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k, iterations=int(despeckle))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=int(despeckle))
    out[:, :, 3] = np.where(binary > 0, np.maximum(alpha, min_alpha), 0)
    trans = out[:, :, 3] == 0
    out[trans, :3] = 0
    return out


def opaque_bbox(rgba: np.ndarray, threshold: int = 8) -> BBox | None:
    ys, xs = np.where(rgba[:, :, 3] >= threshold)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def union_bbox(bboxes: Iterable[BBox | None], padding: int, width: int, height: int) -> BBox | None:
    valid = [b for b in bboxes if b is not None]
    if not valid:
        return None
    x0 = max(0, min(b[0] for b in valid) - padding)
    y0 = max(0, min(b[1] for b in valid) - padding)
    x1 = min(width, max(b[2] for b in valid) + padding)
    y1 = min(height, max(b[3] for b in valid) + padding)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def canvas_spec(
    bboxes: list[BBox | None],
    padding: int,
    align: AlignMode,
    frame_wh: tuple[int, int],
) -> tuple[int, int, BBox | None]:
    """返回 (canvas_w, canvas_h, keep_position 的并集框)。"""
    valid = [b for b in bboxes if b is not None]
    fw, fh = frame_wh
    if not valid:
        return 1, 1, None
    if align == "keep_position":
        union = union_bbox(valid, padding, fw, fh)
        if union is None:
            return 1, 1, None
        return union[2] - union[0], union[3] - union[1], union
    widths = [b[2] - b[0] for b in valid]
    heights = [b[3] - b[1] for b in valid]
    w = max(1, max(widths) + padding * 2)
    h = max(1, max(heights) + padding * 2)
    return w, h, None


def place_on_canvas(
    rgba: np.ndarray,
    bbox: BBox | None,
    canvas_w: int,
    canvas_h: int,
    align: AlignMode,
    padding: int,
    union: BBox | None = None,
) -> np.ndarray:
    canvas = np.zeros((int(canvas_h), int(canvas_w), 4), dtype=np.uint8)
    if bbox is None:
        return canvas
    if align == "keep_position" and union is not None:
        return _slice_union(rgba, union, canvas_w, canvas_h)
    x0, y0, x1, y1 = bbox
    crop = rgba[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if align == "center":
        dx = (canvas_w - cw) // 2
        dy = (canvas_h - ch) // 2
    else:
        dx = (canvas_w - cw) // 2
        dy = canvas_h - padding - ch
        if dy < 0:
            dy = (canvas_h - ch) // 2
    _blit(canvas, crop, dx, dy)
    return canvas


def _slice_union(rgba: np.ndarray, union: BBox, canvas_w: int, canvas_h: int) -> np.ndarray:
    ux0, uy0, ux1, uy1 = union
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    ih, iw = rgba.shape[:2]
    ix0, iy0 = max(0, ux0), max(0, uy0)
    ix1, iy1 = min(iw, ux1), min(ih, uy1)
    if ix1 <= ix0 or iy1 <= iy0:
        return canvas
    cx0, cy0 = ix0 - ux0, iy0 - uy0
    _blit(canvas, rgba[iy0:iy1, ix0:ix1], cx0, cy0)
    return canvas


def _blit(dst: np.ndarray, src: np.ndarray, dx: int, dy: int) -> None:
    dh, dw = dst.shape[:2]
    sh, sw = src.shape[:2]
    x0 = max(dx, 0)
    y0 = max(dy, 0)
    x1 = min(dx + sw, dw)
    y1 = min(dy + sh, dh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0 = x0 - dx
    sy0 = y0 - dy
    dst[y0:y1, x0:x1] = src[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]


def pixelate_rgba(
    rgba: np.ndarray,
    target_height: int,
    palette_colors: int,
    hard_alpha: bool = True,
) -> np.ndarray:
    h, w = rgba.shape[:2]
    if h <= 0 or w <= 0:
        return rgba
    if target_height > 0 and target_height < h:
        scale = target_height / h
        new_w = max(1, int(round(w * scale)))
        new_h = int(target_height)
        out = cv2.resize(rgba, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    else:
        out = rgba.copy()
    if palette_colors and palette_colors >= 2:
        out = quantize_opaque(out, int(palette_colors))
    if hard_alpha:
        out = out.copy()
        out[:, :, 3] = np.where(out[:, :, 3] >= 128, 255, 0)
        out[out[:, :, 3] == 0, :3] = 0
    return out


def quantize_opaque(rgba: np.ndarray, n_colors: int) -> np.ndarray:
    out = rgba.copy()
    mask = out[:, :, 3] > 0
    if not np.any(mask):
        return out
    pixels = out[mask][:, :3].astype(np.float32)
    unique = np.unique(pixels, axis=0)
    k = min(int(n_colors), len(unique), len(pixels))
    if k <= 1:
        if len(unique) == 1:
            out[mask, :3] = unique[0].astype(np.uint8)
        return out
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _compact, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    centers = np.uint8(np.clip(centers, 0, 255))
    out[mask, :3] = centers[labels.flatten()]
    return out


def resize_max(image: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image.shape[:2]
    side = max(h, w, 1)
    if side <= max_side:
        return image
    scale = max_side / side
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)


def magnify_pixels(rgba: np.ndarray, min_edge: int = 280) -> np.ndarray:
    h, w = rgba.shape[:2]
    edge = max(h, w, 1)
    factor = max(1, int(np.ceil(min_edge / edge)))
    if factor == 1:
        return rgba
    return cv2.resize(
        rgba, (w * factor, h * factor), interpolation=cv2.INTER_NEAREST
    )


def checkerboard(h: int, w: int, cell: int = 8) -> np.ndarray:
    img = np.empty((h, w, 3), dtype=np.uint8)
    xs = (np.arange(w) // cell) % 2
    ys = (np.arange(h) // cell) % 2
    grid = (xs[None, :] ^ ys[:, None]).astype(bool)
    img[:] = (70, 70, 74)
    img[grid] = (110, 110, 116)
    return img


def composite_checker(rgba: np.ndarray, cell: int = 8) -> np.ndarray:
    h, w = rgba.shape[:2]
    bg = checkerboard(h, w, cell)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    out = rgb * a + bg.astype(np.float32) * (1.0 - a)
    return out.astype(np.uint8)
