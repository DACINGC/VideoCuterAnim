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


def denoise_sprite(
    rgba: np.ndarray,
    max_area: int = 0,
    color_strength: int = 0,
) -> np.ndarray:
    """清掉成片上的小碎点和孤立色点。两个参数都是 0 时原样返回。"""
    max_area = int(max(0, max_area))
    color_strength = int(np.clip(color_strength, 0, 100))
    if rgba.size == 0 or (max_area <= 0 and color_strength <= 0):
        return rgba
    out = remove_speckles(rgba, max_area) if max_area > 0 else rgba
    if color_strength > 0:
        out = denoise_colors(out, color_strength)
    return out


def remove_speckles(rgba: np.ndarray, max_area: int) -> np.ndarray:
    """删掉不超过 max_area 的孤立实心块，并补上同样大小、不贴边的小孔。

    最大的那块实心区域会保留，避免强度开得很大时把角色整块清掉。
    """
    max_area = int(max_area)
    if max_area <= 0 or rgba.size == 0 or rgba.ndim != 3 or rgba.shape[2] != 4:
        return rgba
    out = np.array(rgba, dtype=np.uint8, copy=True)
    opaque = (out[:, :, 3] > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opaque, connectivity=8)
    if count > 2:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        small = np.zeros(count, dtype=bool)
        areas = stats[:, cv2.CC_STAT_AREA]
        for index in range(1, count):
            if index != largest and int(areas[index]) <= max_area:
                small[index] = True
        if np.any(small):
            out[small[labels]] = 0

    opaque = (out[:, :, 3] > 0).astype(np.uint8)
    holes = (opaque == 0).astype(np.uint8)
    height, width = opaque.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    if count <= 1:
        return out
    kernel = np.ones((3, 3), np.uint8)
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area <= 0 or area > max_area:
            continue
        x = int(stats[index, cv2.CC_STAT_LEFT])
        y = int(stats[index, cv2.CC_STAT_TOP])
        box_w = int(stats[index, cv2.CC_STAT_WIDTH])
        box_h = int(stats[index, cv2.CC_STAT_HEIGHT])
        if x <= 0 or y <= 0 or x + box_w >= width or y + box_h >= height:
            continue
        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(width, x + box_w + 1), min(height, y + box_h + 1)
        window = labels[y0:y1, x0:x1]
        hole = window == index
        patch = out[y0:y1, x0:x1]
        ring = cv2.dilate(hole.astype(np.uint8), kernel, iterations=1).astype(bool)
        ring &= patch[:, :, 3] > 0
        if not np.any(ring):
            continue
        color = np.median(patch[ring][:, :3].astype(np.float32), axis=0)
        patch[hole, :3] = np.clip(np.rint(color), 0, 255).astype(np.uint8)
        patch[hole, 3] = 255
    return out


def denoise_colors(rgba: np.ndarray, strength: int) -> np.ndarray:
    """把四周没有相近颜色、又和周围差很多的单点改成周围的颜色。

    斜向或直线上连成一串的像素会保留，所以棋盘格、细线和色块边缘不会被抹平。
    """
    strength = int(np.clip(strength, 0, 100))
    if strength <= 0 or rgba.size == 0 or rgba.ndim != 3 or rgba.shape[2] != 4:
        return rgba
    thresh = 100.0 - 80.0 * (strength / 100.0)
    tolerance = 16
    out = np.array(rgba, dtype=np.uint8, copy=True)
    rgb = out[:, :, :3].astype(np.int16)
    alpha = out[:, :, 3] > 0
    height, width = alpha.shape
    same = np.zeros((height, width), np.int16)
    count = np.zeros((height, width), np.int16)
    sum_rgb = np.zeros((height, width, 3), np.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            y_dst = slice(max(0, -dy), height - max(0, dy))
            x_dst = slice(max(0, -dx), width - max(0, dx))
            y_src = slice(max(0, dy), height - max(0, -dy))
            x_src = slice(max(0, dx), width - max(0, -dx))
            neighbor = np.zeros_like(rgb)
            neighbor_a = np.zeros((height, width), dtype=bool)
            neighbor[y_dst, x_dst] = rgb[y_src, x_src]
            neighbor_a[y_dst, x_dst] = alpha[y_src, x_src]
            both = alpha & neighbor_a
            count += both
            sum_rgb += neighbor * both[:, :, None]
            diff = np.max(np.abs(rgb - neighbor), axis=2)
            same += both & (diff <= tolerance)
    valid = alpha & (same == 0) & (count >= 1)
    mean = sum_rgb / np.maximum(count, 1)[:, :, None]
    dist = np.sqrt(np.sum((rgb.astype(np.float32) - mean) ** 2, axis=2))
    replace = valid & (dist >= thresh)
    if np.any(replace):
        out[replace, :3] = np.clip(np.rint(mean[replace]), 0, 255).astype(np.uint8)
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
    if target_height > 0 and target_height != h:
        scale = target_height / h
        new_w = max(1, int(round(w * scale)))
        out = cv2.resize(
            rgba, (new_w, int(target_height)), interpolation=cv2.INTER_NEAREST
        )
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


def fit_export_height(rgba: np.ndarray, height: int, pixelated: bool) -> np.ndarray:
    """把成片缩放到指定高度。0 表示保持当前尺寸。"""
    if height <= 0:
        return rgba
    h, w = rgba.shape[:2]
    if h <= 0 or h == height:
        return rgba
    scale = height / h
    nw = max(1, int(round(w * scale)))
    if pixelated:
        interp = cv2.INTER_NEAREST
    elif scale > 1:
        interp = cv2.INTER_CUBIC
    else:
        interp = cv2.INTER_AREA
    return cv2.resize(rgba, (nw, int(height)), interpolation=interp)


def add_outline(
    rgba: np.ndarray,
    color: tuple[int, int, int] = (0, 0, 0),
    thickness: float = 2,
    opacity: float = 100,
    gradient: float = 70,
) -> np.ndarray:
    """在角色外侧加一圈描边。粗细、透明度和渐变都可以是小数。"""
    thickness = float(max(0.0, thickness))
    opacity = float(np.clip(opacity, 0.0, 100.0))
    gradient = float(np.clip(gradient, 0.0, 100.0))
    if thickness <= 0 or opacity <= 0 or rgba.size == 0:
        return rgba
    pad = max(1, int(np.ceil(thickness)))
    padded = np.pad(rgba, ((pad, pad), (pad, pad), (0, 0)))
    fg = padded[:, :, 3] >= 128
    if not np.any(fg):
        return padded
    outside = np.where(fg, 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
    band = (dist > 0) & (dist <= thickness)
    if gradient <= 0:
        fade = np.ones(dist.shape, dtype=np.float32)
    else:
        fade = np.clip(1.0 - (dist - 0.5) / thickness * (gradient / 100.0), 0, 1)
    stroke_a = np.zeros(dist.shape, dtype=np.float32)
    stroke_a[band] = fade[band] * (opacity / 100.0)
    src_a = padded[:, :, 3:4].astype(np.float32) / 255.0
    stroke = stroke_a[:, :, None] * (1.0 - src_a)
    out_a = src_a + stroke
    color_px = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    src_rgb = padded[:, :, :3].astype(np.float32)
    out_rgb = src_rgb * src_a + color_px * stroke
    safe = np.maximum(out_a, 1e-6)
    result = np.zeros_like(padded)
    result[:, :, :3] = np.clip(out_rgb / safe, 0, 255).astype(np.uint8)
    result[:, :, 3] = np.clip(out_a[:, :, 0] * 255, 0, 255).astype(np.uint8)
    result[result[:, :, 3] == 0, :3] = 0
    return result


def composite_checker(rgba: np.ndarray, cell: int = 8) -> np.ndarray:
    h, w = rgba.shape[:2]
    bg = checkerboard(h, w, cell)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    out = rgb * a + bg.astype(np.float32) * (1.0 - a)
    return out.astype(np.uint8)
