"""HSV 色键抠像。"""

from __future__ import annotations

import cv2
import numpy as np


def rgb_to_hsv_cv(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    bgr = np.uint8([[[rgb[2], rgb[1], rgb[0]]]])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0, 0]
    return int(hsv[0]), int(hsv[1]), int(hsv[2])


def chroma_matte(
    bgr: np.ndarray,
    key_rgb: tuple[int, int, int] = (0, 177, 64),
    hue_tol: int = 18,
    sat_tol: int = 80,
    val_tol: int = 80,
    feather: int = 2,
) -> np.ndarray:
    """返回 RGBA。背景色区域透明。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    kh, ks, kv = rgb_to_hsv_cv(key_rgb)

    s_low = int(np.clip(ks - sat_tol, 0, 255))
    s_high = int(np.clip(ks + sat_tol, 0, 255))
    v_low = int(np.clip(kv - val_tol, 0, 255))
    v_high = int(np.clip(kv + val_tol, 0, 255))
    h_low = kh - int(hue_tol)
    h_high = kh + int(hue_tol)

    if h_low < 0:
        a = cv2.inRange(hsv, (0, s_low, v_low), (h_high, s_high, v_high))
        b = cv2.inRange(hsv, (180 + h_low, s_low, v_low), (179, s_high, v_high))
        background = cv2.bitwise_or(a, b)
    elif h_high > 179:
        a = cv2.inRange(hsv, (h_low, s_low, v_low), (179, s_high, v_high))
        b = cv2.inRange(hsv, (0, s_low, v_low), (h_high - 180, s_high, v_high))
        background = cv2.bitwise_or(a, b)
    else:
        background = cv2.inRange(
            hsv, (h_low, s_low, v_low), (h_high, s_high, v_high)
        )

    alpha = 255 - background
    if feather > 0:
        k = int(feather) * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)

    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = alpha
    return rgba


def estimate_key_color(bgr: np.ndarray) -> tuple[int, int, int]:
    """用画面边缘的中位色当作幕布色。返回 RGB。"""
    h, w = bgr.shape[:2]
    m = max(2, min(12, min(h, w) // 30))
    strips = (
        bgr[:m, :, :],
        bgr[-m:, :, :],
        bgr[:, :m, :],
        bgr[:, -m:, :],
    )
    border = np.concatenate([s.reshape(-1, 3) for s in strips], axis=0)
    med = np.median(border, axis=0)
    return int(med[2]), int(med[1]), int(med[0])


def suppress_spill(
    rgba: np.ndarray,
    key_rgb: tuple[int, int, int],
    strength: int = 80,
    choke: int = 1,
) -> np.ndarray:
    """去掉幕布色块和边缘溢色。

    很接近幕布色的像素直接变透明（头发缝里残留的绿幕）。
    其余前景把幕布通道压到另外两个通道以下，避免绿边在像素化后变成色块。
    choke 再向内收一圈，吃掉压缩造成的混色边。
    """
    out = np.array(rgba, dtype=np.uint8, copy=True)
    if out.size == 0 or out.shape[2] != 4:
        return out
    strength = int(np.clip(strength, 0, 100))
    choke = int(max(0, choke))
    if strength <= 0 and choke <= 0:
        return out

    if strength > 0:
        rgb = out[:, :, :3].astype(np.float32)
        axis = int(np.argmax(np.array(key_rgb, dtype=np.int16)))
        others = [i for i in range(3) if i != axis]
        primary = rgb[:, :, axis]
        cap = np.maximum(rgb[:, :, others[0]], rgb[:, :, others[1]])
        spill = np.clip(primary - cap, 0, None)
        rel = spill / (primary + 1.0)
        s = strength / 100.0
        # 纯幕布：主通道明显压过另外两通道，且另外两通道不高
        screen = (
            (rel > (0.78 - 0.38 * s))
            & (primary > 90)
            & (cap < 105)
            & ((primary - cap) > 35)
            & (out[:, :, 3] > 0)
        )
        out[screen, 3] = 0
        # 剩下的溢色按强度往下压，衣服上的轻微绿色不会被整块抠掉
        amount = np.clip((rel - 0.06) / 0.34, 0, 1) * (0.35 + 0.65 * s)
        amount = amount[:, :, None]
        rgb[:, :, axis] = primary - spill * amount[:, :, 0]
        out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)

    if choke > 0 and np.any(out[:, :, 3]):
        ksize = choke * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        out[:, :, 3] = cv2.erode(out[:, :, 3], kernel, iterations=1)

    cleared = out[:, :, 3] == 0
    out[cleared, :3] = 0
    return out


def green_removal_limits(strength: int) -> tuple[int, int]:
    """把 0–100 的消除强度换成 (绿比红蓝至少高出多少, 绿色通道下限)。

    70 与原来的固定阈值相同：高出 12，且绿色通道至少 30。
    0 只处理很纯的绿，100 会处理所有绿色明显占优的像素。灰色不会被去掉。
    """
    level = float(np.clip(int(strength), 0, 100))
    if level <= 70:
        t = level / 70.0
        margin = int(round(36 + (12 - 36) * t))
        min_green = int(round(80 + (30 - 80) * t))
    else:
        t = (level - 70) / 30.0
        margin = int(round(12 + (1 - 12) * t))
        min_green = int(round(30 + (6 - 30) * t))
    return margin, min_green


def remove_green_pixels(rgba: np.ndarray, strength: int = 70) -> np.ndarray:
    """按强度把仍然偏绿的像素变成透明。"""
    out = np.array(rgba, dtype=np.uint8, copy=True)
    if out.size == 0 or out.shape[2] != 4:
        return out
    margin, min_green = green_removal_limits(strength)
    red = out[:, :, 0].astype(np.int16)
    green = out[:, :, 1].astype(np.int16)
    blue = out[:, :, 2].astype(np.int16)
    mask = (
        (out[:, :, 3] > 0)
        & (green >= min_green)
        & (green >= red + margin)
        & (green >= blue + margin)
    )
    out[mask, :4] = 0
    return out
