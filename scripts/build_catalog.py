#!/usr/bin/env python3
"""
TEX.54K.DEV — HQ PBR Texture Catalog Builder
--------------------------------------------
raw_textures/ 内の素材から高精度な PBR マップ一式と 3D スフィアを自動構築します。

【単体投入（クイック生成）】
  raw_textures/<id>.png (または .jpg / .webp) のみ配置
  → 自動で Albedo / Displacement(Height) / Normal(OpenGL) / Roughness / AO / 3Dスフィアを生成

【HQ マルチパス投入（Nano Banana 4 の 2パス生成対応・推奨）】
  Albedo に加えて以下のマップを同名プレフィックスで並べて配置すると自動認識して優先使用します:
  - raw_textures/<id>_height.png        (または _displacement.png) -> Displacement + 厳密な Normal & HBAO AO を算出
  - raw_textures/<id>_roughness.png     -> そのまま正規化して Roughness Map に採用
  - raw_textures/<id>_metallic.png      -> 存在する場合 Metallic Map として同梱＆3Dスフィアに金属反射適用
  - raw_textures/<id>_normal.png        -> 明示指定時のみ優先採用
  - raw_textures/<id>_ao.png            -> 明示指定時のみ優先採用

使い方:
  python3 scripts/build_catalog.py                  # 元解像度に応じて 1K/2K/4K 自動判定
  python3 scripts/build_catalog.py --size 2048      # 2K 固定で出力
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_textures"
TEX_DIR = ROOT / "assets" / "textures"
THUMB_DIR = ROOT / "assets" / "thumbs"
MAPS_DIR = ROOT / "assets" / "maps"
SPHERE_DIR = ROOT / "assets" / "spheres"
META_FILE = ROOT / "data" / "catalog_meta.json"
OUT_JSON = ROOT / "data" / "textures.json"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
AUX_SUFFIXES = ("_height", "_displacement", "_roughness", "_metallic", "_normal", "_ao")


def find_aux_map(tex_id: str, suffixes: tuple[str, ...]) -> Path | None:
    for suf in suffixes:
        for ext in (".png", ".webp", ".jpg", ".jpeg"):
            cand = RAW_DIR / f"{tex_id}{suf}{ext}"
            if cand.exists():
                return cand
    return None


def pick_output_size(img: Image.Image, requested: str) -> int:
    if requested != "auto":
        return int(requested)
    side = min(img.size)
    if side >= 3200:
        return 4096
    if side >= 1800:
        return 2048
    return 1024


def center_square_resize(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    if cropped.size == (size, size):
        return cropped
    return cropped.resize((size, size), Image.Resampling.LANCZOS)


def wrap_gaussian_blur(arr2d: np.ndarray, radius: float) -> np.ndarray:
    """タイル境界をまたいでシームレスにガウシアンぼかしを適用する。"""
    if radius <= 0.1:
        return arr2d.copy()
    pad = min(arr2d.shape[0] // 2, max(4, int(math.ceil(radius * 3.0))))
    padded = np.pad(arr2d, ((pad, pad), (pad, pad)), mode="wrap")
    img = Image.fromarray(np.clip(padded * 255.0, 0, 255).astype(np.uint8), mode="L")
    blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32) / 255.0
    return blurred[pad : pad + arr2d.shape[0], pad : pad + arr2d.shape[1]]


def equalize_illumination(arr: np.ndarray, strength: float = 0.60) -> np.ndarray:
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    blur_radius = max(16, arr.shape[0] // 10)
    low = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32)
    mean_rgb = low.mean(axis=(0, 1), keepdims=True)
    corrected = arr.astype(np.float32) - (low - mean_rgb) * strength
    return np.clip(corrected, 0, 255).astype(np.float32)


def _min_error_vertical_cut(error_band: np.ndarray) -> np.ndarray:
    h, w = error_band.shape
    dp = error_band.copy()
    back = np.zeros((h, w), dtype=np.int32)
    for y in range(1, h):
        prev = dp[y - 1]
        left = np.concatenate(([np.inf], prev[:-1]))
        mid = prev
        right = np.concatenate((prev[1:], [np.inf]))
        stacked = np.stack([left, mid, right], axis=0)
        best = np.argmin(stacked, axis=0)
        dp[y] += stacked[best, np.arange(w)]
        back[y] = best - 1
    path = np.zeros(h, dtype=np.int32)
    path[-1] = int(np.argmin(dp[-1]))
    for y in range(h - 2, -1, -1):
        path[y] = int(np.clip(path[y + 1] + back[y + 1, path[y + 1]], 0, w - 1))
    return path


def _seam_blend_axis(arr: np.ndarray, axis: int, overlap_ratio: float = 0.18, feather: int = 20) -> np.ndarray:
    work = arr if axis == 1 else np.transpose(arr, (1, 0, 2))
    h, w, _ = work.shape
    half = w // 2
    shifted = np.roll(work, half, axis=1)
    band_w = max(32, int(w * overlap_ratio))
    if band_w % 2 == 1:
        band_w += 1
    x0 = half - band_w // 2
    x1 = half + band_w // 2

    patch = work[:, x0:x1, :]
    base = shifted[:, x0:x1, :]
    diff = np.mean((patch - base) ** 2, axis=2)

    cut_left = _min_error_vertical_cut(diff[:, : band_w // 2])
    cut_right = _min_error_vertical_cut(diff[:, band_w // 2 :]) + (band_w // 2)

    xs = np.arange(band_w)[None, :]
    mask = ((xs >= cut_left[:, None]) & (xs <= cut_right[:, None])).astype(np.float32)
    mask_img = Image.fromarray((mask * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius=max(3, feather // 3))
    )
    soft_mask = np.asarray(mask_img, dtype=np.float32) / 255.0

    edge_taper = np.ones((1, band_w), dtype=np.float32)
    taper_len = max(6, band_w // 8)
    ramp = np.linspace(0.0, 1.0, taper_len, dtype=np.float32)
    edge_taper[0, :taper_len] = ramp
    edge_taper[0, -taper_len:] = ramp[::-1]
    soft_mask = soft_mask * edge_taper

    blended_band = patch * soft_mask[:, :, None] + base * (1.0 - soft_mask[:, :, None])
    out = shifted.copy()
    out[:, x0:x1, :] = blended_band
    out = np.roll(out, -half, axis=1)
    return out if axis == 1 else np.transpose(out, (1, 0, 2))


def make_seamless(arr: np.ndarray, mode: str = "auto") -> np.ndarray:
    if mode == "preserve":
        return arr
    if mode == "auto":
        lr_edge = float(np.mean(np.abs(arr[:, 0] - arr[:, -1])))
        lr_int = float(np.mean(np.abs(arr[:, 1:] - arr[:, :-1]))) + 1e-5
        tb_edge = float(np.mean(np.abs(arr[0, :] - arr[-1, :])))
        tb_int = float(np.mean(np.abs(arr[1:, :] - arr[:-1, :]))) + 1e-5
        if (lr_edge / lr_int) < 2.6 and (tb_edge / tb_int) < 2.6:
            return arr
        mode = "quilted"
    if mode == "none":
        return equalize_illumination(arr, strength=0.35)
    eq = equalize_illumination(arr, strength=0.60)
    if mode == "soft":
        out = eq.copy()
        for axis in (1, 0):
            work = out if axis == 1 else np.transpose(out, (1, 0, 2))
            h, w, _ = work.shape
            half = w // 2
            shifted = np.roll(work, half, axis=1)
            bw = max(24, int(w * 0.12))
            if bw % 2 == 1:
                bw += 1
            x0 = half - bw // 2
            x1 = x0 + bw
            t = np.linspace(0, math.pi, bw, dtype=np.float32)
            alpha = (np.sin(t) ** 2)[None, :, None]
            res = shifted.copy()
            res[:, x0:x1, :] = work[:, x0:x1, :] * alpha + shifted[:, x0:x1, :] * (1.0 - alpha)
            res = np.roll(res, -half, axis=1)
            out = res if axis == 1 else np.transpose(res, (1, 0, 2))
        return out
    step1 = _seam_blend_axis(eq, axis=1, overlap_ratio=0.18, feather=20)
    return _seam_blend_axis(step1, axis=0, overlap_ratio=0.18, feather=20)


def estimate_height_from_albedo(albedo_arr: np.ndarray, flat_color_suppress: float = 0.0) -> np.ndarray:
    """
    単体Albedoからのマルチスケール高さ推定（0.0〜1.0）。
    単純輝度と比べ、高周波レリーフと中周波の凹凸をバランスよく抽出し、
    色柄による誤凹み（テラゾー・大理石等）を flat_color_suppress で抑えられる。
    """
    rgb = albedo_arr / 255.0
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # Remove very-low-frequency brightness drift for clean displacement centering
    low = wrap_gaussian_blur(lum, radius=max(12.0, lum.shape[0] / 28.0))
    mid = wrap_gaussian_blur(lum, radius=max(3.0, lum.shape[0] / 256.0))
    fine = lum - mid
    macro = lum - low

    # Optional suppression of colored flat blotches (high chroma areas flattened slightly)
    if flat_color_suppress > 0.0:
        cmax = np.max(rgb, axis=2)
        cmin = np.min(rgb, axis=2)
        chroma = cmax - cmin
        flatten = np.clip(1.0 - chroma * flat_color_suppress * 2.2, 0.25, 1.0)
        macro = macro * flatten

    h = 0.5 + macro * 0.85 + fine * 0.65
    # Robust percentile normalization to utilize dynamic range cleanly without clipping spikes
    lo, hi = np.percentile(h, [1.0, 99.0])
    if hi - lo > 1e-4:
        h = (h - lo) / (hi - lo)
    return np.clip(h, 0.0, 1.0).astype(np.float32)


def generate_normal_from_height(height: np.ndarray, strength: float = 2.4) -> Image.Image:
    """
    ラップ境界対応・マルチスケール Scharr 勾配による OpenGL タンジェントスペース法線マップ。
    専用 Height マップ入力時は色柄の影響を一切受けず、数学的に厳密な法線を出力する。
    """
    h_fine = height
    h_mid = wrap_gaussian_blur(height, radius=1.6)
    h_broad = wrap_gaussian_blur(height, radius=4.5)

    def scharr(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tl = np.roll(np.roll(field, 1, axis=0), 1, axis=1)
        tc = np.roll(field, 1, axis=0)
        tr = np.roll(np.roll(field, 1, axis=0), -1, axis=1)
        ml = np.roll(field, 1, axis=1)
        mr = np.roll(field, -1, axis=1)
        bl = np.roll(np.roll(field, -1, axis=0), 1, axis=1)
        bc = np.roll(field, -1, axis=0)
        br = np.roll(np.roll(field, -1, axis=0), -1, axis=1)
        # Scharr weights (3, 10, 3) normalized by 32 -> superior rotational isotropy vs Sobel
        gx = ((3.0 * tr + 10.0 * mr + 3.0 * br) - (3.0 * tl + 10.0 * ml + 3.0 * bl)) / 16.0
        gy = ((3.0 * bl + 10.0 * bc + 3.0 * br) - (3.0 * tl + 10.0 * tc + 3.0 * tr)) / 16.0
        return gx, gy

    dx1, dy1 = scharr(h_fine)
    dx2, dy2 = scharr(h_mid)
    dx3, dy3 = scharr(h_broad)

    dx = dx1 * 0.50 + dx2 * 0.35 + dx3 * 0.15
    dy = dy1 * 0.50 + dy2 * 0.35 + dy3 * 0.15

    # OpenGL convention: +X right, +Y up (invert image-space +y down), +Z out
    nx = -dx * strength * 2.2
    ny = dy * strength * 2.2
    nz = np.ones_like(height)

    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    rgb = np.stack([(nx * 0.5 + 0.5) * 255.0, (ny * 0.5 + 0.5) * 255.0, (nz * 0.5 + 0.5) * 255.0], axis=-1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def generate_ao_from_height(height: np.ndarray, strength: float = 1.15) -> Image.Image:
    """
    Height マップからマルチ半径キャビティ遮蔽（擬似 HBAO）を算出する。
    溝・凹み・目地が周囲より低い箇所のみ自然に暗くなり、色柄のにじみが一切出ない。
    """
    r_small = wrap_gaussian_blur(height, radius=max(2.0, height.shape[0] / 256.0))
    r_med = wrap_gaussian_blur(height, radius=max(6.0, height.shape[0] / 96.0))
    r_large = wrap_gaussian_blur(height, radius=max(16.0, height.shape[0] / 36.0))

    occ_small = np.clip(r_small - height, 0.0, 1.0)
    occ_med = np.clip(r_med - height, 0.0, 1.0)
    occ_large = np.clip(r_large - height, 0.0, 1.0)

    occlusion = (occ_small * 1.8 + occ_med * 1.4 + occ_large * 0.9) * strength
    ao = np.clip(1.0 - occlusion, 0.18, 1.0)
    return Image.fromarray((ao * 255.0).astype(np.uint8), mode="L")


def generate_roughness_map(
    albedo_arr: np.ndarray,
    height: np.ndarray,
    base_roughness: float = 0.62,
    contrast: float = 0.30,
) -> Image.Image:
    """高さの窪み（埃・目地ほど粗い）と局所表面粗さを組み合わせた PBR Roughness 推定。"""
    lum = (0.299 * albedo_arr[:, :, 0] + 0.587 * albedo_arr[:, :, 1] + 0.114 * albedo_arr[:, :, 2]) / 255.0
    local_var = np.abs(height - wrap_gaussian_blur(height, radius=2.5))
    crevice_boost = np.clip(0.55 - height, 0.0, 0.55) * 0.42
    rough = base_roughness + (0.5 - lum) * (contrast * 0.45) + crevice_boost + local_var * 0.35
    rough = np.clip(rough, 0.08, 0.97)
    return Image.fromarray((rough * 255.0).astype(np.uint8), mode="L")


def _bilinear_sample(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = tex.shape[:2]
    fx = (u % 1.0) * w
    fy = (v % 1.0) * h
    x0 = np.floor(fx).astype(np.int32) % w
    y0 = np.floor(fy).astype(np.int32) % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    tx = (fx - np.floor(fx))[..., None] if tex.ndim == 3 else (fx - np.floor(fx))
    ty = (fy - np.floor(fy))[..., None] if tex.ndim == 3 else (fy - np.floor(fy))
    top = tex[y0, x0] * (1.0 - tx) + tex[y0, x1] * tx
    bot = tex[y1, x0] * (1.0 - tx) + tex[y1, x1] * tx
    return top * (1.0 - ty) + bot * ty


def render_pbr_sphere(
    albedo_img: Image.Image,
    normal_img: Image.Image,
    rough_img: Image.Image,
    ao_img: Image.Image,
    metallic_img: Image.Image | None = None,
    out_size: int = 440,
    repeat: float = 1.55,
    normal_boost: float = 1.35,
) -> Image.Image:
    """2xスーパーサンプリングによるスタジオ品質の透過 3D PBR マテリアルスフィア。"""
    ss = out_size * 2
    albedo = np.asarray(albedo_img.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    normal_map = np.asarray(normal_img.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
    rough_map = np.asarray(rough_img.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ao_map = np.asarray(ao_img.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    metal_map = (
        np.asarray(metallic_img.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        if metallic_img is not None
        else None
    )

    coords = np.linspace(-1.14, 1.14, ss, dtype=np.float32)
    xx, yy_raw = np.meshgrid(coords, coords)
    yy = -(yy_raw + 0.04)

    r2 = xx * xx + yy * yy
    mask = r2 <= 1.0
    r = np.sqrt(np.clip(r2, 0.0, 4.0))

    rgba = np.zeros((ss, ss, 4), dtype=np.float32)

    sh_dx = xx / 0.82
    sh_dy = (yy_raw - 0.90) / 0.17
    shadow_alpha = np.exp(-(sh_dx * sh_dx + sh_dy * sh_dy) * 2.6) * 0.24
    rgba[:, :, 0] = 0.06
    rgba[:, :, 1] = 0.08
    rgba[:, :, 2] = 0.14
    rgba[:, :, 3] = np.clip(shadow_alpha, 0.0, 1.0)

    sx = xx[mask]
    sy = yy[mask]
    sz = np.sqrt(np.clip(1.0 - r2[mask], 0.0, 1.0))

    yaw, pitch = 0.35, 0.18
    cy, sy_r = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rx = sx * cy + sz * sy_r
    rz1 = -sx * sy_r + sz * cy
    ry = sy * cp - rz1 * sp
    rz = sy * sp + rz1 * cp

    u = (np.arctan2(rx, rz) / (2.0 * math.pi) + 0.5) * 2.0 * repeat
    v = (np.arccos(np.clip(ry, -1.0, 1.0)) / math.pi) * repeat

    alb_srgb = _bilinear_sample(albedo, u, v)
    alb_lin = np.power(np.clip(alb_srgb, 0.0, 1.0), 2.2)
    n_tan = _bilinear_sample(normal_map, u, v)
    rough = np.clip(_bilinear_sample(rough_map, u, v), 0.08, 0.96)
    ao = np.clip(_bilinear_sample(ao_map, u, v), 0.2, 1.0)
    metal = np.clip(_bilinear_sample(metal_map, u, v), 0.0, 1.0) if metal_map is not None else np.zeros_like(rough)

    N = np.stack([sx, sy, sz], axis=-1)
    t_len = np.sqrt(sx * sx + sz * sz) + 1e-6
    T = np.stack([sz / t_len, np.zeros_like(sx), -sx / t_len], axis=-1)
    B = np.cross(N, T)

    tnx = n_tan[:, 0] * normal_boost
    tny = n_tan[:, 1] * normal_boost
    tnz = np.clip(n_tan[:, 2], 0.25, 1.0)
    W = T * tnx[:, None] + B * tny[:, None] + N * tnz[:, None]
    W /= np.linalg.norm(W, axis=-1, keepdims=True) + 1e-6

    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    L_key = np.array([-0.58, 0.64, 0.72], dtype=np.float32); L_key /= np.linalg.norm(L_key)
    L_fill = np.array([0.72, 0.10, 0.55], dtype=np.float32); L_fill /= np.linalg.norm(L_fill)
    L_rim = np.array([0.35, 0.78, -0.45], dtype=np.float32); L_rim /= np.linalg.norm(L_rim)

    ndl_key = np.clip(np.sum(W * L_key, axis=-1), 0.0, 1.0)
    ndl_fill = np.clip(np.sum(W * L_fill, axis=-1), 0.0, 1.0)
    ndl_rim = np.clip(np.sum(W * L_rim, axis=-1), 0.0, 1.0)

    H_key = L_key + V; H_key /= np.linalg.norm(H_key)
    ndh_key = np.clip(np.sum(W * H_key, axis=-1), 0.0, 1.0)
    shininess = 6.0 + (1.0 - rough) ** 2.6 * 130.0
    spec_intensity = (0.04 + (1.0 - rough) ** 1.5 * 0.58) * ndl_key
    spec_lobe = np.power(ndh_key, shininess) * spec_intensity

    # Metallic F0 tinting
    spec_tint = (1.0 - metal[:, None]) * np.array([1.12, 1.09, 1.04], dtype=np.float32) + metal[:, None] * alb_lin * 1.45

    ndv = np.clip(np.sum(W * V, axis=-1), 0.0, 1.0)
    fresnel = np.power(1.0 - ndv, 3.6)
    hemi = W[:, 1] * 0.5 + 0.5
    ambient_sky = np.array([0.36, 0.38, 0.43], dtype=np.float32)
    ambient_bounce = np.array([0.21, 0.21, 0.23], dtype=np.float32)
    ambient = (ambient_bounce * (1.0 - hemi[:, None]) + ambient_sky * hemi[:, None]) * ao[:, None]

    limb_ao = 0.84 + 0.16 * np.power(np.clip(sz, 0.0, 1.0), 0.45)

    key_col = np.array([1.12, 1.09, 1.04], dtype=np.float32)
    fill_col = np.array([0.34, 0.38, 0.46], dtype=np.float32)
    rim_col = np.array([0.48, 0.52, 0.62], dtype=np.float32)

    diffuse_weight = 1.0 - metal[:, None] * 0.85
    diffuse = alb_lin * diffuse_weight * (ambient + key_col * ndl_key[:, None] * 0.96 + fill_col * ndl_fill[:, None] * 0.55)
    specular = spec_tint * spec_lobe[:, None]
    rim = rim_col * (fresnel * (0.20 + 0.55 * ndl_rim))[:, None] * (0.28 + 0.55 * (1.0 - rough[:, None]))

    lin_col = (diffuse + specular + rim) * limb_ao[:, None]
    mapped = (lin_col * (2.51 * lin_col + 0.03)) / (lin_col * (2.43 * lin_col + 0.59) + 0.14)
    srgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)

    edge_alpha = np.clip((1.0 - r[mask]) / 0.0045, 0.0, 1.0)
    bg_rgb = rgba[mask, :3]
    bg_a = rgba[mask, 3]
    out_a = edge_alpha + bg_a * (1.0 - edge_alpha)
    out_rgb = (srgb * edge_alpha[:, None] + bg_rgb * (bg_a * (1.0 - edge_alpha))[:, None]) / np.clip(out_a[:, None], 1e-5, 1.0)

    rgba[mask, :3] = out_rgb
    rgba[mask, 3] = out_a

    img_ss = Image.fromarray(np.clip(rgba * 255.0, 0, 255).astype(np.uint8), mode="RGBA")
    return img_ss.resize((out_size, out_size), Image.Resampling.LANCZOS)


def extract_palette(img: Image.Image, n_colors: int = 5) -> list[str]:
    small = img.resize((96, 96), Image.Resampling.BILINEAR)
    quant = small.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
    palette = quant.getpalette()[: n_colors * 3]
    counts = sorted(quant.getcolors() or [], reverse=True)
    hexes = []
    for _, idx in counts:
        r, g, b = palette[idx * 3 : idx * 3 + 3]
        h = f"#{r:02x}{g:02x}{b:02x}"
        if h not in hexes:
            hexes.append(h)
    return hexes[:n_colors]


def human_size(path: Path) -> str:
    b = path.stat().st_size
    if b < 1024 * 1024:
        return f"{b / 1024:.0f} KB"
    return f"{b / (1024 * 1024):.2f} MB"


def _process_single(args_tuple: tuple[Path, dict, str, int, int]) -> dict:
    raw_path, meta, size_arg, thumb_size, sphere_size = args_tuple
    tex_id = raw_path.stem

    img = Image.open(raw_path).convert("RGB")
    size = pick_output_size(img, size_arg)
    res_tier = "4K" if size >= 4096 else ("2K" if size >= 2048 else "1K")

    aux_height = find_aux_map(tex_id, ("_height", "_displacement"))
    aux_rough = find_aux_map(tex_id, ("_roughness",))
    aux_metal = find_aux_map(tex_id, ("_metallic",))
    aux_normal = find_aux_map(tex_id, ("_normal",))
    aux_ao = find_aux_map(tex_id, ("_ao",))

    hq_sources = [k for k, p in [("height", aux_height), ("roughness", aux_rough), ("metallic", aux_metal)] if p]
    tag_str = f" [HQ maps: {','.join(hq_sources)}]" if hq_sources else ""
    print(f"Processing: {tex_id} ({res_tier}){tag_str} ...", flush=True)

    sq = center_square_resize(img, size)
    arr = np.asarray(sq, dtype=np.float32)

    seamless_mode = "preserve" if hq_sources else meta.get("seamlessMode", "auto")
    processed_arr = make_seamless(arr, mode=seamless_mode)
    albedo_img = Image.fromarray(np.clip(processed_arr, 0, 255).astype(np.uint8), mode="RGB")

    # 1. Albedo PNG + Flat WebP thumb
    albedo_path = TEX_DIR / f"{tex_id}.png"
    albedo_img.save(albedo_path, format="PNG", compress_level=6)

    thumb_img = albedo_img.resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
    thumb_path = THUMB_DIR / f"{tex_id}.webp"
    thumb_img.save(thumb_path, format="WEBP", quality=86, method=6)

    # 2. Height / Displacement Map
    if aux_height:
        h_img_raw = center_square_resize(Image.open(aux_height).convert("L"), size)
        height = np.asarray(h_img_raw, dtype=np.float32) / 255.0
    else:
        flat_suppress = float(meta.get("flatColorSuppress", 0.55 if meta.get("categoryId") in {"concrete", "stone"} else 0.15))
        height = estimate_height_from_albedo(processed_arr, flat_color_suppress=flat_suppress)

    disp_img = Image.fromarray(np.clip(height * 255.0, 0, 255).astype(np.uint8), mode="L")
    disp_path = MAPS_DIR / f"{tex_id}_displacement.png"
    disp_img.save(disp_path, format="PNG", compress_level=6)

    # 3. Normal Map (OpenGL) — blend Marigold neural macro/mid normals with subtle 2K micro-grain when aux_normal exists
    if aux_normal:
        n_base = np.asarray(center_square_resize(Image.open(aux_normal).convert("RGB"), size), dtype=np.float32) / 255.0 * 2.0 - 1.0
        # Add subtle high-frequency 2K micro-detail via RNM-like tangent addition so 2K textures stay razor sharp
        lum = (0.299 * processed_arr[:, :, 0] + 0.587 * processed_arr[:, :, 1] + 0.114 * processed_arr[:, :, 2]) / 255.0
        micro_h = lum - wrap_gaussian_blur(lum, radius=max(1.2, size / 700.0))
        micro_n = np.asarray(generate_normal_from_height(0.5 + micro_h * 1.4, strength=0.65), dtype=np.float32) / 255.0 * 2.0 - 1.0
        nx = n_base[:, :, 0] + micro_n[:, :, 0] * 0.45
        ny = n_base[:, :, 1] + micro_n[:, :, 1] * 0.45
        nz = np.maximum(0.15, n_base[:, :, 2])
        inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        n_rgb = np.stack([(nx * inv_l * 0.5 + 0.5) * 255.0, (ny * inv_l * 0.5 + 0.5) * 255.0, (nz * inv_l * 0.5 + 0.5) * 255.0], axis=-1)
        normal_img = Image.fromarray(np.clip(n_rgb, 0, 255).astype(np.uint8), mode="RGB")
    else:
        normal_strength = float(meta.get("normalStrength", 2.4))
        normal_img = generate_normal_from_height(height, strength=normal_strength)
    normal_path = MAPS_DIR / f"{tex_id}_normal.png"
    normal_img.save(normal_path, format="PNG", compress_level=6)

    # 4. Ambient Occlusion Map
    if aux_ao:
        ao_img = center_square_resize(Image.open(aux_ao).convert("L"), size)
    else:
        ao_strength = float(meta.get("aoStrength", 1.15))
        ao_img = generate_ao_from_height(height, strength=ao_strength)
    ao_path = MAPS_DIR / f"{tex_id}_ao.png"
    ao_img.save(ao_path, format="PNG", compress_level=6)

    # 5. Roughness Map — anchor Marigold IID relative spatial roughness to physical baseRoughness
    base_roughness = float(meta.get("baseRoughness", 0.65))
    if aux_rough:
        r_raw = np.asarray(center_square_resize(Image.open(aux_rough).convert("L"), size), dtype=np.float32) / 255.0
        r_med = float(np.median(r_raw))
        r_std = float(np.std(r_raw)) + 1e-4
        # Preserve Marigold's material-aware relative roughness contrast, anchored to physical PBR range
        r_rel = (r_raw - r_med) / max(r_std, 0.04) * 0.075
        crevice = np.clip(0.52 - height, 0.0, 0.52) * 0.28
        r_cal = np.clip(base_roughness + r_rel + crevice, 0.08, 0.96)
        rough_img = Image.fromarray((r_cal * 255.0).astype(np.uint8), mode="L")
    else:
        rough_img = generate_roughness_map(processed_arr, height, base_roughness=base_roughness)
    rough_path = MAPS_DIR / f"{tex_id}_roughness.png"
    rough_img.save(rough_path, format="PNG", compress_level=6)

    # 6. Optional Metallic Map (calibrated for true metallic materials)
    metal_img = None
    metal_path = None
    if aux_metal:
        m_raw = np.asarray(center_square_resize(Image.open(aux_metal).convert("L"), size), dtype=np.float32) / 255.0
        if meta.get("metallicStyle") == "mixed" or tex_id in {"corroded-riveted-steel", "oxidized-verdigris-copper"}:
            # Mixed oxidized/painted/bare metal: stretch Marigold's relative variation so rust/paint is dielectric & bare metal gleams
            lo, hi = np.percentile(m_raw, [8.0, 92.0])
            m_cal = np.clip((m_raw - lo) / max(hi - lo, 0.06), 0.0, 1.0) * 0.88 + 0.05
        else:
            # Clean metallic sheets (brass, titanium, aluminum, galvanized steel): high metallic with subtle seam/wear drop
            m_med = float(np.median(m_raw))
            m_cal = np.clip(0.88 + (m_raw - m_med) * 1.6 - np.clip(0.45 - height, 0.0, 0.45) * 0.55, 0.25, 0.98)
        metal_img = Image.fromarray((m_cal * 255.0).astype(np.uint8), mode="L")
        metal_path = MAPS_DIR / f"{tex_id}_metallic.png"
        metal_img.save(metal_path, format="PNG", compress_level=6)

    # 7. Studio 3D PBR Sphere render
    sphere_img = render_pbr_sphere(
        albedo_img,
        normal_img,
        rough_img,
        ao_img,
        metallic_img=metal_img,
        out_size=sphere_size,
        repeat=float(meta.get("sphereRepeat", 1.55)),
        normal_boost=float(meta.get("sphereNormalBoost", 1.35)),
    )
    sphere_path = SPHERE_DIR / f"{tex_id}.webp"
    sphere_img.save(sphere_path, format="WEBP", quality=90, method=6)

    palette = extract_palette(albedo_img, n_colors=5)

    included_maps = ["albedo", "normal", "roughness", "displacement", "ao"]
    files_dict = {
        "thumb": f"assets/thumbs/{tex_id}.webp",
        "sphere": f"assets/spheres/{tex_id}.webp",
        "albedo": f"assets/textures/{tex_id}.png",
        "normal": f"assets/maps/{tex_id}_normal.png",
        "roughness": f"assets/maps/{tex_id}_roughness.png",
        "displacement": f"assets/maps/{tex_id}_displacement.png",
        "ao": f"assets/maps/{tex_id}_ao.png",
    }
    sizes_dict = {
        "albedo": human_size(albedo_path),
        "albedoBytes": albedo_path.stat().st_size,
        "normal": human_size(normal_path),
        "roughness": human_size(rough_path),
        "displacement": human_size(disp_path),
        "ao": human_size(ao_path),
        "thumb": human_size(thumb_path),
        "sphere": human_size(sphere_path),
    }

    if metal_path is not None:
        included_maps.append("metallic")
        files_dict["metallic"] = f"assets/maps/{tex_id}_metallic.png"
        sizes_dict["metallic"] = human_size(metal_path)

    return {
        "id": tex_id,
        "title": meta.get("title", tex_id.replace("-", " ").title()),
        "titleEn": meta.get("titleEn", tex_id.replace("-", " ").title()),
        "category": meta.get("category", "その他"),
        "categoryEn": meta.get("categoryEn", "Other"),
        "categoryId": meta.get("categoryId", "other"),
        "description": meta.get("description", "AI生成およびシームレス処理を施した高精細PBRテクスチャ素材。"),
        "descriptionEn": meta.get(
            "descriptionEn",
            "High-detail seamless PBR texture generated with AI and procedural map synthesis.",
        ),
        "tags": meta.get("tags", [tex_id]),
        "resolution": f"{size}×{size}",
        "resolutionTier": res_tier,
        "width": size,
        "height": size,
        "maps": included_maps,
        "hqMultiPass": bool(hq_sources),
        "seamless": True,
        "license": "CC BY 4.0",
        "createdAt": meta.get("createdAt", date.today().isoformat()),
        "palette": palette,
        "files": files_dict,
        "sizes": sizes_dict,
    }


def build(
    size_arg: str = "auto",
    thumb_size: int = 512,
    sphere_size: int = 440,
    workers: int = 0,
    only: str = "",
) -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    SPHERE_DIR.mkdir(parents=True, exist_ok=True)

    meta_map: dict[str, dict] = {}
    if META_FILE.exists():
        meta_list = json.loads(META_FILE.read_text(encoding="utf-8"))
        for item in meta_list:
            meta_map[item["id"]] = item

    existing_map: dict[str, dict] = {}
    if only and OUT_JSON.exists():
        for item in json.loads(OUT_JSON.read_text(encoding="utf-8")).get("textures", []):
            existing_map[item["id"]] = item

    only_set = {s.strip() for s in only.split(",") if s.strip()} if only else None

    raw_files = sorted(
        [
            p
            for p in RAW_DIR.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
            and not any(p.stem.endswith(suf) for suf in AUX_SUFFIXES)
            and (only_set is None or p.stem in only_set)
        ],
        key=lambda p: p.name,
    )

    jobs = [(p, meta_map.get(p.stem, {}), size_arg, thumb_size, sphere_size) for p in raw_files]
    max_workers = workers if workers > 0 else max(1, min(os.cpu_count() or 2, 4))

    if max_workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            updated_entries = list(pool.map(_process_single, jobs))
    else:
        updated_entries = [_process_single(j) for j in jobs]

    if only_set is not None:
        for e in updated_entries:
            existing_map[e["id"]] = e
        entries = list(existing_map.values())
    else:
        entries = updated_entries

    order = {k: i for i, k in enumerate(meta_map.keys())}
    entries.sort(key=lambda e: (order.get(e["id"], 999), e["id"]))

    payload = {
        "generatedAt": date.today().isoformat(),
        "count": len(entries),
        "textures": entries,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done! Wrote {len(entries)} HQ PBR textures to {OUT_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build TEX.54K.DEV HQ PBR assets and catalog JSON.")
    parser.add_argument("--size", default="auto", help="Output resolution: auto, 1024, 2048, or 4096 (default: auto)")
    parser.add_argument("--thumb-size", type=int, default=512, help="Flat WebP thumbnail resolution")
    parser.add_argument("--sphere-size", type=int, default=440, help="3D Sphere WebP resolution")
    parser.add_argument("--only", default="", help="Comma-separated texture IDs to rebuild selectively")
    args = parser.parse_args()
    build(size_arg=args.size, thumb_size=args.thumb_size, sphere_size=args.sphere_size, only=args.only)
