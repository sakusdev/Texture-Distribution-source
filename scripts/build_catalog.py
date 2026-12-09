#!/usr/bin/env python3
"""
TEX.54K.DEV Texture Catalog Builder
-----------------------------------
raw_textures/ 内の高解像度テクスチャ画像から以下を自動生成します:
1. 1024x1024 正方形シームレス Albedo PNG (assets/textures/)
2. 軽量 WebP サムネイル 512x512 (assets/thumbs/)
3. PBR Normal Map PNG & Roughness Map PNG (assets/maps/)
4. スタジオ照明・法線マッピング済み 3Dスフィア透過WebP 512x512 (assets/spheres/)
5. カラーパレット抽出 & ファイルサイズ計測 -> data/textures.json 更新
"""

from __future__ import annotations

import argparse
import json
import math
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


def center_square_resize(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    return cropped.resize((size, size), Image.Resampling.LANCZOS)


def equalize_illumination(arr: np.ndarray, strength: float = 0.65) -> np.ndarray:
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
            x0, x1 = half - bw // 2, half + bw // 2
            t = np.linspace(0, math.pi, bw, dtype=np.float32)
            alpha = (np.sin(t) ** 2)[None, :, None]
            res = shifted.copy()
            res[:, x0:x1, :] = work[:, x0:x1, :] * alpha + shifted[:, x0:x1, :] * (1.0 - alpha)
            res = np.roll(res, -half, axis=1)
            out = res if axis == 1 else np.transpose(res, (1, 0, 2))
        return out
    step1 = _seam_blend_axis(eq, axis=1, overlap_ratio=0.18, feather=20)
    return _seam_blend_axis(step1, axis=0, overlap_ratio=0.18, feather=20)


def generate_normal_map(albedo_arr: np.ndarray, strength: float = 2.4) -> Image.Image:
    lum = (
        0.299 * albedo_arr[:, :, 0]
        + 0.587 * albedo_arr[:, :, 1]
        + 0.114 * albedo_arr[:, :, 2]
    ) / 255.0

    lum_img = Image.fromarray((lum * 255).astype(np.uint8))
    blur_mid = np.asarray(lum_img.filter(ImageFilter.GaussianBlur(radius=2.0)), dtype=np.float32) / 255.0
    height = lum * 0.65 + blur_mid * 0.35

    tl = np.roll(np.roll(height, 1, axis=0), 1, axis=1)
    tc = np.roll(height, 1, axis=0)
    tr = np.roll(np.roll(height, 1, axis=0), -1, axis=1)
    ml = np.roll(height, 1, axis=1)
    mr = np.roll(height, -1, axis=1)
    bl = np.roll(np.roll(height, -1, axis=0), 1, axis=1)
    bc = np.roll(height, -1, axis=0)
    br = np.roll(np.roll(height, -1, axis=0), -1, axis=1)

    dx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
    dy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)

    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height)

    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= norm
    ny /= norm
    nz /= norm

    rgb = np.stack([(nx * 0.5 + 0.5) * 255, (ny * 0.5 + 0.5) * 255, (nz * 0.5 + 0.5) * 255], axis=-1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def generate_roughness_map(
    albedo_arr: np.ndarray, base_roughness: float = 0.62, contrast: float = 0.35
) -> Image.Image:
    lum = (
        0.299 * albedo_arr[:, :, 0]
        + 0.587 * albedo_arr[:, :, 1]
        + 0.114 * albedo_arr[:, :, 2]
    ) / 255.0
    centered = (0.5 - lum) * contrast
    rough = np.clip(base_roughness + centered, 0.12, 0.96)
    return Image.fromarray((rough * 255).astype(np.uint8), mode="L")


def _bilinear_sample(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Wrap-mode bilinear sampling on an HxWxC float32 texture."""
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
    out_size: int = 512,
    repeat: float = 1.6,
    normal_boost: float = 1.35,
) -> Image.Image:
    """
    2xスーパーサンプリングによるスタジオ品質の透過3Dマテリアルスフィアを生成する。
    ライト背景のカード上に置いたときに立体感・光沢・ソフトシャドウが美しく映える設計。
    """
    ss = out_size * 2
    albedo = np.asarray(albedo_img.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    normal_map = np.asarray(normal_img.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
    rough_map = np.asarray(rough_img.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    # Grid normalized to [-1.14, 1.14] so sphere sits cleanly with room for soft contact shadow below
    coords = np.linspace(-1.14, 1.14, ss, dtype=np.float32)
    xx, yy_raw = np.meshgrid(coords, coords)
    # Shift sphere center slightly up (-0.04) so contact shadow sits naturally beneath
    yy = -(yy_raw + 0.04)

    r2 = xx * xx + yy * yy
    mask = r2 <= 1.0
    r = np.sqrt(np.clip(r2, 0.0, 4.0))

    # Start with fully transparent RGBA canvas
    rgba = np.zeros((ss, ss, 4), dtype=np.float32)

    # 1. Soft studio contact shadow underneath the sphere
    sh_dx = xx / 0.82
    sh_dy = (yy_raw - 0.90) / 0.17
    sh_dist2 = sh_dx * sh_dx + sh_dy * sh_dy
    shadow_alpha = np.exp(-sh_dist2 * 2.6) * 0.24
    rgba[:, :, 0] = 0.06
    rgba[:, :, 1] = 0.08
    rgba[:, :, 2] = 0.14
    rgba[:, :, 3] = np.clip(shadow_alpha, 0.0, 1.0)

    # 2. Sphere geometry + TBN normal-mapped PBR shading
    sx = xx[mask]
    sy = yy[mask]
    sz = np.sqrt(np.clip(1.0 - r2[mask], 0.0, 1.0))

    # Subtle artistic tilt (pitch + yaw) for appealing UV framing
    yaw, pitch = 0.35, 0.18
    cy, sy_r = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rx = sx * cy + sz * sy_r
    rz1 = -sx * sy_r + sz * cy
    ry = sy * cp - rz1 * sp
    rz = sy * sp + rz1 * cp

    # Spherical UV with equirectangular wrap (2:1 horizontal to avoid squishing)
    u = (np.arctan2(rx, rz) / (2.0 * math.pi) + 0.5) * 2.0 * repeat
    v = (np.arccos(np.clip(ry, -1.0, 1.0)) / math.pi) * repeat

    # Convert albedo from sRGB to linear for physically plausible lighting
    alb_srgb = _bilinear_sample(albedo, u, v)
    alb_lin = np.power(np.clip(alb_srgb, 0.0, 1.0), 2.2)

    n_tan = _bilinear_sample(normal_map, u, v)
    rough = np.clip(_bilinear_sample(rough_map, u, v), 0.10, 0.96)

    # Construct orthonormal TBN on sphere surface in camera space
    N = np.stack([sx, sy, sz], axis=-1)
    # Tangent along longitude
    t_len = np.sqrt(sx * sx + sz * sz) + 1e-6
    T = np.stack([sz / t_len, np.zeros_like(sx), -sx / t_len], axis=-1)
    B = np.cross(N, T)

    tnx = n_tan[:, 0] * normal_boost
    tny = n_tan[:, 1] * normal_boost
    tnz = np.clip(n_tan[:, 2], 0.25, 1.0)
    W = T * tnx[:, None] + B * tny[:, None] + N * tnz[:, None]
    W /= np.linalg.norm(W, axis=-1, keepdims=True) + 1e-6

    # View vector (orthographic studio camera looking down -Z)
    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # Studio 3-point lighting: Warm softbox key (upper-left), cool fill (right), subtle top-back rim
    L_key = np.array([-0.58, 0.64, 0.72], dtype=np.float32)
    L_key /= np.linalg.norm(L_key)
    L_fill = np.array([0.72, 0.10, 0.55], dtype=np.float32)
    L_fill /= np.linalg.norm(L_fill)
    L_rim = np.array([0.35, 0.78, -0.45], dtype=np.float32)
    L_rim /= np.linalg.norm(L_rim)

    ndl_key = np.clip(np.sum(W * L_key, axis=-1), 0.0, 1.0)
    ndl_fill = np.clip(np.sum(W * L_fill, axis=-1), 0.0, 1.0)
    ndl_rim = np.clip(np.sum(W * L_rim, axis=-1), 0.0, 1.0)

    # GGX-like specular lobe
    H_key = L_key + V
    H_key /= np.linalg.norm(H_key)
    ndh_key = np.clip(np.sum(W * H_key, axis=-1), 0.0, 1.0)
    shininess = 6.0 + (1.0 - rough) ** 2.6 * 120.0
    spec_intensity = (0.04 + (1.0 - rough) ** 1.6 * 0.52) * ndl_key
    spec_key = np.power(ndh_key, shininess) * spec_intensity

    # Fresnel + studio hemisphere ambient (bright studio white floor bounce)
    ndv = np.clip(np.sum(W * V, axis=-1), 0.0, 1.0)
    fresnel = np.power(1.0 - ndv, 3.6)
    hemi = W[:, 1] * 0.5 + 0.5
    ambient_sky = np.array([0.34, 0.36, 0.41], dtype=np.float32)
    ambient_bounce = np.array([0.20, 0.20, 0.22], dtype=np.float32)
    ambient = ambient_bounce * (1.0 - hemi[:, None]) + ambient_sky * hemi[:, None]

    # Subtle spherical AO near outer limb so sphere reads crisply on white cards
    limb_ao = 0.84 + 0.16 * np.power(np.clip(sz, 0.0, 1.0), 0.45)

    key_col = np.array([1.12, 1.09, 1.04], dtype=np.float32)
    fill_col = np.array([0.34, 0.38, 0.46], dtype=np.float32)
    rim_col = np.array([0.48, 0.52, 0.62], dtype=np.float32)

    diffuse = alb_lin * (ambient + key_col * ndl_key[:, None] * 0.96 + fill_col * ndl_fill[:, None] * 0.55)
    specular = key_col * spec_key[:, None]
    rim = rim_col * (fresnel * (0.20 + 0.55 * ndl_rim))[:, None] * (0.28 + 0.55 * (1.0 - rough[:, None]))

    lin_col = (diffuse + specular + rim) * limb_ao[:, None]
    # Gentle ACES filmic tone map + linear->sRGB gamma
    mapped = (lin_col * (2.51 * lin_col + 0.03)) / (lin_col * (2.43 * lin_col + 0.59) + 0.14)
    srgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)

    # Anti-aliased edge feathering across last 1.5px at 2x resolution
    edge_alpha = np.clip((1.0 - r[mask]) / 0.0045, 0.0, 1.0)

    # Alpha-composite sphere over contact shadow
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


def build(size: int = 1024, thumb_size: int = 512, sphere_size: int = 440) -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    SPHERE_DIR.mkdir(parents=True, exist_ok=True)

    meta_map: dict[str, dict] = {}
    if META_FILE.exists():
        meta_list = json.loads(META_FILE.read_text(encoding="utf-8"))
        for item in meta_list:
            meta_map[item["id"]] = item

    raw_files = sorted(
        [p for p in RAW_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}],
        key=lambda p: p.name,
    )

    entries = []
    for raw_path in raw_files:
        tex_id = raw_path.stem
        meta = meta_map.get(tex_id, {})

        print(f"Processing: {tex_id} ...")
        img = Image.open(raw_path).convert("RGB")
        sq = center_square_resize(img, size)
        arr = np.asarray(sq, dtype=np.float32)

        seamless_mode = meta.get("seamlessMode", "auto")
        processed_arr = make_seamless(arr, mode=seamless_mode)
        albedo_img = Image.fromarray(np.clip(processed_arr, 0, 255).astype(np.uint8), mode="RGB")

        # 1. Albedo PNG
        albedo_path = TEX_DIR / f"{tex_id}.png"
        albedo_img.save(albedo_path, format="PNG", optimize=True)

        # 2. Flat WebP thumbnail
        thumb_img = albedo_img.resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        thumb_path = THUMB_DIR / f"{tex_id}.webp"
        thumb_img.save(thumb_path, format="WEBP", quality=86, method=6)

        # 3. PBR Normal & Roughness maps
        normal_strength = float(meta.get("normalStrength", 2.4))
        base_roughness = float(meta.get("baseRoughness", 0.65))
        normal_img = generate_normal_map(processed_arr, strength=normal_strength)
        rough_img = generate_roughness_map(processed_arr, base_roughness=base_roughness)

        normal_path = MAPS_DIR / f"{tex_id}_normal.png"
        rough_path = MAPS_DIR / f"{tex_id}_roughness.png"
        normal_img.save(normal_path, format="PNG", optimize=True)
        rough_img.save(rough_path, format="PNG", optimize=True)

        # 4. Pre-rendered studio 3D PBR Sphere thumbnail (transparent WebP)
        sphere_img = render_pbr_sphere(
            albedo_img,
            normal_img,
            rough_img,
            out_size=sphere_size,
            repeat=float(meta.get("sphereRepeat", 1.55)),
            normal_boost=float(meta.get("sphereNormalBoost", 1.35)),
        )
        sphere_path = SPHERE_DIR / f"{tex_id}.webp"
        sphere_img.save(sphere_path, format="WEBP", quality=90, method=6)

        palette = extract_palette(albedo_img, n_colors=5)
        res_tier = "1K" if size <= 1024 else ("2K" if size <= 2048 else "4K")

        entry = {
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
            "maps": ["albedo", "normal", "roughness"],
            "seamless": True,
            "license": "CC BY 4.0",
            "createdAt": meta.get("createdAt", date.today().isoformat()),
            "palette": palette,
            "files": {
                "thumb": f"assets/thumbs/{tex_id}.webp",
                "sphere": f"assets/spheres/{tex_id}.webp",
                "albedo": f"assets/textures/{tex_id}.png",
                "normal": f"assets/maps/{tex_id}_normal.png",
                "roughness": f"assets/maps/{tex_id}_roughness.png",
            },
            "sizes": {
                "albedo": human_size(albedo_path),
                "albedoBytes": albedo_path.stat().st_size,
                "normal": human_size(normal_path),
                "roughness": human_size(rough_path),
                "thumb": human_size(thumb_path),
                "sphere": human_size(sphere_path),
            },
        }
        entries.append(entry)

    order = {k: i for i, k in enumerate(meta_map.keys())}
    entries.sort(key=lambda e: (order.get(e["id"], 999), e["id"]))

    payload = {
        "generatedAt": date.today().isoformat(),
        "count": len(entries),
        "textures": entries,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done! Wrote {len(entries)} textures (with 3D PBR spheres) to {OUT_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build TEX.54K.DEV texture assets and catalog JSON.")
    parser.add_argument("--size", type=int, default=1024, help="Output square texture resolution (default: 1024)")
    parser.add_argument("--thumb-size", type=int, default=512, help="Flat WebP thumbnail resolution (default: 512)")
    parser.add_argument("--sphere-size", type=int, default=440, help="3D Sphere WebP resolution (default: 440)")
    args = parser.parse_args()
    build(size=args.size, thumb_size=args.thumb_size, sphere_size=args.sphere_size)
