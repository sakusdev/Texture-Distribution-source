#!/usr/bin/env python3
"""
MATERIA Texture Catalog Builder
-------------------------------
raw_textures/ 内の高解像度テクスチャ画像から以下を自動生成します:
1. 1024x1024 正方形シームレス Albedo PNG (assets/textures/)
2. 軽量 WebP サムネイル 512x512 (assets/thumbs/)
3. PBR Normal Map PNG & Roughness Map PNG (assets/maps/)
4. カラーパレット抽出 & ファイルサイズ計測 -> data/textures.json 更新

使い方:
  python3 scripts/build_catalog.py
  python3 scripts/build_catalog.py --size 1024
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
    """低周波の照明ムラ・周辺減光を穏やかに補正してタイリング時の明暗段差を抑える。"""
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    blur_radius = max(16, arr.shape[0] // 10)
    low = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32)
    mean_rgb = low.mean(axis=(0, 1), keepdims=True)
    corrected = arr.astype(np.float32) - (low - mean_rgb) * strength
    return np.clip(corrected, 0, 255).astype(np.float32)


def _min_error_vertical_cut(error_band: np.ndarray) -> np.ndarray:
    """Image Quilting (Efros & Freeman) 動的計画法で最小誤差シーム経路を求める。"""
    h, w = error_band.shape
    dp = error_band.copy()
    back = np.zeros((h, w), dtype=np.int32)

    for y in range(1, h):
        prev = dp[y - 1]
        left = np.concatenate(([np.inf], prev[:-1]))
        mid = prev
        right = np.concatenate((prev[1:], [np.inf]))
        stacked = np.stack([left, mid, right], axis=0)
        best = np.argmin(stacked, axis=0)  # 0: -1, 1: 0, 2: +1
        dp[y] += stacked[best, np.arange(w)]
        back[y] = best - 1

    path = np.zeros(h, dtype=np.int32)
    path[-1] = int(np.argmin(dp[-1]))
    for y in range(h - 2, -1, -1):
        path[y] = int(np.clip(path[y + 1] + back[y + 1, path[y + 1]], 0, w - 1))
    return path


def _seam_blend_axis(arr: np.ndarray, axis: int, overlap_ratio: float = 0.16, feather: int = 18) -> np.ndarray:
    """
    指定軸方向に半分シフトし、中央境界を最小誤差カット + フェザリングでシームレス化する。
    axis=1: 左右シーム除去, axis=0: 上下シーム除去
    """
    work = arr if axis == 1 else np.transpose(arr, (1, 0, 2))
    h, w, _ = work.shape
    half = w // 2
    shifted = np.roll(work, half, axis=1)

    band_w = max(32, int(w * overlap_ratio))
    if band_w % 2 == 1:
        band_w += 1
    x0 = half - band_w // 2
    x1 = half + band_w // 2

    # shifted は中央 (x=half) に元の左右端の継ぎ目がある。
    # そこに元の画像 (work) の中央付近を最小誤差経路でパッチ合成すると継ぎ目が消える。
    patch = work[:, x0:x1, :]
    base = shifted[:, x0:x1, :]

    # 境界誤差マップ（パッチの左右端付近に強いペナルティを与え、必ず帯の中央を通るようにする）
    diff = np.mean((patch - base) ** 2, axis=2)

    # 左側カット: 0 .. band_w//2 - margin
    left_zone = diff[:, : band_w // 2]
    right_zone = diff[:, band_w // 2 :]

    cut_left = _min_error_vertical_cut(left_zone)
    cut_right = _min_error_vertical_cut(right_zone) + (band_w // 2)

    xs = np.arange(band_w)[None, :]
    # patch を採用するマスク (cut_left < x < cut_right で 1.0)
    mask = ((xs >= cut_left[:, None]) & (xs <= cut_right[:, None])).astype(np.float32)

    # 滑らかなフェザリングを適用
    mask_img = Image.fromarray((mask * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius=max(3, feather // 3))
    )
    soft_mask = np.asarray(mask_img, dtype=np.float32) / 255.0

    # 帯の両端は確実に 0.0 (shifted側) へフェードさせて不連続を防ぐ
    edge_taper = np.ones((1, band_w), dtype=np.float32)
    taper_len = max(6, band_w // 8)
    ramp = np.linspace(0.0, 1.0, taper_len, dtype=np.float32)
    edge_taper[0, :taper_len] = ramp
    edge_taper[0, -taper_len:] = ramp[::-1]
    soft_mask = soft_mask * edge_taper

    blended_band = patch * soft_mask[:, :, None] + base * (1.0 - soft_mask[:, :, None])
    out = shifted.copy()
    out[:, x0:x1, :] = blended_band
    # 元の位相に戻す
    out = np.roll(out, -half, axis=1)

    return out if axis == 1 else np.transpose(out, (1, 0, 2))


def make_seamless(arr: np.ndarray, mode: str = "auto") -> np.ndarray:
    """
    mode:
      - "preserve": 元画像のディテールとネイティブシームレス構造をそのまま保持
      - "auto"    : 端の不連続比を計測し、継ぎ目が目立つ場合のみ自動でシームレス合成
      - "quilted" : 照明均一化 + 左右・上下の最小誤差シーム合成（石材・布・紙・テラゾー向け）
      - "soft"    : 照明均一化 + 緩やかなエッジクロスフェード（幾何学パネル等の直線保持向け）
      - "none"    : 軽い照明均一化のみ
    """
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
        # 幾何学模様の直線を歪めにくい穏やかなコサインフェード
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

    # Default: quilted (horizontal then vertical)
    step1 = _seam_blend_axis(eq, axis=1, overlap_ratio=0.18, feather=20)
    step2 = _seam_blend_axis(step1, axis=0, overlap_ratio=0.18, feather=20)
    return step2


def generate_normal_map(albedo_arr: np.ndarray, strength: float = 2.4) -> Image.Image:
    """タイリング対応（ラップ境界）のSobelフィルタでタンジェントスペース法線マップを生成。"""
    lum = (
        0.299 * albedo_arr[:, :, 0]
        + 0.587 * albedo_arr[:, :, 1]
        + 0.114 * albedo_arr[:, :, 2]
    ) / 255.0

    # マルチスケール高さ表現（微細凹凸 + 中間凹凸）
    lum_img = Image.fromarray((lum * 255).astype(np.uint8))
    blur_mid = np.asarray(lum_img.filter(ImageFilter.GaussianBlur(radius=2.0)), dtype=np.float32) / 255.0
    height = lum * 0.65 + blur_mid * 0.35

    # ラップ境界 (np.roll) でシームレスを維持しつつ Sobel 勾配を計算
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
    """輝度と局所コントラストから実用的な PBR Roughness マップ（グレースケール）を生成。"""
    lum = (
        0.299 * albedo_arr[:, :, 0]
        + 0.587 * albedo_arr[:, :, 1]
        + 0.114 * albedo_arr[:, :, 2]
    ) / 255.0

    # 溝や暗い箇所ほど粗く（高く）、平滑なハイライト部ほどやや滑らかに
    centered = (0.5 - lum) * contrast
    rough = np.clip(base_roughness + centered, 0.12, 0.96)
    return Image.fromarray((rough * 255).astype(np.uint8), mode="L")


def extract_palette(img: Image.Image, n_colors: int = 5) -> list[str]:
    """量子化を使って代表的な HEX カラーパレットを抽出する。"""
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


def build(size: int = 1024, thumb_size: int = 512) -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_DIR.mkdir(parents=True, exist_ok=True)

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

        # 1. Save full-res Albedo PNG
        albedo_path = TEX_DIR / f"{tex_id}.png"
        albedo_img.save(albedo_path, format="PNG", optimize=True)

        # 2. Save WebP thumbnail
        thumb_img = albedo_img.resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        thumb_path = THUMB_DIR / f"{tex_id}.webp"
        thumb_img.save(thumb_path, format="WEBP", quality=86, method=6)

        # 3. Generate PBR Normal & Roughness maps
        normal_strength = float(meta.get("normalStrength", 2.4))
        base_roughness = float(meta.get("baseRoughness", 0.65))
        normal_img = generate_normal_map(processed_arr, strength=normal_strength)
        rough_img = generate_roughness_map(processed_arr, base_roughness=base_roughness)

        normal_path = MAPS_DIR / f"{tex_id}_normal.png"
        rough_path = MAPS_DIR / f"{tex_id}_roughness.png"
        normal_img.save(normal_path, format="PNG", optimize=True)
        rough_img.save(rough_path, format="PNG", optimize=True)

        palette = extract_palette(albedo_img, n_colors=5)

        entry = {
            "id": tex_id,
            "title": meta.get("title", tex_id.replace("-", " ").title()),
            "titleEn": meta.get("titleEn", tex_id.replace("-", " ").title()),
            "category": meta.get("category", "その他"),
            "categoryId": meta.get("categoryId", "other"),
            "description": meta.get(
                "description", "AI生成およびシームレス処理を施した高精細テクスチャ素材。"
            ),
            "tags": meta.get("tags", [tex_id]),
            "resolution": f"{size}×{size}",
            "width": size,
            "height": size,
            "seamless": True,
            "license": "CC0 1.0",
            "createdAt": meta.get("createdAt", date.today().isoformat()),
            "palette": palette,
            "files": {
                "thumb": f"assets/thumbs/{tex_id}.webp",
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
            },
        }
        entries.append(entry)

    # Preserve ordering from catalog_meta.json when available
    order = {k: i for i, k in enumerate(meta_map.keys())}
    entries.sort(key=lambda e: (order.get(e["id"], 999), e["id"]))

    payload = {
        "generatedAt": date.today().isoformat(),
        "count": len(entries),
        "textures": entries,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done! Wrote {len(entries)} textures to {OUT_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build MATERIA texture assets and catalog JSON.")
    parser.add_argument("--size", type=int, default=1024, help="Output square texture resolution (default: 1024)")
    parser.add_argument("--thumb-size", type=int, default=512, help="WebP thumbnail resolution (default: 512)")
    args = parser.parse_args()
    build(size=args.size, thumb_size=args.thumb_size)
