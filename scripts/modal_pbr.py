#!/usr/bin/env python3
"""
TEX.54K.DEV — Serverless HQ PBR Estimator on Modal (Marigold v1.1, Commercial OK)
---------------------------------------------------------------------------------
Modal の GPU (L4) 上で ETH Zürich の商用利用可能オープンモデル (CreativeML Open RAIL++-M):
  - prs-eth/marigold-normals-v1-1          -> ニューラル法線マップ (OpenGL)
  - prs-eth/marigold-iid-appearance-v1-1   -> ニューラル Roughness / Metallic マップ
をラップパディング付きで並列推論し、周期2D FFT積分 (Frankot-Chellappa) により
継ぎ目のない高精度 Height(Displacement) マップまで一括生成します。

初回セットアップ:
  pip install modal
  modal setup

実行方法:
  cd Texture-Distribution-source
  modal run scripts/modal_pbr.py              # 未処理の raw_textures/* を並列処理
  modal run scripts/modal_pbr.py --force      # 全ファイルを再推論
  python3 scripts/build_catalog.py            # 3Dスフィア・AO・textures.json を構築
"""

from __future__ import annotations

import io
from pathlib import Path

import modal

APP_NAME = "tex54k-hq-pbr"
HF_CACHE_DIR = "/cache/huggingface"
NORMALS_MODEL_ID = "prs-eth/marigold-normals-v1-1"
INTRINSICS_MODEL_ID = "prs-eth/marigold-iid-appearance-v1-1"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
AUX_SUFFIXES = ("_height", "_displacement", "_roughness", "_metallic", "_normal", "_ao")

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name("tex54k-marigold-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.6.0",
        "torchvision>=0.21.0",
        "diffusers>=0.32.0",
        "transformers>=4.47.0",
        "accelerate>=1.2.0",
        "safetensors>=0.4.5",
        "pillow>=10.4.0",
        "numpy>=1.26.4",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
        }
    )
)


def _integrate_normals_fft(nx: "np.ndarray", ny: "np.ndarray", nz: "np.ndarray") -> "np.ndarray":
    """
    高域通過正則化付き・周期境界 2D FFT (Regularized Frankot-Chellappa 法) により、
    OpenGL 法線マップから低周波ムラのない継ぎ目なし Height (Displacement) [0, 1] を復元する。
    """
    import numpy as np

    h, w = nx.shape
    nz_safe = np.maximum(nz, 0.22)
    gx = -nx / nz_safe
    gy = ny / nz_safe

    gx = gx - np.mean(gx)
    gy = gy - np.mean(gy)

    wx = 2.0 * np.pi * np.fft.fftfreq(w)[None, :]
    wy = 2.0 * np.pi * np.fft.fftfreq(h)[:, None]
    r2 = wx * wx + wy * wy
    # Tikhonov high-pass cutoff (~w/22 px wavelength) prevents low-freq normal drift pillowing
    lam = (2.0 * np.pi / max(32.0, w / 22.0)) ** 2

    Gx = np.fft.fft2(gx)
    Gy = np.fft.fft2(gy)
    Z = (-1j * wx * Gx - 1j * wy * Gy) / (r2 + lam)
    Z[0, 0] = 0.0

    height = np.real(np.fft.ifft2(Z)).astype(np.float32)
    med = float(np.median(height))
    scale = float(np.percentile(np.abs(height - med), 99.0)) + 1e-5
    height = 0.55 + 0.43 * (height - med) / scale
    return np.clip(height, 0.0, 1.0)


@app.cls(
    gpu="L4",
    image=image,
    volumes={HF_CACHE_DIR: hf_volume},
    timeout=600,
    scaledown_window=60,
    max_containers=8,
)
class MarigoldPBR:
    @modal.enter()
    def load_models(self):
        import diffusers
        import torch

        self.normals_pipe = diffusers.MarigoldNormalsPipeline.from_pretrained(
            NORMALS_MODEL_ID,
            variant="fp16",
            torch_dtype=torch.float16,
            cache_dir=HF_CACHE_DIR,
        ).to("cuda")

        self.intrinsics_pipe = diffusers.MarigoldIntrinsicsPipeline.from_pretrained(
            INTRINSICS_MODEL_ID,
            variant="fp16",
            torch_dtype=torch.float16,
            cache_dir=HF_CACHE_DIR,
        ).to("cuda")

        hf_volume.commit()

    @modal.method()
    def estimate_one(
        self,
        tex_id: str,
        image_bytes: bytes,
        steps: int = 4,
        ensemble: int = 3,
        save_metallic: bool = False,
    ) -> dict[str, bytes]:
        """
        シームレステクスチャ1枚から以下を推論して PNG バイナリ辞書で返す:
          - normal: OpenGL タンジェントスペース法線マップ (RGB)
          - height: 周期FFT積分で復元した Height / Displacement マップ (L)
          - roughness: Marigold IID-Appearance 推定 Roughness マップ (L)
          - metallic: 金属成分が検出された場合（または always_metallic=True）のみ Metallic マップ (L)
        """
        import numpy as np
        import torch
        from PIL import Image

        src = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # 正方形クロップ
        w, h = src.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        sq = src.crop((left, top, left + side, top + side))

        # 推論解像度は 1024px まで（元が 2K/4K の場合は後段で元解像度へアップサンプル＋整合）
        infer_side = min(side, 1024)
        work = sq.resize((infer_side, infer_side), Image.Resampling.LANCZOS) if side != infer_side else sq
        arr = np.asarray(work, dtype=np.uint8)

        # 周囲 12.5% をラップパディングしてシームレス境界のコンテキストを保持
        pad = max(64, infer_side // 8)
        padded_arr = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="wrap")
        padded_img = Image.fromarray(padded_arr, mode="RGB")
        proc_res = min(1024, padded_img.size[0])

        with torch.inference_mode():
            # 1. Surface Normals (OpenGL vector field in [-1, 1])
            norm_out = self.normals_pipe(
                padded_img,
                num_inference_steps=steps,
                ensemble_size=ensemble,
                processing_resolution=proc_res,
            )
            pred_n = norm_out.prediction[0]  # (H, W, 3) float32 in [-1, 1]

            # 2. Intrinsic Appearance (Roughness & Metallicity)
            iid_out = self.intrinsics_pipe(
                padded_img,
                num_inference_steps=steps,
                ensemble_size=ensemble,
                processing_resolution=proc_res,
            )
            vis_iid = self.intrinsics_pipe.image_processor.visualize_intrinsics(
                iid_out.prediction,
                self.intrinsics_pipe.target_properties,
            )[0]

        # Crop exact center tile back out of padded prediction
        ph, pw = pred_n.shape[:2]
        # Scale pad coordinates if diffusers internally resized
        crop_y0 = round(pad * ph / padded_arr.shape[0])
        crop_x0 = round(pad * pw / padded_arr.shape[1])
        crop_y1 = ph - crop_y0
        crop_x1 = pw - crop_x0

        n_crop = pred_n[crop_y0:crop_y1, crop_x0:crop_x1, :]
        # Re-normalize unit normal vectors after cropping
        n_len = np.linalg.norm(n_crop, axis=-1, keepdims=True) + 1e-6
        n_crop = n_crop / n_len

        nx = n_crop[:, :, 0]
        ny = n_crop[:, :, 1]
        nz = np.clip(n_crop[:, :, 2], 0.0, 1.0)

        # Convert [-1, 1] -> [0, 255] OpenGL RGB normal map
        n_rgb = np.stack([(nx * 0.5 + 0.5) * 255.0, (ny * 0.5 + 0.5) * 255.0, (nz * 0.5 + 0.5) * 255.0], axis=-1)
        normal_img = Image.fromarray(np.clip(n_rgb, 0, 255).astype(np.uint8), mode="RGB")
        if normal_img.size != (side, side):
            normal_img = normal_img.resize((side, side), Image.Resampling.LANCZOS)

        # Periodic 2D FFT integration for seamless Height / Displacement
        height_arr = _integrate_normals_fft(nx, ny, nz)
        height_img = Image.fromarray(np.clip(height_arr * 255.0, 0, 255).astype(np.uint8), mode="L")
        if height_img.size != (side, side):
            height_img = height_img.resize((side, side), Image.Resampling.LANCZOS)

        def crop_pil_l(pil_img: Image.Image) -> Image.Image:
            g = pil_img.convert("L")
            gw, gh = g.size
            cy0 = round(pad * gh / padded_arr.shape[0])
            cx0 = round(pad * gw / padded_arr.shape[1])
            cropped = g.crop((cx0, cy0, gw - cx0, gh - cy0))
            if cropped.size != (side, side):
                cropped = cropped.resize((side, side), Image.Resampling.LANCZOS)
            return cropped

        rough_img = crop_pil_l(vis_iid["roughness"])
        metal_img = crop_pil_l(vis_iid["metallicity"])

        def to_png_bytes(im: Image.Image) -> bytes:
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            return buf.getvalue()

        result = {
            "id": tex_id.encode("utf-8"),
            "normal": to_png_bytes(normal_img),
            "height": to_png_bytes(height_img),
            "roughness": to_png_bytes(rough_img),
        }

        if save_metallic:
            result["metallic"] = to_png_bytes(metal_img)

        return result


@app.local_entrypoint()
def main(
    raw_dir: str = "raw_textures",
    force: bool = False,
    steps: int = 4,
    ensemble: int = 3,
    always_metallic: bool = False,
    only: str = "",
):
    import json

    raw_path = Path(raw_dir).resolve()
    if not raw_path.exists():
        raise SystemExit(f"Directory not found: {raw_path}")

    # Read catalog_meta.json to know which materials are true metals (avoid false metallic on concrete/stone/composites)
    meta_file = raw_path.parent / "data" / "catalog_meta.json"
    metal_ids: set[str] = set()
    if meta_file.exists():
        for item in json.loads(meta_file.read_text(encoding="utf-8")):
            if "isMetallic" in item:
                if item["isMetallic"]:
                    metal_ids.add(item["id"])
            elif item.get("categoryId") == "metal" and item.get("id") != "woven-carbon-fiber":
                metal_ids.add(item["id"])

    candidates = sorted(
        [
            p
            for p in raw_path.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
            and not any(p.stem.endswith(suf) for suf in AUX_SUFFIXES)
        ],
        key=lambda p: p.name,
    )

    if only:
        targets = {s.strip() for s in only.split(",") if s.strip()}
        candidates = [p for p in candidates if p.stem in targets]

    jobs: list[tuple[str, bytes, bool]] = []
    for p in candidates:
        tex_id = p.stem
        already = (
            (raw_path / f"{tex_id}_normal.png").exists()
            and (raw_path / f"{tex_id}_height.png").exists()
            and (raw_path / f"{tex_id}_roughness.png").exists()
        )
        if already and not force:
            print(f"[skip] {tex_id} (already has neural PBR maps; use --force to regenerate)")
            continue
        is_metal = always_metallic or (tex_id in metal_ids)
        jobs.append((tex_id, p.read_bytes(), is_metal))

    if not jobs:
        print("No textures to process.")
        return

    print(f"Dispatching {len(jobs)} texture(s) in parallel to Modal L4 GPUs (Marigold v1.1, ensemble={ensemble})...")
    worker = MarigoldPBR()

    ids = [j[0] for j in jobs]
    payloads = [j[1] for j in jobs]
    step_list = [steps] * len(jobs)
    ens_list = [ensemble] * len(jobs)
    metal_list = [j[2] for j in jobs]

    for res in worker.estimate_one.map(ids, payloads, step_list, ens_list, metal_list):
        tex_id = res["id"].decode("utf-8")
        # Remove stale metallic map if this material is not metallic
        stale_metal = raw_path / f"{tex_id}_metallic.png"
        if "metallic" not in res and stale_metal.exists():
            stale_metal.unlink()
        saved = []
        for map_key in ("normal", "height", "roughness", "metallic"):
            if map_key in res:
                out_file = raw_path / f"{tex_id}_{map_key}.png"
                out_file.write_bytes(res[map_key])
                saved.append(map_key)
        print(f"  ✓ {tex_id}: saved {', '.join(saved)}", flush=True)

    print("\nDone! Next step: run `python3 scripts/build_catalog.py` to build spheres, AO, and textures.json.")
