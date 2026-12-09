# Texture-Distribution-source (TEX.54K.DEV HQ PBR Archive)

AI生成シームレステクスチャおよび **5〜6マップ構成の HQ PBR マテリアル**（Albedo / Normal / Roughness / Displacement / Ambient Occlusion / 必要時 Metallic + 3Dスフィア）の配布用リポジトリです。

## 収録フォーマット

- `assets/textures/<id>.png` — 1K / 2K / 4K シームレス Albedo（カラー）
- `assets/thumbs/<id>.webp` — 512×512 軽量フラットサムネイル
- `assets/spheres/<id>.webp` — 440×440 スタジオ照明 3D PBRスフィア（透過WebP）
- `assets/maps/<id>_normal.png` — OpenGL タンジェントスペース法線マップ
- `assets/maps/<id>_roughness.png` — ラフネスマップ
- `assets/maps/<id>_displacement.png` — Height / Displacement マップ
- `assets/maps/<id>_ao.png` — Ambient Occlusion（HBAO）マップ
- `assets/maps/<id>_metallic.png` — 金属素材のみ同梱
- `data/textures.json` — Webサイトが自動読み込みするカタログJSON

---

## HQ PBR 変換ワークフロー（Modal × Marigold v1.1・商用OK）

**ETH Zürich Marigold v1.1**（CreativeML Open RAIL++-M・商用利用可）を **Modal (L4 GPU)** 上で並列実行して、Albedo 1枚から **シームレス Normal / Height / Roughness / Metallic** を一括推定できます。

### 初回セットアップ（1回のみ）
```bash
pip install modal
modal setup
```

### テクスチャ追加＆HQ PBR一括生成
```bash
# 1. Nano Banana 4 等で生成した正方形Albedo画像を raw_textures/ に配置
#    例: raw_textures/weathered-concrete-wall.png

# 2. Modal GPU でニューラル Normal / Height / Roughness / Metallic を並列推定
modal run scripts/modal_pbr.py

# 3. AO・3Dスフィア・サムネ・textures.json を構築（元解像度に応じて 1K/2K/4K 自動判定）
python3 scripts/build_catalog.py

# 4. GitHub へ Push（CF Workers サイトへ再デプロイ不要で自動反映）
git add . && git commit -m "Add HQ PBR textures" && git push
```

> ※Modal を使わずに `python3 scripts/build_catalog.py` だけ実行した場合も、Scharr法線＋HBAO AO＋5マップがローカルCPUで自動生成されます。

## ライセンス

**CC BY 4.0（Creative Commons Attribution 4.0 International）** — 商用・非商用を問わず利用・改変可能。  
複数素材を使用する場合でも、クレジットに **`Textures by tex.54k.dev (CC BY 4.0)`** を1回記載するだけでOKです。詳細は [LICENSE](./LICENSE) を参照してください。
