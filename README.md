# Texture-Distribution-source (TEX.54K.DEV Asset Archive)

AI生成シームレステクスチャおよびPBRマップ（Albedo / Normal / Roughness / 3Dスフィア）の配布用アセットリポジトリです。  
Webサイト本体（Cloudflare Workers / `Texture-Distribution-web`）から `/gh/*` エッジキャッシュ経由で配信されます。

## 収録フォーマット

- `assets/textures/<id>.png` — 1024×1024 シームレス Albedo（カラー）
- `assets/thumbs/<id>.webp` — 512×512 軽量フラットサムネイル
- `assets/spheres/<id>.webp` — 440×440 スタジオ照明レンダリング済み 3D PBRスフィア（透過WebP）
- `assets/maps/<id>_normal.png` — 1024×1024 タンジェントスペース法線マップ
- `assets/maps/<id>_roughness.png` — 1024×1024 ラフネスマップ
- `data/textures.json` — Webサイトが読み込むカタログ一覧JSON

## 新しいテクスチャを追加する手順

1. AIで生成した正方形テクスチャ（PNG / JPG）を `raw_textures/` に配置します（例: `raw_textures/dark-slate.png`）。
2. （任意）`data/catalog_meta.json` に日本語・英語タイトル、カテゴリ、タグ、説明文を追記します。
3. ビルドスクリプトを実行します（要 Python 3 + Pillow + NumPy）：
   ```bash
   python3 scripts/build_catalog.py
   ```
4. コミット＆Pushします：
   ```bash
   git add .
   git commit -m "Add new texture: dark-slate"
   git push
   ```
   Cloudflare Workers 側の再デプロイなしで、最大2分以内にWebサイトへ自動反映されます。

## ライセンス

**CC BY 4.0（Creative Commons Attribution 4.0 International）** — 商用・非商用を問わず利用・改変可能。  
複数素材を使用する場合でも、クレジットに **`Textures by tex.54k.dev (CC BY 4.0)`** を1回記載するだけでOKです。詳細は [LICENSE](./LICENSE) を参照してください。
