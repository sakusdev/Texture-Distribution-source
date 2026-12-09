# Texture-Distribution-source (MATERIA Asset Archive)

AI生成シームレステクスチャおよびPBRマップ（Albedo / Normal / Roughness）の配布用アセットリポジトリです。  
Webサイト本体（Cloudflare Workers）から `/gh/*` エッジキャッシュ経由で配信されます。

## 収録フォーマット

- `assets/textures/<id>.png` — 1024×1024 シームレス Albedo（カラー）
- `assets/thumbs/<id>.webp` — 512×512 軽量サムネイル
- `assets/maps/<id>_normal.png` — 1024×1024 タンジェントスペース法線マップ
- `assets/maps/<id>_roughness.png` — 1024×1024 ラフネスマップ
- `data/textures.json` — Webサイトが読み込むカタログ一覧JSON

## 新しいテクスチャを追加する手順

1. AIで生成した正方形テクスチャ（PNG / JPG）を `raw_textures/` に配置します（例: `raw_textures/dark-slate.png`）。
2. （任意）`data/catalog_meta.json` に日本語タイトル・カテゴリ・タグ・説明文を追記します。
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

**CC0 1.0 Universal（パブリックドメイン）** — 商用・非商用を問わず、クレジット表記なし・改変自由で利用できます。詳細は [LICENSE](./LICENSE) を参照してください。
