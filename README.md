# ColorQR

1 モジュールあたり 3 bit の MCY 8 色（White / Cyan / Magenta / Yellow / Blue / Green / Red / Black）を用い、標準 QR コードと同一の幾何構造・バージョン体系のまま **約 3 倍のデータ容量**を実現するエンコーダ／デコーダおよび Web PWA です。

## Web アプリ

ブラウザ上でカメラ読み取り・画像デコード・PNG 生成が動作します（インストール可能な PWA 対応）。

- **GitHub Pages**: https://lambda-haru.github.io/ColorQR/

## 主な特徴

- **3 倍容量・標準構造**: V1〜V40 および誤り訂正レベル L / M / Q / H に対応し、3 チャンネルを統合した Reed-Solomon インターリーブにより単一色の劣化にも対応します。
- **独自低周波 8 マスク**: 光学ボケや JPEG 4:2:0 色差間引きに強い低周波 8 パターンと 3 層同時カラー光学ペナルティ（512 通り探索）を採用しています（詳細は [docs/mask_spec.md](docs/mask_spec.md)）。
- **純粋白黒ファインダー + K-means 校正**: 3 隅のファインダーパターンは標準と同じ白黒構成を保ち、白リング・黒コアによる照明正規化と事前分布付き K-means クラスタリングで色を判定します。
- **Python ⇄ TypeScript 完全互換**: Python CLI と Web PWA のエンコード／デコード仕様はビット単位で一致しています。

## 使い方

### Python CLI

```bash
pip install -e .
# またはインストールせずに実行: PYTHONPATH=src python3 -m colorqr ...

# ColorQR の生成
colorqr encode "Hello ColorQR!" -o out.png

# デコード（--info でバージョンやマスク情報も表示）
colorqr decode out.png --info

# 標準 QR コードとのサイズ比較（pip install -e ".[compare]" が必要）
colorqr compare "Hello ColorQR!" -o out_dir

# 容量表の表示
colorqr info -v 27
```

### Web PWA（ローカル実行）

```bash
cd web
npm install
npm run dev        # HTTP 開発サーバ
npm run dev:https  # 自己署名証明書を用いた HTTPS 開発サーバ（スマホ検証用）
```

### テスト

```bash
pytest -v
cd web && npm test && npm run build
```

## ライセンス・商標

- **ライセンス**: [MIT License](LICENSE)
- **商標について**:
  - QRコードは株式会社デンソーウェーブの登録商標です。
  - QR Code is a registered trademark of DENSO WAVE INCORPORATED.
  - 本プロジェクトは独立して開発されたものであり、株式会社デンソーウェーブとは関係ありません。
