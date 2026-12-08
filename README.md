# ColorQR

1 モジュールあたり 3 bit の CMY 8 色（White / Cyan / Magenta / Yellow / Blue / Green / Red / Black）を用い、標準 QR コードと同一の正方形グリッド構造（`V1〜V40`, 誤り訂正レベル `L / M / Q / H`）・同一パリティ予算のまま **約 3 倍のデータ容量**と高い光学・ノイズ耐性を両立するエンコーダ／デコーダおよび Web PWA です。

加えて、モジュール境界に縛られない **1px 連続帯のアナログ RGB 音声記録モード（Float Audio ColorQR）** も統合しています。

## Web アプリ（PWA）

ブラウザ上でリアルタイムカメラ読み取り（自動ズーム・遠距離検出ヒント対応）・画像ファイルデコード・PNG 生成・連続音声 ColorQR の生成／再生／WAV 保存が動作します。

- **GitHub Pages**: https://lambda-haru.github.io/ColorQR/

## アーキテクチャと主な特徴

### 1. 標準 8 色データ ColorQR（軟判定 QC-LDPC + BICM-ID 構成）

標準 QR 規格準拠の容量テーブル（例：`V1-H` `27B` / `V1-L` `57B` 〜 `V40-L` `8,868B`）を一切減らさずに誤り訂正限界と実写耐性を引き上げるため、ISO/IEC 23634 (JAB Code) の知見も踏まえた以下のパイプラインを Python / TypeScript 双方に実装しています。

- **系統 QC-LDPC + 適応 CRC + BICM-ID**:
  - デュアル対角パリティ構造の系統 QC-LDPC（`V1..40 × L/M/Q/H` 全 160 仕様で線形時間エンコード・パンクチャ 0）と適応 CRC（`V1`: `CRC-16` 2B / `V2..40`: `CRC-32` 4B）を採用。
  - 硬判定 thresholding を行わず、8 色ガウス／マハラノビス事後確率（`logp8`）からビット LLR を算出して Normalized Min-Sum BP へ入力し、中間外部 LLR をデマッパへフィードバックする **BICM-ID** 反復復号を実行。未収束時には未満足チェック数ゲート付きの下位 `|LLR|` **Chase 反転救済** および単一チャネル（`Y/C/M`）全損スイープを行います。
- **S-random 3D 散布インターリーブ**:
  - 空間距離制約付きの 3 チャネル独立置換により、隣接ビットの物理集中と `C/M/Y` 偏りを排除し、すべての検査ノードへ 3 色を `1/3` ずつ均等分散させます。
- **128 通りカラー特化マスク & 統一 90-bit 軟 ML Format Info**:
  - 8 種の `2×2` ブロック基底白色化 × 16 種の低周波位相から成る **128 通りのマスク** を、8 色出現均等度・補色隣接衝突（`W↔K`, `R↔C`, `G↔M`, `B↔Y` 等）・`M` チャネル偽ファインダ／連続ランで評価・選択。
  - Format Info は 30 モジュール × 3 チャネル（`90 bit`）すべてで同一の `(45, 9)` 高距離符号（`d_min = 34`）を共有し、512 仮説の軟判定 ML 相関で復号します。
- **容量消費ゼロのハイブリッド 8 色パイロット & 2 段階光学逆補正**:
  - 3 つの `7×7` ファインダ・Version 情報・アライメント中央十字は純白黒のまま維持して高速幾何検出を保ちつつ、Timing パターン（緑 `G` チャネル `0/255` 交互を完全保存）とアライメント対角セルに全 8 基準色を容量ゼロで埋め込んでいます。
  - **Pass 1** で 4 隅（`TL/TR/BL` ＋ `V>=2` BR アライメント）照明補間・トリム付き `3×3` アフィン色混合（クロストーク）逆算・パイロット／データ併用 MAD チャネル別分散重み付けを行い、失敗時のみ **Pass 2** で機能パターンエッジから推定した **2D Wiener FFT PSF 逆畳み込み** と Format 確定セル自己再較正を発動します。

### 2. 連続 1px 音声 ColorQR（Float Audio モード）

- **1px 縦連続時間インターリーブ RGB 帯**:
  - マスクを掛けず（`mask_id = 0`）、`AUDIO_FORMAT_MASK = 0x2B2A` の Format Info と `RS(30, 12)` の 80 モジュールヘッダに続き、左から右へ蛇行する 1px 連続カラー帯へ PCM 音声波形を直接記録します（`V4〜V40`, `long: 4kHz` / `balanced: 6kHz` / `clear: 8kHz` プロファイル）。
- **48 セル 16 色浮動小数パイロット較正**:
  - TL/TR/BL に配置した 16 色（`R4 / G8 / B4 + Mid-Grey + White`）× 3 隅の計 48 パイロットからトーンカーブ逆補間とクロストーク除去を行い、連続音声を復元します。

### 3. Python ⇄ TypeScript 完全互換 & ビジョンパイプライン

- Python コア（`src/colorqr/`）と Web 側 TypeScript コア（`web/src/core/`）は `SplitMix32` 乱数・QC-LDPC 行列・Format Info・S-random 置換・128 マスクのすべてがビット単位で完全一致しています。
- ブラウザ側ビジョンパイプライン（`web/src/vision/`）はホモグラフィ＋アライメントメッシュ補正、遠距離微小コードへの自動ズームヒント（`AutoZoomController`）、Web Worker バックグラウンドスキャンに対応しています。

## ディレクトリ構成

- `src/colorqr/` — Python エンコーダ／デコーダ・QC-LDPC・光学較正・音声コーデック・CLI
- `tests/` — Python 単体／耐性・音声・CLI テスト
- `web/src/core/` — TypeScript コア（Python とビット完全一致）
- `web/src/vision/` — カメラフレーム検出・ホモグラフィ・サンプリング・自動ズーム制御
- `web/tests/` — TypeScript コア・Python ⇄ TS クロス互換・カメラシミュレーションテスト

## 使い方

### Python CLI

必要環境: Python 3.10 以上（`numpy`, `Pillow`。比較機能には `qrcode`、テストには `pytest`）。

```bash
pip install -e .
# またはインストールせずに実行: PYTHONPATH=src python3 -m colorqr ...

# テキスト / バイナリの ColorQR 生成（zlib 自動圧縮・拡張子メタデータ埋め込み対応）
colorqr encode "Hello ColorQR!" -o out.png
colorqr encode -f document.pdf -e Q -o out.png

# 連続 1px 音声 ColorQR の生成（WAV -> PNG）
colorqr encode-audio voice.wav -o audio_qr.png --profile balanced

# デコード（標準データ / 音声 ColorQR を自動判別）
colorqr decode out.png --info
colorqr decode audio_qr.png -o restored.wav --info

# 標準 QR コードとのサイズ比較（pip install -e ".[compare]" が必要）
colorqr compare "Hello ColorQR!" -o out_dir

# 容量表の表示
colorqr info -v 27
```

### Web PWA（ローカル開発・実機カメラ検証）

```bash
cd web
npm install
npm run dev        # HTTP 開発サーバ
npm run dev:https  # 自己署名証明書を用いた HTTPS 開発サーバ（スマートフォンカメラ検証用）
npm run build      # TypeScript 型チェック (tsc --noEmit) + Vite プロダクションビルド
```

## テスト

Python テスト、Web ビルド、および TypeScript / Python⇄TS クロス互換 / ビジョンシミュレーションテストを実行できます。

```bash
pytest -v
cd web && npm run build && npm test
```

## ライセンス・商標

- **ライセンス**: [MIT License](LICENSE)
- **商標について**:
  - QRコードは株式会社デンソーウェーブの登録商標です。
  - QR Code is a registered trademark of DENSO WAVE INCORPORATED.
  - 本プロジェクトは独立して開発されたものであり、株式会社デンソーウェーブとは関係ありません。
