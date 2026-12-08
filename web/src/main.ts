import "./style.css";
import { encodeAudioMatrix, encodeMatrix, matrixToRgba } from "./core/codec.ts";
import {
  extractExtensionFromFilename,
  normalizeExtension,
} from "./core/dataEncoding.ts";
import { AudioProfile, type CompressMode, type DecodeResult, ECLevel } from "./core/types.ts";
import { AutoZoomController } from "./vision/autoZoom.ts";
import { AudioFocusStabilizer } from "./vision/focusStabilizer.ts";
import type { Point2D } from "./vision/homography.ts";
import { scanRgbaFrameWithHint } from "./vision/pipeline.ts";
import {
  MicAudioRecorder,
  PcmPlayer,
  decodeAudioBlobToPcm16,
  formatAudioTime,
} from "./webAudio.ts";
import type { WorkerScanRequest, WorkerScanResponse } from "./worker/scannerWorker.ts";

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js", { scope: "./" }).catch(() => {});
  });
}

const app = document.querySelector<HTMLDivElement>("#app")!;
app.innerHTML = `
  <header class="app-header">
    <div class="brand">
      <span class="brand-dots" aria-hidden="true">
        <span class="dot dot-c"></span>
        <span class="dot dot-m"></span>
        <span class="dot dot-y"></span>
      </span>
      <h1>ColorQR</h1>
    </div>
    <span class="badge">MCY + Float Audio</span>
  </header>

  <nav class="tabs" role="tablist">
    <button type="button" class="tab-btn active" data-tab="scan" role="tab" aria-selected="true">スキャン</button>
    <button type="button" class="tab-btn" data-tab="generate" role="tab" aria-selected="false">生成</button>
  </nav>

  <section id="panel-scan" class="panel active">
    <div id="https-banner" class="banner hidden">
      カメラ起動には HTTPS 接続が必要です。HTTP 環境では下の「画像から読み取る」をご利用ください。
    </div>

    <div class="viewport-wrap">
      <video id="camera-video" playsinline muted autoplay></video>
      <canvas id="overlay-canvas"></canvas>
      <div id="viewport-placeholder" class="viewport-placeholder">
        <strong>カメラ待機中</strong>
        <span>「カメラ開始」を押すか、画像ファイルを選択してください</span>
      </div>
    </div>

    <div class="controls-row">
      <button type="button" id="btn-camera" class="btn btn-primary">カメラ開始</button>
      <button type="button" id="btn-torch" class="btn hidden">ライト</button>
      <button type="button" id="btn-zoom" class="btn hidden">1x</button>
      <label class="btn" for="scan-file-input">画像から読み取る</label>
      <input id="scan-file-input" class="sr-only-input" type="file" accept="image/*" />
    </div>

    <div id="scan-status" class="status-line"></div>

    <div id="result-card" class="card hidden">
      <div class="card-header">
        <strong>読み取り結果</strong>
        <span id="result-meta" class="badge"></span>
      </div>
      <div id="scan-audio-player" class="audio-box hidden">
        <div class="audio-player-row">
          <button type="button" id="btn-scan-audio-play" class="btn btn-primary">▶ 再生</button>
          <div class="audio-progress-wrap">
            <div class="audio-progress-track">
              <div id="scan-audio-progress" class="audio-progress-fill"></div>
            </div>
            <div class="audio-time-row">
              <span id="scan-audio-time">0:00 / 0:00</span>
              <span id="scan-audio-stats"></span>
            </div>
          </div>
        </div>
      </div>
      <pre id="result-body" class="result-body"></pre>
      <div class="controls-row">
        <a id="btn-open-url" class="btn btn-accent hidden" target="_blank" rel="noopener noreferrer">リンクを開く</a>
        <button type="button" id="btn-copy" class="btn">コピー</button>
        <button type="button" id="btn-save-bin" class="btn">保存</button>
        <button type="button" id="btn-resume" class="btn btn-primary">続けてスキャン</button>
      </div>
    </div>
  </section>

  <section id="panel-generate" class="panel">
    <div class="mode-switch" role="tablist" aria-label="生成モード">
      <button type="button" class="mode-btn active" data-gen-mode="data">テキスト / ファイル</button>
      <button type="button" class="mode-btn" data-gen-mode="audio">音声 (浮動小数)</button>
    </div>

    <div id="gen-data-field" class="field">
      <label for="gen-text">格納するテキスト</label>
      <textarea id="gen-text" placeholder="URLやテキストを入力..."></textarea>
    </div>

    <div id="gen-data-file-row" class="controls-row">
      <label class="btn" for="gen-file-input">ファイルを読み込む</label>
      <input id="gen-file-input" class="sr-only-input" type="file" />
      <button type="button" id="btn-clear-file" class="btn hidden">テキスト入力に戻す</button>
    </div>

    <div id="gen-data-options" class="options-grid">
      <div class="field">
        <label for="gen-ec">誤り訂正レベル</label>
        <select id="gen-ec">
          <option value="L">L (約7%)</option>
          <option value="M" selected>M (約15%)</option>
          <option value="Q">Q (約25%)</option>
          <option value="H">H (約30%)</option>
        </select>
      </div>
      <div class="field">
        <label for="gen-compress">zlib 圧縮</label>
        <select id="gen-compress">
          <option value="auto" selected>自動 (auto)</option>
          <option value="on">常に圧縮 (on)</option>
          <option value="off">無圧縮 (off)</option>
        </select>
      </div>
    </div>

    <div id="gen-audio-controls" class="controls-row hidden">
      <button type="button" id="btn-mic-record" class="btn btn-primary">録音開始</button>
      <label class="btn" for="gen-audio-file">音声ファイルを読み込む</label>
      <input id="gen-audio-file" class="sr-only-input" type="file" accept="audio/*" />
      <button type="button" id="btn-clear-audio" class="btn hidden">クリア</button>
    </div>

    <div id="gen-audio-preview" class="audio-box hidden">
      <div class="audio-player-row">
        <button type="button" id="btn-gen-audio-play" class="btn">▶ 音声を確認再生</button>
        <div class="audio-progress-wrap">
          <div class="audio-progress-track">
            <div id="gen-audio-progress" class="audio-progress-fill"></div>
          </div>
          <div class="audio-time-row">
            <span id="gen-audio-time">0:00 / 0:00</span>
            <span id="gen-audio-summary"></span>
          </div>
        </div>
      </div>
    </div>

    <div id="gen-audio-options" class="options-grid hidden">
      <div class="field">
        <label for="gen-audio-profile">音声プロファイル</label>
        <select id="gen-audio-profile">
          <option value="balanced" selected>バランス (6kHz · 1px連続 · 推奨)</option>
          <option value="long">長時間 (4kHz · 1px連続 · 長尺)</option>
          <option value="clear">高音質 (8kHz · 1px連続 · 明瞭)</option>
        </select>
      </div>
      <div class="field">
        <label for="gen-audio-ec">誤り訂正レベル</label>
        <select id="gen-audio-ec">
          <option value="L">L (約20%冗長 · 長時間)</option>
          <option value="M" selected>M (約34%冗長 · 推奨)</option>
          <option value="Q">Q (約46%冗長 · 高耐性)</option>
          <option value="H">H (約56%冗長 · 最高耐性)</option>
        </select>
      </div>
    </div>

    <div id="gen-status" class="status-line"></div>

    <div id="preview-box" class="preview-box is-empty">
      <canvas id="qr-preview" class="hidden"></canvas>
      <span id="gen-placeholder" class="preview-placeholder">テキストを入力またはファイルを選択すると生成されます</span>
    </div>

    <div class="controls-row">
      <span id="gen-meta" class="badge"></span>
      <button type="button" id="btn-download-png" class="btn btn-primary">PNGを保存</button>
    </div>
  </section>

  <footer class="app-footer">
    <p>ColorQR — MIT License</p>
    <p>QRコードは株式会社デンソーウェーブの登録商標です。</p>
  </footer>
`;

// Elements
const tabButtons = document.querySelectorAll<HTMLButtonElement>(".tab-btn");
const panelScan = document.querySelector<HTMLElement>("#panel-scan")!;
const panelGenerate = document.querySelector<HTMLElement>("#panel-generate")!;

const httpsBanner = document.querySelector<HTMLDivElement>("#https-banner")!;
const videoEl = document.querySelector<HTMLVideoElement>("#camera-video")!;
const overlayCanvas = document.querySelector<HTMLCanvasElement>("#overlay-canvas")!;
const placeholderEl = document.querySelector<HTMLDivElement>("#viewport-placeholder")!;
const btnCamera = document.querySelector<HTMLButtonElement>("#btn-camera")!;
const btnTorch = document.querySelector<HTMLButtonElement>("#btn-torch")!;
const btnZoom = document.querySelector<HTMLButtonElement>("#btn-zoom")!;
const scanFileInput = document.querySelector<HTMLInputElement>("#scan-file-input")!;
const scanStatus = document.querySelector<HTMLDivElement>("#scan-status")!;
const resultCard = document.querySelector<HTMLDivElement>("#result-card")!;
const resultMeta = document.querySelector<HTMLSpanElement>("#result-meta")!;
const scanAudioPlayerEl = document.querySelector<HTMLDivElement>("#scan-audio-player")!;
const btnScanAudioPlay = document.querySelector<HTMLButtonElement>("#btn-scan-audio-play")!;
const scanAudioProgress = document.querySelector<HTMLDivElement>("#scan-audio-progress")!;
const scanAudioTime = document.querySelector<HTMLSpanElement>("#scan-audio-time")!;
const scanAudioStats = document.querySelector<HTMLSpanElement>("#scan-audio-stats")!;
const resultBody = document.querySelector<HTMLPreElement>("#result-body")!;
const btnOpenUrl = document.querySelector<HTMLAnchorElement>("#btn-open-url")!;
const btnCopy = document.querySelector<HTMLButtonElement>("#btn-copy")!;
const btnSaveBin = document.querySelector<HTMLButtonElement>("#btn-save-bin")!;
const btnResume = document.querySelector<HTMLButtonElement>("#btn-resume")!;

const genModeButtons = document.querySelectorAll<HTMLButtonElement>(".mode-btn");
const genDataField = document.querySelector<HTMLDivElement>("#gen-data-field")!;
const genDataFileRow = document.querySelector<HTMLDivElement>("#gen-data-file-row")!;
const genDataOptions = document.querySelector<HTMLDivElement>("#gen-data-options")!;
const genText = document.querySelector<HTMLTextAreaElement>("#gen-text")!;
const genFileInput = document.querySelector<HTMLInputElement>("#gen-file-input")!;
const btnClearFile = document.querySelector<HTMLButtonElement>("#btn-clear-file")!;
const genEc = document.querySelector<HTMLSelectElement>("#gen-ec")!;
const genCompress = document.querySelector<HTMLSelectElement>("#gen-compress")!;

const genAudioControls = document.querySelector<HTMLDivElement>("#gen-audio-controls")!;
const btnMicRecord = document.querySelector<HTMLButtonElement>("#btn-mic-record")!;
const genAudioFile = document.querySelector<HTMLInputElement>("#gen-audio-file")!;
const btnClearAudio = document.querySelector<HTMLButtonElement>("#btn-clear-audio")!;
const genAudioPreview = document.querySelector<HTMLDivElement>("#gen-audio-preview")!;
const btnGenAudioPlay = document.querySelector<HTMLButtonElement>("#btn-gen-audio-play")!;
const genAudioProgress = document.querySelector<HTMLDivElement>("#gen-audio-progress")!;
const genAudioTime = document.querySelector<HTMLSpanElement>("#gen-audio-time")!;
const genAudioSummary = document.querySelector<HTMLSpanElement>("#gen-audio-summary")!;
const genAudioOptions = document.querySelector<HTMLDivElement>("#gen-audio-options")!;
const genAudioProfile = document.querySelector<HTMLSelectElement>("#gen-audio-profile")!;
const genAudioEc = document.querySelector<HTMLSelectElement>("#gen-audio-ec")!;

const genStatus = document.querySelector<HTMLDivElement>("#gen-status")!;
const previewBox = document.querySelector<HTMLDivElement>("#preview-box")!;
const qrPreview = document.querySelector<HTMLCanvasElement>("#qr-preview")!;
const genPlaceholder = document.querySelector<HTMLSpanElement>("#gen-placeholder")!;
const genMeta = document.querySelector<HTMLSpanElement>("#gen-meta")!;
const btnDownloadPng = document.querySelector<HTMLButtonElement>("#btn-download-png")!;

const scanPcmPlayer = new PcmPlayer();
const genPcmPlayer = new PcmPlayer();
const micRecorder = new MicAudioRecorder();

if (!window.isSecureContext) {
  httpsBanner.classList.remove("hidden");
}

// ---------------------------------------------------------------------------
// Tab switching
// ---------------------------------------------------------------------------
let currentTab: "scan" | "generate" = "scan";
for (const btn of tabButtons) {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab as "scan" | "generate";
    currentTab = tab;
    for (const b of tabButtons) {
      const isAct = b.dataset.tab === tab;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-selected", String(isAct));
    }
    panelScan.classList.toggle("active", tab === "scan");
    panelGenerate.classList.toggle("active", tab === "generate");
    if (tab !== "scan") {
      stopCamera();
      stopScanAudioPlayback();
    }
    if (tab !== "generate") {
      stopGenAudioPlayback();
      if (micRecorder.isRecording()) {
        micRecorder.abort();
        btnMicRecord.classList.remove("btn-recording");
        btnMicRecord.textContent = "録音開始";
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Scanner & Web Worker
// ---------------------------------------------------------------------------
const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d", { willReadFrequently: true })!;
let mediaStream: MediaStream | null = null;
let torchOn = false;
let zoomPresets: number[] = [1];
let autoZoom: AutoZoomController | null = null;
let autoZoomMode = true;
let currentZoom = 1.0;
let zoomModeIndex = 0;
let zoomApplying = false;
let scanningPaused = false;
const audioFocusStabilizer = new AudioFocusStabilizer();
let rafId = 0;
let workerBusy = false;
let reqSeq = 0;
let lastDecodeResult: DecodeResult | null = null;
let lastQuad: readonly [Point2D, Point2D, Point2D, Point2D] | null = null;
let quadTimestamp = 0;
let lastHintQuad: readonly [Point2D, Point2D, Point2D, Point2D] | null = null;
let hintTimestamp = 0;

let worker: Worker | null = null;
const pendingCallbacks = new Map<number, (res: WorkerScanResponse) => void>();

function getWorker(): Worker | null {
  if (worker) return worker;
  if (typeof Worker === "undefined") return null;
  try {
    worker = new Worker(new URL("./worker/scannerWorker.ts", import.meta.url), {
      type: "module",
    });
    worker.onmessage = (ev: MessageEvent<WorkerScanResponse>) => {
      const cb = pendingCallbacks.get(ev.data.id);
      if (cb) {
        pendingCallbacks.delete(ev.data.id);
        cb(ev.data);
      }
    };
    return worker;
  } catch {
    return null;
  }
}

async function runScanInWorkerOrMain(
  imageData: ImageData,
  liveCamera = false,
): Promise<WorkerScanResponse> {
  const w = getWorker();
  if (!w) {
    const detail = await scanRgbaFrameWithHint(
      imageData.data,
      imageData.width,
      imageData.height,
      { liveCamera },
    );
    return {
      id: ++reqSeq,
      found: detail.output !== null,
      output: detail.output,
      hint: detail.hint,
    };
  }
  const id = ++reqSeq;
  const copy = new Uint8ClampedArray(imageData.data);
  const req: WorkerScanRequest = {
    id,
    width: imageData.width,
    height: imageData.height,
    buffer: copy.buffer,
    liveCamera,
  };
  return new Promise((resolve) => {
    pendingCallbacks.set(id, resolve);
    w.postMessage(req, [copy.buffer]);
  });
}

function setScanStatus(msg: string, isError = false): void {
  scanStatus.textContent = msg;
  scanStatus.classList.toggle("error", isError);
}

function drawOverlayQuad(
  ctx: CanvasRenderingContext2D,
  quad: readonly [Point2D, Point2D, Point2D, Point2D],
  scale: number,
  ox: number,
  oy: number,
  strokeStyle: string,
  dashed: boolean,
): void {
  ctx.save();
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = dashed ? 2 : 3;
  if (dashed) {
    ctx.setLineDash([6, 4]);
  }
  ctx.beginPath();
  quad.forEach((p, idx) => {
    const px = p.x * scale + ox;
    const py = p.y * scale + oy;
    if (idx === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.closePath();
  ctx.stroke();
  ctx.restore();
}

function updateZoomButtonLabel(): void {
  const label = `${Number(currentZoom.toFixed(1))}x`;
  btnZoom.textContent = autoZoomMode ? `Auto (${label})` : label;
}

async function applyCameraZoom(targetZoom: number): Promise<boolean> {
  if (!mediaStream || zoomApplying) return false;
  const track = mediaStream.getVideoTracks()[0];
  if (!track) return false;
  zoomApplying = true;
  try {
    await track.applyConstraints({
      advanced: [{ zoom: targetZoom } as unknown as MediaTrackConstraintSet],
    });
    currentZoom = targetZoom;
    updateZoomButtonLabel();
    return true;
  } catch {
    return false;
  } finally {
    zoomApplying = false;
  }
}

function drawOverlay(): void {
  const rect = overlayCanvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  if (overlayCanvas.width !== w || overlayCanvas.height !== h) {
    overlayCanvas.width = w;
    overlayCanvas.height = h;
  }
  const ctx = overlayCanvas.getContext("2d")!;
  ctx.clearRect(0, 0, w, h);

  if (!mediaStream) return;

  // Viewfinder square guide
  const boxSize = Math.min(w, h) * 0.72;
  const gx = (w - boxSize) * 0.5;
  const gy = (h - boxSize) * 0.5;
  const corner = 24;

  ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  // Top-left
  ctx.moveTo(gx, gy + corner);
  ctx.lineTo(gx, gy);
  ctx.lineTo(gx + corner, gy);
  // Top-right
  ctx.moveTo(gx + boxSize - corner, gy);
  ctx.lineTo(gx + boxSize, gy);
  ctx.lineTo(gx + boxSize, gy + corner);
  // Bottom-right
  ctx.moveTo(gx + boxSize, gy + boxSize - corner);
  ctx.lineTo(gx + boxSize, gy + boxSize);
  ctx.lineTo(gx + boxSize - corner, gy + boxSize);
  // Bottom-left
  ctx.moveTo(gx + corner, gy + boxSize);
  ctx.lineTo(gx, gy + boxSize);
  ctx.lineTo(gx, gy + boxSize - corner);
  ctx.stroke();

  const now = performance.now();
  if (videoEl.videoWidth > 0) {
    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    const scale = Math.max(w / vw, h / vh);
    const ox = (w - vw * scale) * 0.5;
    const oy = (h - vh * scale) * 0.5;

    if (lastQuad && now - quadTimestamp < 1200) {
      drawOverlayQuad(ctx, lastQuad, scale, ox, oy, "#22d3ee", false);
    } else if (lastHintQuad && now - hintTimestamp < 700) {
      drawOverlayQuad(ctx, lastHintQuad, scale, ox, oy, "#f59e0b", true);
    }
  }
}

const EXTENSION_MIME_TYPES: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  webp: "image/webp",
  gif: "image/gif",
  svg: "image/svg+xml",
  pdf: "application/pdf",
  txt: "text/plain;charset=utf-8",
  json: "application/json;charset=utf-8",
  csv: "text/csv;charset=utf-8",
  html: "text/html;charset=utf-8",
  xml: "application/xml",
  zip: "application/zip",
  mp3: "audio/mpeg",
  wav: "audio/wav",
  mp4: "video/mp4",
};

function mimeTypeForExtension(ext: string | null): string {
  if (!ext) return "application/octet-stream";
  return EXTENSION_MIME_TYPES[ext] ?? "application/octet-stream";
}

function sanitizeDownloadExtension(ext: string | null): string | null {
  if (!ext) return null;
  try {
    const norm = normalizeExtension(ext);
    const cleaned = norm ? norm.replace(/[^a-z0-9._-]/g, "") : "";
    return cleaned.length > 0 ? cleaned : null;
  } catch {
    return null;
  }
}

function downloadDecodeResult(res: DecodeResult): string {
  const copy = new Uint8Array(res.data.byteLength);
  copy.set(res.data);
  const safeExt = sanitizeDownloadExtension(res.extension);
  const mime =
    safeExt !== null
      ? mimeTypeForExtension(safeExt)
      : res.text !== null
        ? "text/plain;charset=utf-8"
        : "application/octet-stream";
  const filename =
    safeExt !== null
      ? `colorqr-decoded.${safeExt}`
      : res.text !== null
        ? "colorqr-decoded.txt"
        : "colorqr-decoded.bin";
  const blob = new Blob([copy], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  return filename;
}

function stopScanAudioPlayback(): void {
  scanPcmPlayer.stop();
  btnScanAudioPlay.textContent = "▶ 再生";
  scanAudioProgress.style.width = "0%";
  if (lastDecodeResult?.audio) {
    scanAudioTime.textContent = `0:00 / ${formatAudioTime(lastDecodeResult.audio.durationSec)}`;
  }
}

function showResult(res: DecodeResult): void {
  stopScanAudioPlayback();
  lastDecodeResult = res;
  const safeExt = sanitizeDownloadExtension(res.extension);

  if (res.audio) {
    const a = res.audio;
    resultMeta.textContent = `V${res.version} · EC:${res.ecLevel} · 音声 ${a.durationSec.toFixed(2)}s (${a.profile})`;
    resultBody.classList.add("hidden");
    btnOpenUrl.classList.add("hidden");
    btnCopy.classList.add("hidden");
    scanAudioPlayerEl.classList.remove("hidden");
    btnScanAudioPlay.textContent = "▶ 再生";
    scanAudioProgress.style.width = "0%";
    scanAudioTime.textContent = `0:00 / ${formatAudioTime(a.durationSec)}`;
    const hdrNote =
      a.headerCorrectedErrors > 0 ? ` · ヘッダ訂正 ${a.headerCorrectedErrors}B` : "";
    const focusNote =
      a.focusScore !== undefined ? ` · 鮮明度 ${Math.round(a.focusScore * 100)}%` : "";
    const lpNote = a.noiseFiltered ? " · 高周波カット" : "";
    scanAudioStats.textContent = `${a.sampleRate}Hz · 1px連続帯 (幅${a.subPx}px)${focusNote}${lpNote}${hdrNote}`;
    btnSaveBin.textContent = "WAV を保存";
    resultCard.classList.remove("hidden");
    btnResume.classList.toggle("hidden", !mediaStream);
    setScanStatus("音声ColorQRを読み取りました（「再生」を押すと再生します）");
    if (navigator.vibrate) {
      navigator.vibrate(40);
    }
    return;
  }

  scanAudioPlayerEl.classList.add("hidden");
  resultBody.classList.remove("hidden");
  btnCopy.classList.remove("hidden");

  const extBadge = safeExt !== null ? ` · .${safeExt}` : "";
  resultMeta.textContent = `V${res.version} · EC:${res.ecLevel} · ${res.data.length}B${extBadge}`;
  if (res.text !== null) {
    resultBody.textContent = res.text;
    const trimmed = res.text.trim();
    if (/^https?:\/\/\S+$/i.test(trimmed)) {
      btnOpenUrl.href = trimmed;
      btnOpenUrl.classList.remove("hidden");
    } else {
      btnOpenUrl.classList.add("hidden");
    }
  } else {
    const previewHex = Array.from(res.data.slice(0, 64))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join(" ");
    const extLabel = safeExt !== null ? ` (.${safeExt})` : "";
    resultBody.textContent = `<バイナリデータ${extLabel} ${res.data.length} バイト>\n${previewHex}${res.data.length > 64 ? " ..." : ""}`;
    btnOpenUrl.classList.add("hidden");
  }
  btnSaveBin.textContent = safeExt !== null ? `保存 (.${safeExt})` : "保存";
  resultCard.classList.remove("hidden");
  btnResume.classList.toggle("hidden", !mediaStream);
  if (safeExt !== null) {
    const filename = downloadDecodeResult(res);
    setScanStatus(`${filename} のダウンロードを開始しました（開始しない場合は「保存」を押してください）`);
  } else {
    setScanStatus("読み取りに成功しました");
  }
  if (navigator.vibrate) {
    navigator.vibrate(40);
  }
}

async function scanLoop(): Promise<void> {
  if (!mediaStream || currentTab !== "scan") return;
  drawOverlay();

  if (!scanningPaused && !workerBusy && videoEl.readyState >= HTMLMediaElement.HAVE_ENOUGH_DATA) {
    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    if (vw >= 21 && vh >= 21) {
      if (captureCanvas.width !== vw || captureCanvas.height !== vh) {
        captureCanvas.width = vw;
        captureCanvas.height = vh;
      }
      captureCtx.drawImage(videoEl, 0, 0, vw, vh);
      const imgData = captureCtx.getImageData(0, 0, vw, vh);
      workerBusy = true;
      runScanInWorkerOrMain(imgData, true)
        .then((resp) => {
          workerBusy = false;
          if (!mediaStream || scanningPaused) return;
          const now = performance.now();
          const hasHint = resp.hint !== null && resp.hint !== undefined;
          const decision = audioFocusStabilizer.update(
            resp.found && resp.output ? resp.output : null,
            hasHint,
            now,
          );
          if (decision.action === "commit") {
            scanningPaused = true;
            lastQuad = decision.output.quad;
            lastHintQuad = null;
            quadTimestamp = now;
            drawOverlay();
            showResult(decision.output.result);
          } else if (decision.action === "wait") {
            lastQuad = decision.bestOutput.quad ?? lastQuad;
            lastHintQuad = null;
            quadTimestamp = now;
            drawOverlay();
            setScanStatus(
              `音声ColorQRを検出 — ピントが合うのを待っています... (${Math.round(decision.bestScore * 100)}%)`,
            );
          } else {
            if (decision.action === "reset") {
              setScanStatus("ColorQRコードを枠内に映してください");
            }
            if (resp.hint) {
              lastHintQuad = resp.hint.quad;
              hintTimestamp = now;
            }
            if (autoZoom && autoZoomMode) {
              const nextZoom = autoZoom.onFrame(resp.hint ?? null, vw, vh, now);
              if (nextZoom !== null) {
                void applyCameraZoom(nextZoom);
              }
            }
          }
        })
        .catch(() => {
          workerBusy = false;
        });
    }
  }

  rafId = requestAnimationFrame(() => {
    void scanLoop();
  });
}

async function startCamera(): Promise<void> {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setScanStatus("この環境ではカメラAPIを利用できません（画像から読み取りをご利用ください）", true);
    return;
  }
  setScanStatus("カメラを起動中...");
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
      audio: false,
    });
    videoEl.srcObject = mediaStream;
    await videoEl.play();
    placeholderEl.classList.add("hidden");
    btnCamera.textContent = "カメラ停止";
    scanningPaused = false;
    audioFocusStabilizer.reset();
    lastQuad = null;
    lastHintQuad = null;
    resultCard.classList.add("hidden");
    setScanStatus("ColorQRコードを枠内に映してください");

    const track = mediaStream.getVideoTracks()[0];
    const caps = track?.getCapabilities?.() as MediaTrackCapabilities & {
      torch?: boolean;
      focusMode?: string[];
      zoom?: { min?: number; max?: number; step?: number };
    };
    if (caps?.focusMode?.includes("continuous")) {
      track
        .applyConstraints({
          advanced: [{ focusMode: "continuous" } as unknown as MediaTrackConstraintSet],
        })
        .catch(() => {});
    }
    if (caps && caps.torch) {
      btnTorch.classList.remove("hidden");
    } else {
      btnTorch.classList.add("hidden");
    }
    if (
      caps?.zoom &&
      typeof caps.zoom.min === "number" &&
      typeof caps.zoom.max === "number" &&
      caps.zoom.max > caps.zoom.min + 0.1
    ) {
      const { min, max, step } = caps.zoom;
      const baseZoom = max >= 1.0 ? Math.max(1.0, min) : min;
      const candidates = [baseZoom, 2.0, 3.0];
      const built: number[] = [];
      for (const z of candidates) {
        const clamped = Math.min(max, Math.max(min, z));
        if (!built.some((p) => Math.abs(p - clamped) < 0.15)) {
          built.push(clamped);
        }
      }
      if (built.length === 1 && max > baseZoom + 0.15) {
        built.push(max);
      }
      zoomPresets = built;
      if (zoomPresets.length > 1) {
        autoZoom = new AutoZoomController({
          minZoom: baseZoom,
          maxZoom: Math.min(max, 4.0),
          stepSize: typeof step === "number" && step > 0 ? step : undefined,
        });
        autoZoomMode = true;
        zoomModeIndex = 0;
        currentZoom = baseZoom;
        const curZoom = (
          track.getSettings?.() as (MediaTrackSettings & { zoom?: number }) | undefined
        )?.zoom;
        if (typeof curZoom === "number" && Math.abs(curZoom - baseZoom) > 0.1) {
          void applyCameraZoom(baseZoom);
        }
        updateZoomButtonLabel();
        btnZoom.classList.remove("hidden");
      } else {
        autoZoom = null;
        autoZoomMode = false;
        zoomModeIndex = 0;
        currentZoom = 1.0;
        btnZoom.classList.add("hidden");
      }
    } else {
      zoomPresets = [1];
      autoZoom = null;
      autoZoomMode = false;
      zoomModeIndex = 0;
      currentZoom = 1.0;
      btnZoom.classList.add("hidden");
    }

    rafId = requestAnimationFrame(() => {
      void scanLoop();
    });
  } catch (err) {
    stopCamera();
    setScanStatus(
      `カメラを起動できませんでした: ${err instanceof Error ? err.message : String(err)}`,
      true,
    );
  }
}

function stopCamera(): void {
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = 0;
  }
  if (mediaStream) {
    for (const track of mediaStream.getTracks()) {
      track.stop();
    }
    mediaStream = null;
  }
  torchOn = false;
  btnTorch.textContent = "ライト";
  btnTorch.classList.add("hidden");
  zoomPresets = [1];
  autoZoom = null;
  autoZoomMode = true;
  currentZoom = 1.0;
  zoomModeIndex = 0;
  zoomApplying = false;
  audioFocusStabilizer.reset();
  lastQuad = null;
  lastHintQuad = null;
  btnZoom.textContent = "1x";
  btnZoom.classList.add("hidden");
  videoEl.srcObject = null;
  placeholderEl.classList.remove("hidden");
  btnCamera.textContent = "カメラ開始";
  drawOverlay();
}

btnCamera.addEventListener("click", () => {
  if (mediaStream) {
    stopCamera();
    setScanStatus("");
  } else {
    void startCamera();
  }
});

btnTorch.addEventListener("click", async () => {
  if (!mediaStream) return;
  const track = mediaStream.getVideoTracks()[0];
  if (!track) return;
  torchOn = !torchOn;
  try {
    await track.applyConstraints({
      advanced: [{ torch: torchOn } as MediaTrackConstraintSet],
    });
    btnTorch.textContent = torchOn ? "ライト消灯" : "ライト";
  } catch {
    torchOn = false;
  }
});

btnZoom.addEventListener("click", async () => {
  if (!mediaStream || zoomPresets.length <= 1) return;
  zoomModeIndex = (zoomModeIndex + 1) % (zoomPresets.length + 1);
  if (zoomModeIndex === 0) {
    autoZoomMode = true;
    autoZoom?.setEnabled(true, currentZoom, performance.now());
    updateZoomButtonLabel();
    return;
  }
  autoZoomMode = false;
  const target = zoomPresets[zoomModeIndex - 1];
  autoZoom?.setEnabled(false, target, performance.now());
  await applyCameraZoom(target);
  updateZoomButtonLabel();
});

btnResume.addEventListener("click", () => {
  stopScanAudioPlayback();
  scanningPaused = false;
  audioFocusStabilizer.reset();
  lastQuad = null;
  lastHintQuad = null;
  autoZoom?.reset(performance.now(), currentZoom);
  resultCard.classList.add("hidden");
  setScanStatus("ColorQRコードを枠内に映してください");
});

btnScanAudioPlay.addEventListener("click", async () => {
  const audio = lastDecodeResult?.audio;
  if (!audio) return;
  if (scanPcmPlayer.isPlaying()) {
    stopScanAudioPlayback();
    return;
  }
  btnScanAudioPlay.textContent = "■ 停止";
  try {
    await scanPcmPlayer.play(audio.pcm16, audio.sampleRate, {
      onProgress: (elapsed, total) => {
        const pct = total > 0 ? Math.min(100, (elapsed / total) * 100) : 0;
        scanAudioProgress.style.width = `${pct.toFixed(1)}%`;
        scanAudioTime.textContent = `${formatAudioTime(elapsed)} / ${formatAudioTime(total)}`;
      },
      onEnded: () => {
        btnScanAudioPlay.textContent = "▶ 再生";
        scanAudioProgress.style.width = "100%";
      },
    });
  } catch (err) {
    stopScanAudioPlayback();
    setScanStatus(
      `音声再生エラー: ${err instanceof Error ? err.message : String(err)}`,
      true,
    );
  }
});

btnCopy.addEventListener("click", async () => {
  if (!lastDecodeResult) return;
  const text = lastDecodeResult.text ?? resultBody.textContent ?? "";
  try {
    await navigator.clipboard.writeText(text);
    const prev = btnCopy.textContent;
    btnCopy.textContent = "コピー済み";
    setTimeout(() => {
      btnCopy.textContent = prev;
    }, 1200);
  } catch {
    setScanStatus("クリップボードへのコピーに失敗しました", true);
  }
});

btnSaveBin.addEventListener("click", () => {
  if (!lastDecodeResult) return;
  downloadDecodeResult(lastDecodeResult);
});

scanFileInput.addEventListener("change", async () => {
  const file = scanFileInput.files?.[0];
  scanFileInput.value = "";
  if (!file) return;

  setScanStatus("画像を解析中...");
  audioFocusStabilizer.reset();
  try {
    const bitmap = await createImageBitmap(file);
    const maxDim = 2000;
    const scale =
      Math.max(bitmap.width, bitmap.height) > maxDim
        ? maxDim / Math.max(bitmap.width, bitmap.height)
        : 1.0;
    const w = Math.max(21, Math.round(bitmap.width * scale));
    const h = Math.max(21, Math.round(bitmap.height * scale));
    captureCanvas.width = w;
    captureCanvas.height = h;
    captureCtx.drawImage(bitmap, 0, 0, w, h);
    bitmap.close();
    const imgData = captureCtx.getImageData(0, 0, w, h);

    const resp = await runScanInWorkerOrMain(imgData);
    if (resp.found && resp.output) {
      scanningPaused = true;
      showResult(resp.output.result);
    } else {
      setScanStatus("画像からColorQRコードを検出できませんでした", true);
    }
  } catch (err) {
    setScanStatus(
      `画像読み込みエラー: ${err instanceof Error ? err.message : String(err)}`,
      true,
    );
  }
});

// ---------------------------------------------------------------------------
// Generator
// ---------------------------------------------------------------------------
let genMode: "data" | "audio" = "data";
let customFileBytes: Uint8Array | null = null;
let customFileExtension: string | null = null;
let genAudioData: {
  readonly pcm16: Int16Array;
  readonly sampleRate: number;
  readonly durationSec: number;
  readonly label: string;
} | null = null;
let genTimer = 0;
let lastGeneratedPngData: {
  readonly rgba: Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
} | null = null;

function stopGenAudioPlayback(): void {
  genPcmPlayer.stop();
  btnGenAudioPlay.textContent = "▶ 音声を確認再生";
  genAudioProgress.style.width = "0%";
  if (genAudioData) {
    genAudioTime.textContent = `0:00 / ${formatAudioTime(genAudioData.durationSec)}`;
  }
}

function applyGenModeVisibility(): void {
  const isAudio = genMode === "audio";
  for (const b of genModeButtons) {
    b.classList.toggle("active", b.dataset.genMode === genMode);
  }
  genDataField.classList.toggle("hidden", isAudio);
  genDataFileRow.classList.toggle("hidden", isAudio);
  genDataOptions.classList.toggle("hidden", isAudio);
  genAudioControls.classList.toggle("hidden", !isAudio);
  genAudioOptions.classList.toggle("hidden", !isAudio);
  genAudioPreview.classList.toggle("hidden", !isAudio || genAudioData === null);
}

for (const btn of genModeButtons) {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.genMode as "data" | "audio";
    if (mode === genMode) return;
    stopGenAudioPlayback();
    genMode = mode;
    applyGenModeVisibility();
    void updateGenerator();
  });
}

async function updateGenerator(): Promise<void> {
  genStatus.textContent = "";
  genStatus.classList.remove("error");

  if (genMode === "audio") {
    if (genAudioData === null) {
      lastGeneratedPngData = null;
      btnDownloadPng.disabled = true;
      genMeta.textContent = "";
      previewBox.classList.add("is-empty");
      qrPreview.classList.add("hidden");
      genPlaceholder.textContent = "マイクで録音するか、音声ファイルを選択すると浮動小数ColorQRが生成されます";
      genPlaceholder.classList.remove("hidden");
      genAudioPreview.classList.add("hidden");
      btnClearAudio.classList.add("hidden");
      return;
    }

    genAudioPreview.classList.remove("hidden");
    btnClearAudio.classList.remove("hidden");
    genAudioSummary.textContent = genAudioData.label;
    if (!genPcmPlayer.isPlaying()) {
      genAudioTime.textContent = `0:00 / ${formatAudioTime(genAudioData.durationSec)}`;
    }

    const ecLevel = genAudioEc.value as ECLevel;
    const profile = genAudioProfile.value as AudioProfile;

    try {
      const matrix = encodeAudioMatrix(genAudioData.pcm16, genAudioData.sampleRate, {
        ecLevel,
        profile,
        subPx: 10,
      });
      const rendered = matrixToRgba(matrix, 10, 4);
      lastGeneratedPngData = rendered;

      qrPreview.width = rendered.width;
      qrPreview.height = rendered.height;
      const ctx = qrPreview.getContext("2d")!;
      const imgData = new ImageData(
        new Uint8ClampedArray(rendered.rgba),
        rendered.width,
        rendered.height,
      );
      ctx.putImageData(imgData, 0, 0);

      previewBox.classList.remove("is-empty");
      qrPreview.classList.remove("hidden");
      genPlaceholder.classList.add("hidden");
      genMeta.textContent = `V${matrix.version} · ${matrix.size}×${matrix.size} · EC:${matrix.ecLevel} · 音声(${profile}) ${genAudioData.durationSec.toFixed(2)}s`;
      btnDownloadPng.disabled = false;
    } catch (err) {
      lastGeneratedPngData = null;
      btnDownloadPng.disabled = true;
      previewBox.classList.add("is-empty");
      qrPreview.classList.add("hidden");
      genPlaceholder.classList.add("hidden");
      genMeta.textContent = "生成エラー";
      genStatus.textContent = err instanceof Error ? err.message : String(err);
      genStatus.classList.add("error");
    }
    return;
  }

  const ecLevel = genEc.value as ECLevel;
  const compress = genCompress.value as CompressMode;

  if (customFileBytes === null && genText.value.length === 0) {
    lastGeneratedPngData = null;
    btnDownloadPng.disabled = true;
    genMeta.textContent = "";
    previewBox.classList.add("is-empty");
    qrPreview.classList.add("hidden");
    genPlaceholder.textContent = "テキストを入力またはファイルを選択すると生成されます";
    genPlaceholder.classList.remove("hidden");
    return;
  }

  const payload: string | Uint8Array = customFileBytes ?? genText.value;

  try {
    const matrix = await encodeMatrix(payload, {
      ecLevel,
      compress,
      extension: customFileExtension,
    });
    const moduleSize = matrix.size > 90 ? 6 : 10;
    const rendered = matrixToRgba(matrix, moduleSize, 4);
    lastGeneratedPngData = rendered;

    qrPreview.width = rendered.width;
    qrPreview.height = rendered.height;
    const ctx = qrPreview.getContext("2d")!;
    const imgData = new ImageData(
      new Uint8ClampedArray(rendered.rgba),
      rendered.width,
      rendered.height,
    );
    ctx.putImageData(imgData, 0, 0);

    previewBox.classList.remove("is-empty");
    qrPreview.classList.remove("hidden");
    genPlaceholder.classList.add("hidden");
    const extMeta = customFileExtension !== null ? ` · .${customFileExtension}` : "";
    genMeta.textContent = `V${matrix.version} · ${matrix.size}×${matrix.size} · EC:${matrix.ecLevel}${extMeta}`;
    btnDownloadPng.disabled = false;
  } catch (err) {
    lastGeneratedPngData = null;
    btnDownloadPng.disabled = true;
    previewBox.classList.add("is-empty");
    qrPreview.classList.add("hidden");
    genPlaceholder.classList.add("hidden");
    genMeta.textContent = "生成エラー";
    genStatus.textContent = err instanceof Error ? err.message : String(err);
    genStatus.classList.add("error");
  }
}

function scheduleGenerator(): void {
  if (genTimer) clearTimeout(genTimer);
  genTimer = window.setTimeout(() => {
    void updateGenerator();
  }, 150);
}

genText.addEventListener("input", () => {
  customFileBytes = null;
  customFileExtension = null;
  btnClearFile.classList.add("hidden");
  scheduleGenerator();
});
genEc.addEventListener("change", () => void updateGenerator());
genCompress.addEventListener("change", () => void updateGenerator());
genAudioProfile.addEventListener("change", () => void updateGenerator());
genAudioEc.addEventListener("change", () => void updateGenerator());

btnMicRecord.addEventListener("click", async () => {
  if (micRecorder.isRecording()) {
    btnMicRecord.disabled = true;
    btnMicRecord.classList.remove("btn-recording");
    btnMicRecord.textContent = "音声処理中...";
    try {
      const rec = await micRecorder.stop();
      genAudioData = {
        ...rec,
        label: `録音 ${rec.durationSec.toFixed(2)}s`,
      };
      void updateGenerator();
    } catch (err) {
      genStatus.textContent = `録音エラー: ${err instanceof Error ? err.message : String(err)}`;
      genStatus.classList.add("error");
    } finally {
      btnMicRecord.disabled = false;
      btnMicRecord.textContent = "録音開始";
    }
    return;
  }

  stopGenAudioPlayback();
  genStatus.textContent = "";
  genStatus.classList.remove("error");
  try {
    await micRecorder.start((elapsed) => {
      btnMicRecord.textContent = `■ 録音停止 (${elapsed.toFixed(1)}s)`;
    });
    btnMicRecord.classList.add("btn-recording");
    btnMicRecord.textContent = "■ 録音停止 (0.0s)";
  } catch (err) {
    btnMicRecord.classList.remove("btn-recording");
    btnMicRecord.textContent = "録音開始";
    genStatus.textContent = `マイク起動エラー: ${err instanceof Error ? err.message : String(err)}`;
    genStatus.classList.add("error");
  }
});

genAudioFile.addEventListener("change", async () => {
  const file = genAudioFile.files?.[0];
  genAudioFile.value = "";
  if (!file) return;
  stopGenAudioPlayback();
  genStatus.textContent = "音声ファイルをデコード中...";
  genStatus.classList.remove("error");
  try {
    const decoded = await decodeAudioBlobToPcm16(file);
    genAudioData = {
      ...decoded,
      label: `${file.name} (${decoded.durationSec.toFixed(2)}s)`,
    };
    void updateGenerator();
  } catch (err) {
    genStatus.textContent = `音声読み込みエラー: ${err instanceof Error ? err.message : String(err)}`;
    genStatus.classList.add("error");
  }
});

btnClearAudio.addEventListener("click", () => {
  stopGenAudioPlayback();
  genAudioData = null;
  void updateGenerator();
});

btnGenAudioPlay.addEventListener("click", async () => {
  if (!genAudioData) return;
  if (genPcmPlayer.isPlaying()) {
    stopGenAudioPlayback();
    return;
  }
  btnGenAudioPlay.textContent = "■ 停止";
  try {
    await genPcmPlayer.play(genAudioData.pcm16, genAudioData.sampleRate, {
      onProgress: (elapsed, total) => {
        const pct = total > 0 ? Math.min(100, (elapsed / total) * 100) : 0;
        genAudioProgress.style.width = `${pct.toFixed(1)}%`;
        genAudioTime.textContent = `${formatAudioTime(elapsed)} / ${formatAudioTime(total)}`;
      },
      onEnded: () => {
        btnGenAudioPlay.textContent = "▶ 音声を確認再生";
        genAudioProgress.style.width = "100%";
      },
    });
  } catch (err) {
    stopGenAudioPlayback();
    genStatus.textContent = `音声再生エラー: ${err instanceof Error ? err.message : String(err)}`;
    genStatus.classList.add("error");
  }
});

genFileInput.addEventListener("change", async () => {
  const file = genFileInput.files?.[0];
  genFileInput.value = "";
  if (!file) return;
  const buf = await file.arrayBuffer();
  customFileBytes = new Uint8Array(buf);
  customFileExtension = extractExtensionFromFilename(file.name);
  genText.disabled = true;
  genText.placeholder = `ファイル選択中: ${file.name} (${file.size} bytes)`;
  btnClearFile.classList.remove("hidden");
  void updateGenerator();
});

btnClearFile.addEventListener("click", () => {
  customFileBytes = null;
  customFileExtension = null;
  genText.disabled = false;
  genText.placeholder = "URLやテキストを入力...";
  btnClearFile.classList.add("hidden");
  void updateGenerator();
});

btnDownloadPng.addEventListener("click", () => {
  if (!lastGeneratedPngData) return;
  qrPreview.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = genMode === "audio" ? "colorqr-audio.png" : "colorqr.png";
    a.click();
    URL.revokeObjectURL(url);
  }, "image/png");
});

applyGenModeVisibility();
void updateGenerator();
