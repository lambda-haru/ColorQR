import {
  type DetectionHint,
  type ScanOutput,
  scanRgbaFrameWithHint,
} from "../vision/pipeline.ts";

export interface WorkerScanRequest {
  readonly id: number;
  readonly width: number;
  readonly height: number;
  readonly buffer: ArrayBuffer;
  readonly liveCamera?: boolean;
}

export interface WorkerScanResponse {
  readonly id: number;
  readonly found: boolean;
  readonly output: ScanOutput | null;
  readonly hint?: DetectionHint | null;
  readonly error?: string;
}

self.addEventListener("message", async (ev: MessageEvent<WorkerScanRequest>) => {
  const { id, width, height, buffer, liveCamera } = ev.data;
  try {
    const rgba = new Uint8ClampedArray(buffer);
    const detail = await scanRgbaFrameWithHint(rgba, width, height, {
      liveCamera: Boolean(liveCamera),
    });
    const msg: WorkerScanResponse = {
      id,
      found: detail.output !== null,
      output: detail.output,
      hint: detail.hint,
    };
    self.postMessage(msg);
  } catch (err) {
    const msg: WorkerScanResponse = {
      id,
      found: false,
      output: null,
      hint: null,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(msg);
  }
});
