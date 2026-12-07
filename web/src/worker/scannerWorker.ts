import { scanRgbaFrame } from "../vision/pipeline.ts";

export interface WorkerScanRequest {
  readonly id: number;
  readonly width: number;
  readonly height: number;
  readonly buffer: ArrayBuffer;
}

export interface WorkerScanResponse {
  readonly id: number;
  readonly found: boolean;
  readonly output: Awaited<ReturnType<typeof scanRgbaFrame>>;
  readonly error?: string;
}

self.addEventListener("message", async (ev: MessageEvent<WorkerScanRequest>) => {
  const { id, width, height, buffer } = ev.data;
  try {
    const rgba = new Uint8ClampedArray(buffer);
    const output = await scanRgbaFrame(rgba, width, height);
    const msg: WorkerScanResponse = {
      id,
      found: output !== null,
      output,
    };
    self.postMessage(msg);
  } catch (err) {
    const msg: WorkerScanResponse = {
      id,
      found: false,
      output: null,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(msg);
  }
});
