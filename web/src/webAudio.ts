import { floatToPcm16 } from "./core/audioCodec.ts";

let sharedAudioCtx: AudioContext | null = null;

export function getSharedAudioContext(): AudioContext {
  if (sharedAudioCtx && sharedAudioCtx.state !== "closed") {
    return sharedAudioCtx;
  }
  const Ctor =
    window.AudioContext ||
    (window as unknown as { readonly webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;
  if (!Ctor) {
    throw new Error("このブラウザは Web Audio API に対応していません");
  }
  sharedAudioCtx = new Ctor();
  return sharedAudioCtx;
}

export async function ensureAudioContextResumed(): Promise<AudioContext> {
  const ctx = getSharedAudioContext();
  if (ctx.state === "suspended") {
    await ctx.resume();
  }
  return ctx;
}

export function audioBufferToMonoPcm16(buf: AudioBuffer): {
  readonly pcm16: Int16Array;
  readonly sampleRate: number;
} {
  const nChan = buf.numberOfChannels;
  const len = buf.length;
  const mono = new Float32Array(len);
  for (let ch = 0; ch < nChan; ch++) {
    const data = buf.getChannelData(ch);
    for (let i = 0; i < len; i++) {
      mono[i] += data[i];
    }
  }
  if (nChan > 1) {
    const inv = 1.0 / nChan;
    for (let i = 0; i < len; i++) {
      mono[i] *= inv;
    }
  }
  return {
    pcm16: floatToPcm16(mono),
    sampleRate: Math.round(buf.sampleRate),
  };
}

export async function decodeAudioBlobToPcm16(blob: Blob): Promise<{
  readonly pcm16: Int16Array;
  readonly sampleRate: number;
  readonly durationSec: number;
}> {
  const ctx = await ensureAudioContextResumed();
  const arrayBuf = await blob.arrayBuffer();
  const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
  const { pcm16, sampleRate } = audioBufferToMonoPcm16(decoded);
  return {
    pcm16,
    sampleRate,
    durationSec: decoded.duration,
  };
}

export function formatAudioTime(seconds: number): string {
  const s = Math.max(0, seconds);
  const mins = Math.floor(s / 60);
  const secs = Math.floor(s % 60);
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export class PcmPlayer {
  private source: AudioBufferSourceNode | null = null;
  private rafId = 0;
  private startCtxTime = 0;
  private duration = 0;
  private playing = false;

  isPlaying(): boolean {
    return this.playing;
  }

  stop(onStop?: () => void): void {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    if (this.source) {
      const src = this.source;
      this.source = null;
      src.onended = null;
      try {
        src.stop();
      } catch {
        // already stopped
      }
      src.disconnect();
    }
    const wasPlaying = this.playing;
    this.playing = false;
    if (wasPlaying && onStop) {
      onStop();
    }
  }

  async play(
    pcm16: Int16Array,
    sampleRate: number,
    callbacks: {
      readonly onProgress?: (elapsedSec: number, totalSec: number) => void;
      readonly onEnded?: () => void;
    } = {},
  ): Promise<void> {
    this.stop();
    const ctx = await ensureAudioContextResumed();
    const buf = ctx.createBuffer(1, pcm16.length, sampleRate);
    const ch0 = buf.getChannelData(0);
    for (let i = 0; i < pcm16.length; i++) {
      ch0[i] = pcm16[i] / 32768.0;
    }

    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);

    this.source = src;
    this.duration = buf.duration;
    this.startCtxTime = ctx.currentTime;
    this.playing = true;

    src.onended = () => {
      if (this.source !== src) return;
      this.source = null;
      this.playing = false;
      if (this.rafId) {
        cancelAnimationFrame(this.rafId);
        this.rafId = 0;
      }
      callbacks.onProgress?.(this.duration, this.duration);
      callbacks.onEnded?.();
    };

    const tick = (): void => {
      if (!this.playing || this.source !== src) return;
      const elapsed = Math.min(this.duration, Math.max(0, ctx.currentTime - this.startCtxTime));
      callbacks.onProgress?.(elapsed, this.duration);
      this.rafId = requestAnimationFrame(tick);
    };

    src.start(0);
    tick();
  }
}

export class MicAudioRecorder {
  private stream: MediaStream | null = null;
  private recorder: MediaRecorder | null = null;
  private chunks: BlobPart[] = [];
  private timerId = 0;
  private startTimeMs = 0;

  isRecording(): boolean {
    return this.recorder !== null && this.recorder.state === "recording";
  }

  async start(onElapsedSec?: (elapsed: number) => void): Promise<void> {
    if (this.isRecording()) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("この環境ではマイク録音を利用できません");
    }
    if (typeof MediaRecorder === "undefined") {
      throw new Error("このブラウザは MediaRecorder に対応していません");
    }

    await ensureAudioContextResumed();
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    this.stream = stream;
    this.chunks = [];

    const preferredTypes = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/mp4",
      "audio/ogg;codecs=opus",
    ];
    let mimeType = "";
    for (const t of preferredTypes) {
      if (MediaRecorder.isTypeSupported(t)) {
        mimeType = t;
        break;
      }
    }

    const rec = mimeType
      ? new MediaRecorder(stream, { mimeType })
      : new MediaRecorder(stream);
    this.recorder = rec;
    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        this.chunks.push(ev.data);
      }
    };

    this.startTimeMs = performance.now();
    rec.start(100);
    if (onElapsedSec) {
      this.timerId = window.setInterval(() => {
        onElapsedSec((performance.now() - this.startTimeMs) / 1000);
      }, 100);
    }
  }

  async stop(): Promise<{
    readonly pcm16: Int16Array;
    readonly sampleRate: number;
    readonly durationSec: number;
  }> {
    if (this.timerId) {
      clearInterval(this.timerId);
      this.timerId = 0;
    }

    const rec = this.recorder;
    const stream = this.stream;
    this.recorder = null;
    this.stream = null;

    if (!rec) {
      if (stream) {
        for (const t of stream.getTracks()) t.stop();
      }
      throw new Error("録音は開始されていません");
    }

    const blob = await new Promise<Blob>((resolve, reject) => {
      rec.onstop = () => {
        try {
          const out = new Blob(this.chunks, { type: rec.mimeType || "audio/webm" });
          resolve(out);
        } catch (err) {
          reject(err);
        }
      };
      rec.onerror = () => {
        reject(new Error("録音中にエラーが発生しました"));
      };
      if (rec.state !== "inactive") {
        rec.stop();
      } else {
        resolve(new Blob(this.chunks, { type: rec.mimeType || "audio/webm" }));
      }
    });

    if (stream) {
      for (const t of stream.getTracks()) {
        t.stop();
      }
    }

    return decodeAudioBlobToPcm16(blob);
  }

  abort(): void {
    if (this.timerId) {
      clearInterval(this.timerId);
      this.timerId = 0;
    }
    if (this.recorder && this.recorder.state !== "inactive") {
      this.recorder.onstop = null;
      this.recorder.onerror = null;
      try {
        this.recorder.stop();
      } catch {
        // ignore
      }
    }
    this.recorder = null;
    if (this.stream) {
      for (const t of this.stream.getTracks()) {
        t.stop();
      }
      this.stream = null;
    }
    this.chunks = [];
  }
}
