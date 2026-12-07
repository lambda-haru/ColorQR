import type { Point2D } from "./homography.ts";
import type { DetectionHint } from "./pipeline.ts";

export interface AutoZoomConfig {
  readonly minZoom: number;
  readonly maxZoom: number;
  readonly stepSize?: number;
  readonly targetFill?: number;
  readonly triggerFill?: number;
  readonly maxStepMultiplier?: number;
  readonly confirmFrames?: number;
  readonly cooldownMs?: number;
  readonly resetAfterMs?: number;
}

export class AutoZoomController {
  private readonly minZoom: number;
  private readonly maxZoom: number;
  private readonly stepSize: number | undefined;
  private readonly targetFill: number;
  private readonly triggerFill: number;
  private readonly maxStepMultiplier: number;
  private readonly confirmFrames: number;
  private readonly cooldownMs: number;
  private readonly resetAfterMs: number;

  private enabled = true;
  private currentZoom: number;
  private pendingHits = 0;
  private lastHintCenter: Point2D | null = null;
  private lastHintSpan = 0;
  private lastTargetSeenMs = 0;
  private lastZoomChangeMs = -Infinity;

  constructor(config: AutoZoomConfig) {
    this.minZoom = config.minZoom;
    this.maxZoom = config.maxZoom;
    this.stepSize =
      config.stepSize !== undefined && config.stepSize > 0 ? config.stepSize : undefined;
    this.targetFill = config.targetFill ?? 0.5;
    this.triggerFill = config.triggerFill ?? 0.35;
    this.maxStepMultiplier = config.maxStepMultiplier ?? 1.8;
    this.confirmFrames = config.confirmFrames ?? 2;
    this.cooldownMs = config.cooldownMs ?? 1000;
    this.resetAfterMs = config.resetAfterMs ?? 2800;
    this.currentZoom = this.minZoom;
  }

  getZoom(): number {
    return this.currentZoom;
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  reset(nowMs: number, zoom = this.minZoom): void {
    this.currentZoom = Math.min(this.maxZoom, Math.max(this.minZoom, zoom));
    this.pendingHits = 0;
    this.lastHintCenter = null;
    this.lastHintSpan = 0;
    this.lastTargetSeenMs = nowMs;
    this.lastZoomChangeMs = nowMs;
  }

  setEnabled(enabled: boolean, currentZoom: number, nowMs: number): void {
    this.enabled = enabled;
    this.currentZoom = Math.min(this.maxZoom, Math.max(this.minZoom, currentZoom));
    this.pendingHits = 0;
    this.lastHintCenter = null;
    this.lastHintSpan = 0;
    this.lastTargetSeenMs = nowMs;
  }

  private quantizeZoom(rawZoom: number): number {
    const clamped = Math.min(this.maxZoom, Math.max(this.minZoom, rawZoom));
    if (this.stepSize !== undefined) {
      const steps = Math.round((clamped - this.minZoom) / this.stepSize);
      const q = this.minZoom + steps * this.stepSize;
      return Number(Math.min(this.maxZoom, Math.max(this.minZoom, q)).toFixed(3));
    }
    return Math.round(clamped * 10) / 10;
  }

  onFrame(
    hint: DetectionHint | null,
    frameWidth: number,
    frameHeight: number,
    nowMs: number,
  ): number | null {
    if (!this.enabled || this.maxZoom <= this.minZoom + 0.1) {
      return null;
    }

    if (hint !== null) {
      this.lastTargetSeenMs = nowMs;
      if (nowMs - this.lastZoomChangeMs < this.cooldownMs) {
        return null;
      }

      const minDim = Math.min(frameWidth, frameHeight);
      if (minDim <= 0) return null;
      const fill = hint.codeSpanPx / minDim;
      if (fill >= this.triggerFill) {
        this.pendingHits = 0;
        this.lastHintCenter = null;
        return null;
      }

      const halfW = frameWidth * 0.5;
      const halfH = frameHeight * 0.5;
      const offX = Math.abs(hint.centerX - halfW) / halfW;
      const offY = Math.abs(hint.centerY - halfH) / halfH;
      if (offX > 0.55 || offY > 0.55) {
        this.pendingHits = 0;
        this.lastHintCenter = null;
        return null;
      }

      if (this.lastHintCenter !== null && this.lastHintSpan > 0) {
        const dist = Math.hypot(
          hint.centerX - this.lastHintCenter.x,
          hint.centerY - this.lastHintCenter.y,
        );
        const spanRatio =
          Math.max(hint.codeSpanPx, this.lastHintSpan) /
          Math.min(hint.codeSpanPx, this.lastHintSpan);
        if (dist <= Math.max(40, hint.codeSpanPx * 0.6) && spanRatio <= 1.6) {
          this.pendingHits++;
        } else {
          this.pendingHits = 1;
        }
      } else {
        this.pendingHits = 1;
      }
      this.lastHintCenter = { x: hint.centerX, y: hint.centerY };
      this.lastHintSpan = hint.codeSpanPx;

      if (this.pendingHits < this.confirmFrames) {
        return null;
      }

      const desiredMult = Math.min(
        this.maxStepMultiplier,
        this.targetFill / Math.max(0.05, fill),
      );
      const halfSpanX = (hint.codeSpanPx * 0.5) / halfW;
      const halfSpanY = (hint.codeSpanPx * 0.5) / halfH;
      const maxEdgeMult = Math.min(
        0.85 / Math.max(0.01, offX + halfSpanX),
        0.85 / Math.max(0.01, offY + halfSpanY),
      );
      const mult = Math.min(desiredMult, Math.max(1.0, maxEdgeMult));
      const rawNext = Math.min(this.maxZoom, this.currentZoom * mult);
      const nextZoom = this.quantizeZoom(rawNext);
      if (nextZoom < this.currentZoom + 0.15) {
        return null;
      }

      this.currentZoom = nextZoom;
      this.lastZoomChangeMs = nowMs;
      this.pendingHits = 0;
      this.lastHintCenter = null;
      return nextZoom;
    }

    this.pendingHits = 0;
    this.lastHintCenter = null;
    if (
      this.currentZoom > this.minZoom + 0.1 &&
      nowMs - this.lastTargetSeenMs >= this.resetAfterMs &&
      nowMs - this.lastZoomChangeMs >= this.cooldownMs
    ) {
      this.currentZoom = this.minZoom;
      this.lastZoomChangeMs = nowMs;
      return this.minZoom;
    }

    return null;
  }
}
