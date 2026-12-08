import type { AudioDecodeInfo } from "../core/types.ts";
import type { ScanOutput } from "./pipeline.ts";

export interface FocusStabilizerConfig {
  readonly crispThreshold?: number;
  readonly instantCommitThreshold?: number;
  readonly acceptableThreshold?: number;
  readonly peakSettleWindowMs?: number;
  readonly steadyPlateauMs?: number;
  readonly maxWaitMs?: number;
  readonly lostResetMs?: number;
}

export type FocusDecision =
  | { readonly action: "none" }
  | { readonly action: "reset" }
  | { readonly action: "wait"; readonly score: number; readonly bestScore: number; readonly bestOutput: ScanOutput }
  | { readonly action: "commit"; readonly output: ScanOutput; readonly score: number };

interface PendingAudioState {
  startedAt: number;
  lastSeenAt: number;
  lastHintAt: number;
  lastImprovedAt: number;
  bestOutput: ScanOutput;
  bestScore: number;
}

export function computeAudioFocusQuality(audio: AudioDecodeInfo): number {
  const edgeFocus = Math.max(0.0, Math.min(1.0, audio.focusScore ?? 1.0));
  const psfAlpha = Math.max(0.0, audio.psfAlpha ?? 0.0);
  const psfQuality = 1.0 - Math.max(0.0, (psfAlpha - 0.015) * 6.0);
  return Math.max(0.0, Math.min(1.0, Math.min(edgeFocus, psfQuality)));
}

export class AudioFocusStabilizer {
  private readonly crispThreshold: number;
  private readonly instantCommitThreshold: number;
  private readonly acceptableThreshold: number;
  private readonly peakSettleWindowMs: number;
  private readonly steadyPlateauMs: number;
  private readonly maxWaitMs: number;
  private readonly lostResetMs: number;
  private pending: PendingAudioState | null = null;

  constructor(config: FocusStabilizerConfig = {}) {
    this.crispThreshold = config.crispThreshold ?? 0.84;
    this.instantCommitThreshold = config.instantCommitThreshold ?? 0.91;
    this.acceptableThreshold = config.acceptableThreshold ?? 0.7;
    this.peakSettleWindowMs = config.peakSettleWindowMs ?? 200;
    this.steadyPlateauMs = config.steadyPlateauMs ?? 700;
    this.maxWaitMs = config.maxWaitMs ?? 2000;
    this.lostResetMs = config.lostResetMs ?? 1200;
  }

  reset(): void {
    this.pending = null;
  }

  get isWaiting(): boolean {
    return this.pending !== null;
  }

  update(output: ScanOutput | null, hasHint: boolean, nowMs: number): FocusDecision {
    if (output === null) {
      const p = this.pending;
      if (p === null) {
        return { action: "none" };
      }
      if (hasHint) {
        p.lastHintAt = nowMs;
      }
      const lastActivity = Math.max(p.lastSeenAt, p.lastHintAt);
      if (nowMs - lastActivity > this.lostResetMs) {
        this.pending = null;
        return { action: "reset" };
      }
      if (
        nowMs - p.lastSeenAt <= 600 &&
        (nowMs - p.startedAt >= this.maxWaitMs ||
          (p.bestScore >= this.acceptableThreshold &&
            nowMs - p.lastImprovedAt >= this.steadyPlateauMs))
      ) {
        this.pending = null;
        return { action: "commit", output: p.bestOutput, score: p.bestScore };
      }
      return {
        action: "wait",
        score: p.bestScore,
        bestScore: p.bestScore,
        bestOutput: p.bestOutput,
      };
    }

    const audio = output.result.audio;
    if (!audio) {
      this.pending = null;
      return { action: "commit", output, score: 1.0 };
    }

    const score = computeAudioFocusQuality(audio);
    if (this.pending === null) {
      if (score >= this.instantCommitThreshold) {
        return { action: "commit", output, score };
      }
      this.pending = {
        startedAt: nowMs,
        lastSeenAt: nowMs,
        lastHintAt: nowMs,
        lastImprovedAt: nowMs,
        bestOutput: output,
        bestScore: score,
      };
      return { action: "wait", score, bestScore: score, bestOutput: output };
    }

    const p = this.pending;
    p.lastSeenAt = nowMs;
    p.lastHintAt = nowMs;
    if (score > p.bestScore + 0.008) {
      p.bestScore = score;
      p.bestOutput = output;
      p.lastImprovedAt = nowMs;
    }

    if (score >= this.instantCommitThreshold) {
      this.pending = null;
      return { action: "commit", output, score };
    }
    if (
      p.bestScore >= this.crispThreshold &&
      nowMs - p.lastImprovedAt >= this.peakSettleWindowMs
    ) {
      const { bestOutput, bestScore } = p;
      this.pending = null;
      return { action: "commit", output: bestOutput, score: bestScore };
    }
    if (
      nowMs - p.startedAt >= this.maxWaitMs ||
      (p.bestScore >= this.acceptableThreshold &&
        nowMs - p.lastImprovedAt >= this.steadyPlateauMs)
    ) {
      const { bestOutput, bestScore } = p;
      this.pending = null;
      return { action: "commit", output: bestOutput, score: bestScore };
    }

    return {
      action: "wait",
      score,
      bestScore: p.bestScore,
      bestOutput: p.bestOutput,
    };
  }
}
