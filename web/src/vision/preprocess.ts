export interface GrayFrame {
  readonly luma: Uint8Array;
  readonly width: number;
  readonly height: number;
  readonly scale: number;
  readonly offsetX: number;
  readonly offsetY: number;
}

function readRgbaChannel(
  rgba: Uint8ClampedArray,
  pixelIndex: number,
  useGreen: boolean,
): number {
  const p = pixelIndex * 4;
  return useGreen
    ? rgba[p + 1]
    : (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
}

/**
 * Convert RGBA frame to grayscale luma, box-averaging when downscaling so
 * narrow 1-module finder rings on dense codes are preserved cleanly.
 */
export function downscaleRgbaForDetection(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  maxDim = 1280,
  channel: "green" | "luma" = "green",
): GrayFrame {
  const longest = Math.max(width, height);
  const useGreen = channel === "green";
  if (longest <= maxDim) {
    const luma = new Uint8Array(width * height);
    if (useGreen) {
      for (let i = 0, p = 1; i < luma.length; i++, p += 4) {
        luma[i] = rgba[p];
      }
    } else {
      for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
        luma[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
      }
    }
    return { luma, width, height, scale: 1.0, offsetX: 0, offsetY: 0 };
  }

  const scale = maxDim / longest;
  const dw = Math.max(21, Math.round(width * scale));
  const dh = Math.max(21, Math.round(height * scale));
  const luma = new Uint8Array(dw * dh);
  const actualScale = dw / width;
  const invScaleX = width / dw;
  const invScaleY = height / dh;

  for (let y = 0; y < dh; y++) {
    const sy0 = Math.max(0, Math.floor(y * invScaleY));
    const sy1 = Math.min(height, Math.max(sy0 + 1, Math.ceil((y + 1) * invScaleY)));
    const dstRow = y * dw;
    for (let x = 0; x < dw; x++) {
      const sx0 = Math.max(0, Math.floor(x * invScaleX));
      const sx1 = Math.min(width, Math.max(sx0 + 1, Math.ceil((x + 1) * invScaleX)));
      let sum = 0;
      let cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const srcRow = sy * width;
        for (let sx = sx0; sx < sx1; sx++) {
          const p = (srcRow + sx) * 4;
          sum += useGreen
            ? rgba[p + 1]
            : (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
          cnt++;
        }
      }
      luma[dstRow + x] = (sum / cnt) | 0;
    }
  }

  return { luma, width: dw, height: dh, scale: actualScale, offsetX: 0, offsetY: 0 };
}

/**
 * Extract a rectangular ROI at native or bilinearly upscaled resolution
 * so distant tiny codes get >= 2-3px per module without running full-frame 2x.
 */
export function extractRoiGrayFrame(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  cropX: number,
  cropY: number,
  cropW: number,
  cropH: number,
  scaleFactor = 1.0,
  channel: "green" | "luma" = "green",
): GrayFrame {
  const useGreen = channel === "green";
  const x0 = Math.max(0, Math.min(width - 1, Math.floor(cropX)));
  const y0 = Math.max(0, Math.min(height - 1, Math.floor(cropY)));
  const x1 = Math.max(x0 + 1, Math.min(width, Math.ceil(cropX + cropW)));
  const y1 = Math.max(y0 + 1, Math.min(height, Math.ceil(cropY + cropH)));
  const cw = x1 - x0;
  const ch = y1 - y0;

  if (scaleFactor <= 1.0) {
    const luma = new Uint8Array(cw * ch);
    for (let ry = 0; ry < ch; ry++) {
      const srcRow = (y0 + ry) * width + x0;
      const dstRow = ry * cw;
      for (let rx = 0; rx < cw; rx++) {
        luma[dstRow + rx] = readRgbaChannel(rgba, srcRow + rx, useGreen);
      }
    }
    return { luma, width: cw, height: ch, scale: 1.0, offsetX: x0, offsetY: y0 };
  }

  const dw = Math.max(21, Math.round(cw * scaleFactor));
  const actualScale = dw / cw;
  const dh = Math.max(21, Math.round(ch * actualScale));
  const luma = new Uint8Array(dw * dh);

  for (let oy = 0; oy < dh; oy++) {
    const sy = Math.max(0, Math.min(ch - 1, (oy + 0.5) / actualScale - 0.5));
    const iy0 = Math.floor(sy);
    const iy1 = Math.min(ch - 1, iy0 + 1);
    const wy = sy - iy0;
    const w0y = 1.0 - wy;
    const row0 = (y0 + iy0) * width + x0;
    const row1 = (y0 + iy1) * width + x0;
    const dstRow = oy * dw;

    for (let ox = 0; ox < dw; ox++) {
      const sx = Math.max(0, Math.min(cw - 1, (ox + 0.5) / actualScale - 0.5));
      const ix0 = Math.floor(sx);
      const ix1 = Math.min(cw - 1, ix0 + 1);
      const wx = sx - ix0;
      const w0x = 1.0 - wx;

      const v00 = readRgbaChannel(rgba, row0 + ix0, useGreen);
      const v10 = readRgbaChannel(rgba, row0 + ix1, useGreen);
      const v01 = readRgbaChannel(rgba, row1 + ix0, useGreen);
      const v11 = readRgbaChannel(rgba, row1 + ix1, useGreen);
      luma[dstRow + ox] = Math.round(
        w0y * (w0x * v00 + wx * v10) + wy * (w0x * v01 + wx * v11),
      );
    }
  }

  return { luma, width: dw, height: dh, scale: actualScale, offsetX: x0, offsetY: y0 };
}

/**
 * Integral-image adaptive binarization (1 = dark, 0 = light).
 * Uses a local window (capped at 36px by default) so dark monitor bezels or
 * desks outside the quiet zone do not skew the corner finder thresholds.
 */
export function adaptiveBinarize(
  luma: Uint8Array,
  width: number,
  height: number,
  windowRadius?: number,
  biasFactor = 0.93,
  minDelta = 4,
): Uint8Array {
  const radius =
    windowRadius ?? Math.max(12, Math.min(36, Math.floor(Math.min(width, height) / 20)));
  const satW = width + 1;
  const sat = new Float64Array(satW * (height + 1));

  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    const lumaRow = y * width;
    const satRow = (y + 1) * satW;
    const prevSatRow = y * satW;
    for (let x = 0; x < width; x++) {
      rowSum += luma[lumaRow + x];
      sat[satRow + x + 1] = sat[prevSatRow + x + 1] + rowSum;
    }
  }

  const binary = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(height - 1, y + radius);
    const s0 = y0 * satW;
    const s1 = (y1 + 1) * satW;
    const dy = y1 - y0 + 1;
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width - 1, x + radius);
      const area = dy * (x1 - x0 + 1);
      const sum = sat[s1 + x1 + 1] - sat[s0 + x1 + 1] - sat[s1 + x0] + sat[s0 + x0];
      const mean = sum / area;
      const val = luma[rowOff + x];
      binary[rowOff + x] = val < mean * biasFactor && val < mean - minDelta ? 1 : 0;
    }
  }

  return binary;
}
