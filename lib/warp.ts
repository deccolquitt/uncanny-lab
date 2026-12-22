/**
 * Depth reprojection — shift the virtual camera and let near things move
 * more than far things.
 *
 * Forward splat with a painter's algorithm ordered by depth, so nearer pixels
 * land on top. Pixels nothing lands on are holes, and there are two kinds:
 *   - 1-2px "cracks" wherever the image is stretched. A sampling artefact of
 *     the method, not revealed geometry. Filled by interpolating across.
 *   - wide bands at depth edges. Genuinely revealed background. Filled by
 *     stretching the nearest real pixel sideways.
 * Telling them apart matters: inpainting the cracks draws scratches across
 * the subject's face.
 */

export type WarpMode = "lateral" | "dolly";
export type Motion = "static" | "sweep" | "oscillate";

export interface WarpOptions {
  mode: WarpMode;
  /** peak shift as a percentage of frame width */
  amount: number;
  /** 0 = smooth depth; 2..16 = flatten into that many card-like layers */
  bands: number;
  /** 0..1 through the clip, for the animated modes */
  t: number;
  motion: Motion;
}

/** How far to shift on this frame, -1..1 scaled by amount. */
function offsetAt(t: number, motion: Motion) {
  if (motion === "sweep") return t * 2 - 1;
  if (motion === "oscillate") return Math.sin(t * Math.PI * 2);
  return 1;
}

export function warp(frame: ImageData, disp: Float32Array, o: WarpOptions): ImageData {
  const { width: W, height: H } = frame;
  const src = frame.data;
  const n = W * H;
  const out = new Uint8ClampedArray(n * 4);
  const hit = new Uint8Array(n);

  // flatten depth into discrete cards if asked
  const d = new Float32Array(n);
  if (o.bands >= 2) {
    const k = o.bands - 1;
    for (let i = 0; i < n; i++) d[i] = Math.round(disp[i] * k) / k;
  } else {
    d.set(disp);
  }

  const shift = (o.amount / 100) * W * offsetAt(o.t, o.motion);

  // counting sort by depth — far first, so near overwrites it
  const BUCKETS = 1024;
  const count = new Int32Array(BUCKETS + 1);
  const bucket = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const b = Math.min(BUCKETS - 1, Math.max(0, (d[i] * (BUCKETS - 1)) | 0));
    bucket[i] = b;
    count[b + 1]++;
  }
  for (let b = 0; b < BUCKETS; b++) count[b + 1] += count[b];
  const order = new Int32Array(n);
  const cursor = count.slice(0, BUCKETS);
  for (let i = 0; i < n; i++) order[cursor[bucket[i]]++] = i;

  for (let k = 0; k < n; k++) {
    const i = order[k];
    const x = i % W, y = (i / W) | 0;
    let tx: number, ty: number;
    if (o.mode === "lateral") {
      tx = Math.round(x + shift * d[i]);
      ty = y;
    } else {
      const s = 1 + (o.amount / 100) * offsetAt(o.t, o.motion) * d[i];
      tx = Math.round((x - W / 2) * s + W / 2);
      ty = Math.round((y - H / 2) * s + H / 2);
    }
    if (tx < 0 || tx >= W || ty < 0 || ty >= H) continue;
    const j = ty * W + tx;
    out[j * 4] = src[i * 4];
    out[j * 4 + 1] = src[i * 4 + 1];
    out[j * 4 + 2] = src[i * 4 + 2];
    out[j * 4 + 3] = 255;
    hit[j] = 1;
  }

  // pass over each row: short gaps get blended across, long gaps get the
  // nearest real pixel stretched into them
  for (let y = 0; y < H; y++) {
    const row = y * W;
    let x = 0;
    while (x < W) {
      if (hit[row + x]) { x++; continue; }
      let end = x;
      while (end < W && !hit[row + end]) end++;
      const len = end - x;
      const L = x - 1, R = end;
      const hasL = L >= 0, hasR = R < W;
      for (let p = x; p < end; p++) {
        const j = (row + p) * 4;
        if (len <= 2 && hasL && hasR) {
          const f = (p - L) / (R - L);
          for (let c = 0; c < 3; c++) {
            out[j + c] =
              out[(row + L) * 4 + c] * (1 - f) + out[(row + R) * 4 + c] * f;
          }
        } else {
          const from = hasL && (!hasR || p - L <= R - p) ? L : hasR ? R : -1;
          if (from >= 0) {
            for (let c = 0; c < 3; c++) out[j + c] = out[(row + from) * 4 + c];
          }
        }
        out[j + 3] = 255;
      }
      x = end;
    }
  }
  return new ImageData(out, W, H);
}
