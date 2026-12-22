/**
 * Monocular depth in the browser (Depth Anything V2 Small, 8-bit).
 *
 * Output is disparity, not distance: higher means nearer. Normalised to
 * 0..1 across the frame so the warp can treat it as "how much this pixel
 * should shift".
 */
import * as ort from "onnxruntime-web";

/** The site lives under /<repo name> on GitHub Pages. */
const BASE = process.env.NEXT_PUBLIC_BASE_PATH || "";

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const PATCH = 14; // the model needs both sides to be a multiple of this

let session: ort.InferenceSession | null = null;

export async function loadDepth(
  backend: "webgpu" | "wasm",
  onStatus?: (s: string) => void,
): Promise<void> {
  if (session) return;
  onStatus?.("Downloading the depth model (27 MB, once)…");
  try {
    session = await ort.InferenceSession.create(`${BASE}/models/depth_small.onnx`, {
      executionProviders: [backend],
      graphOptimizationLevel: "all",
    });
  } catch {
    // 8-bit models are not always accepted by the graphics path
    session = await ort.InferenceSession.create(`${BASE}/models/depth_small.onnx`, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  }
}

export const depthReady = () => session !== null;

/** Work size for the depth pass — smaller than the frame is fine, depth is
 *  smooth and gets resized back up. */
function workSize(w: number, h: number, target = 322) {
  const s = target / Math.max(w, h);
  const r = (v: number) => Math.max(PATCH, Math.round((v * s) / PATCH) * PATCH);
  return { dw: r(w), dh: r(h) };
}

export async function estimateDepth(
  frame: ImageData,
  canvas: HTMLCanvasElement,
): Promise<Float32Array> {
  if (!session) throw new Error("depth model not loaded");
  const { width: W, height: H } = frame;
  const { dw, dh } = workSize(W, H);

  // resize the frame down for the model
  canvas.width = dw;
  canvas.height = dh;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  const src = new OffscreenCanvas(W, H);
  src.getContext("2d")!.putImageData(frame, 0, 0);
  ctx.drawImage(src, 0, 0, dw, dh);
  const small = ctx.getImageData(0, 0, dw, dh).data;

  const n = dw * dh;
  const f = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    f[i] = (small[i * 4] / 255 - MEAN[0]) / STD[0];
    f[n + i] = (small[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
    f[2 * n + i] = (small[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
  }

  const out = (await session.run({
    image: new ort.Tensor("float32", f, [1, 3, dh, dw]),
  })).depth as ort.Tensor;

  const [, oh, ow] = out.dims as number[];
  const raw = out.data as Float32Array;

  // normalise to 0..1, then bilinear-resample up to the frame size
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < raw.length; i++) {
    if (raw[i] < lo) lo = raw[i];
    if (raw[i] > hi) hi = raw[i];
  }
  const span = Math.max(hi - lo, 1e-6);

  const disp = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const sy = ((y + 0.5) * oh) / H - 0.5;
    const y0 = Math.max(0, Math.min(oh - 1, Math.floor(sy)));
    const y1 = Math.min(oh - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < W; x++) {
      const sx = ((x + 0.5) * ow) / W - 0.5;
      const x0 = Math.max(0, Math.min(ow - 1, Math.floor(sx)));
      const x1 = Math.min(ow - 1, x0 + 1);
      const fx = sx - x0;
      const a = raw[y0 * ow + x0], b = raw[y0 * ow + x1];
      const c = raw[y1 * ow + x0], d = raw[y1 * ow + x1];
      const v = (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
      disp[y * W + x] = (v - lo) / span;
    }
  }
  return disp;
}
