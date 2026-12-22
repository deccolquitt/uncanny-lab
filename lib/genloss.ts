/**
 * Generation loss in the browser.
 *
 * Encode an image to a latent, decode it back, repeat. Detail dissolves and
 * the model starts inventing colour. No prompt, no sampler — just the
 * autoencoder eating its own output.
 */
import * as ort from "onnxruntime-web";

/** The site lives under /<repo name> on GitHub Pages. */
const BASE = process.env.NEXT_PUBLIC_BASE_PATH || "";

export type Backend = "webgpu" | "wasm";

export interface EngineInfo {
  backend: Backend;
  reason: string;
  /** measured milliseconds per pass per megapixel on THIS machine */
  msPerMegapixelPass: number;
}

let sessions: {
  enc: ort.InferenceSession;
  dec: ort.InferenceSession;
  info: EngineInfo;
} | null = null;

/** Deterministic noise so the same seed gives the same result every run. */
function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(next: () => number) {
  // Box-Muller
  let u = 0;
  while (u === 0) u = next();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next());
}

async function webgpuAvailable(): Promise<boolean> {
  const nav = navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } };
  if (!nav.gpu) return false;
  try {
    return (await nav.gpu.requestAdapter()) !== null;
  } catch {
    return false;
  }
}

export async function loadEngine(
  onStatus?: (s: string) => void,
): Promise<EngineInfo> {
  if (sessions) return sessions.info;

  ort.env.wasm.wasmPaths = `${BASE}/ort/`;
  const gpu = await webgpuAvailable();
  // worker threads only help the processor path; spinning them up when the
  // graphics path will be used just slows the first load down
  // GitHub Pages can't send the headers threads need, so there it stays at one.
  ort.env.wasm.numThreads = gpu || !crossOriginIsolated
    ? 1
    : Math.min(4, navigator.hardwareConcurrency || 2);
  const providers: Backend[] = gpu ? ["webgpu"] : ["wasm"];
  const info: EngineInfo = gpu
    ? {
        backend: "webgpu",
        reason: "Using your graphics chip.",
        msPerMegapixelPass: 0,
      }
    : {
        backend: "wasm",
        reason:
          "Using your processor, which is slower. A recent version of Chrome will be faster.",
        msPerMegapixelPass: 0,
      };

  onStatus?.("Downloading the model…");
  const opts: ort.InferenceSession.SessionOptions = {
    executionProviders: providers,
    graphOptimizationLevel: "all",
  };

  try {
    const [enc, dec] = await Promise.all([
      ort.InferenceSession.create(`${BASE}/models/taesdxl_encoder.onnx`, opts),
      ort.InferenceSession.create(`${BASE}/models/taesdxl_decoder.onnx`, opts),
    ]);
    sessions = { enc, dec, info };
    info.msPerMegapixelPass = await calibrate();
  } catch (e) {
    if (info.backend === "webgpu") {
      // graphics path advertised but refused the model — fall back rather than fail
      const fallback: EngineInfo = {
        backend: "wasm",
        reason:
          "Using your processor, which is slower.",
        msPerMegapixelPass: 0,
      };
      const o2 = { ...opts, executionProviders: ["wasm" as const] };
      const [enc, dec] = await Promise.all([
        ort.InferenceSession.create(`${BASE}/models/taesdxl_encoder.onnx`, o2),
        ort.InferenceSession.create(`${BASE}/models/taesdxl_decoder.onnx`, o2),
      ]);
      sessions = { enc, dec, info: fallback };
      fallback.msPerMegapixelPass = await calibrate();
      return fallback;
    }
    throw e;
  }
  return sessions.info;
}

/** Time a couple of passes so the estimate shown to the user is measured on
 *  their machine rather than guessed. Hardware here varies by more than 10x. */
async function calibrate(): Promise<number> {
  if (!sessions) return 0;
  const W = 256, H = 256, n = W * H;
  const f = new Float32Array(3 * n);
  for (let i = 0; i < f.length; i++) f[i] = (i % 255) / 127.5 - 1;
  let t: ort.Tensor = new ort.Tensor("float32", f, [1, 3, H, W]);
  // one warm-up pass — the first is always slow while shaders compile
  t = (await sessions.dec.run({
    latent: (await sessions.enc.run({ image: t })).latent,
  })).image as ort.Tensor;
  const t0 = performance.now();
  const N = 2;
  for (let i = 0; i < N; i++) {
    t = (await sessions.dec.run({
      latent: (await sessions.enc.run({ image: t })).latent,
    })).image as ort.Tensor;
  }
  const msPerPass = (performance.now() - t0) / N;
  return msPerPass / ((W * H) / 1e6);
}

/** RGBA canvas pixels -> planar CHW float in [-1, 1]. */
function toTensor(px: Uint8ClampedArray, w: number, h: number) {
  const n = w * h;
  const f = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    f[i] = px[i * 4] / 127.5 - 1;
    f[n + i] = px[i * 4 + 1] / 127.5 - 1;
    f[2 * n + i] = px[i * 4 + 2] / 127.5 - 1;
  }
  return new ort.Tensor("float32", f, [1, 3, h, w]);
}

/** planar CHW float in [-1, 1] -> RGBA canvas pixels. */
function toPixels(t: ort.Tensor, w: number, h: number) {
  const f = t.data as Float32Array;
  const n = w * h;
  const px = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    px[i * 4] = (f[i] + 1) * 127.5;
    px[i * 4 + 1] = (f[n + i] + 1) * 127.5;
    px[i * 4 + 2] = (f[2 * n + i] + 1) * 127.5;
    px[i * 4 + 3] = 255;
  }
  return new ImageData(px, w, h);
}

export interface PassOptions {
  passes: number;
  sigma: number;
  seed: number;
  /** called after each pass, for live preview and progress */
  onPass?: (pass: number, preview: ImageData) => void;
  previewEvery?: number;
  signal?: AbortSignal;
}

export async function degrade(
  frame: ImageData,
  { passes, sigma, seed, onPass, previewEvery = 0, signal }: PassOptions,
): Promise<ImageData> {
  if (!sessions) throw new Error("engine not loaded");
  const { enc, dec } = sessions;
  const { width: w, height: h } = frame;
  let tensor: ort.Tensor = toTensor(frame.data, w, h);
  const next = rng(seed);

  for (let p = 1; p <= passes; p++) {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    const latent = (await enc.run({ image: tensor })).latent as ort.Tensor;

    if (sigma > 0) {
      const d = latent.data as Float32Array;
      for (let i = 0; i < d.length; i++) d[i] += gaussian(next) * sigma;
    }

    tensor = (await dec.run({ latent })).image as ort.Tensor;

    if (previewEvery && (p % previewEvery === 0 || p === passes)) {
      onPass?.(p, toPixels(tensor, w, h));
      // let the browser paint rather than locking the tab solid
      await new Promise((r) => setTimeout(r, 0));
    }
  }
  return toPixels(tensor, w, h);
}

export const engineReady = () => sessions !== null;
