/**
 * Video in and out, using only what Safari supports.
 *
 * Frames are pulled by seeking a <video> element and drawing to a canvas
 * rather than WebCodecs, and written back with MediaRecorder rather than
 * VideoEncoder. Both of the newer APIs are faster but neither is dependable
 * on the Macs this is aimed at.
 */

export interface VideoInfo {
  duration: number;
  width: number;
  height: number;
  url: string;
  el: HTMLVideoElement;
  file: File;
}

export function loadVideo(file: File): Promise<VideoInfo> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const el = document.createElement("video");
    el.preload = "auto";
    el.muted = true;
    el.playsInline = true;
    el.src = url;
    el.onloadedmetadata = () =>
      resolve({
        duration: el.duration,
        width: el.videoWidth,
        height: el.videoHeight,
        url,
        el,
        file,
      });
    el.onerror = () =>
      reject(new Error("That file could not be read as a video."));
  });
}

/** Fit a long edge while keeping the aspect ratio, rounded to a multiple of 8
 *  because the model downsamples by 8. */
export function fitSize(w: number, h: number, longEdge: number) {
  const s = longEdge / Math.max(w, h);
  const r = (v: number) => Math.max(8, Math.round((v * s) / 8) * 8);
  return { width: r(w), height: r(h) };
}

function seek(el: HTMLVideoElement, t: number) {
  return new Promise<void>((resolve, reject) => {
    const ok = () => {
      el.removeEventListener("seeked", ok);
      el.removeEventListener("error", bad);
      resolve();
    };
    const bad = () => {
      el.removeEventListener("seeked", ok);
      el.removeEventListener("error", bad);
      reject(new Error("Could not seek the video."));
    };
    el.addEventListener("seeked", ok);
    el.addEventListener("error", bad);
    el.currentTime = t;
  });
}

export interface ExtractOptions {
  start: number;
  duration: number;
  fps: number;
  longEdge: number;
  onProgress?: (done: number, total: number) => void;
  signal?: AbortSignal;
}

export async function extractFrames(
  info: VideoInfo,
  { start, duration, fps, longEdge, onProgress, signal }: ExtractOptions,
): Promise<{ frames: ImageData[]; width: number; height: number }> {
  const { width, height } = fitSize(info.width, info.height, longEdge);
  const cv = document.createElement("canvas");
  cv.width = width;
  cv.height = height;
  const ctx = cv.getContext("2d", { willReadFrequently: true })!;
  const total = Math.max(1, Math.round(duration * fps));
  const frames: ImageData[] = [];

  for (let i = 0; i < total; i++) {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    await seek(info.el, Math.min(start + i / fps, info.duration - 1e-3));
    ctx.drawImage(info.el, 0, 0, width, height);
    frames.push(ctx.getImageData(0, 0, width, height));
    onProgress?.(i + 1, total);
  }
  return { frames, width, height };
}

/** Best container this browser will actually record. Safari gives mp4,
 *  Chrome gives webm.
 *
 *  When there is sound to keep, the codec string has to name an audio codec
 *  as well — a video-only mime can leave the recorder quietly dropping the
 *  audio track it was handed. */
export function pickMime(withAudio = false): { mime: string; ext: string } | null {
  if (typeof MediaRecorder === "undefined") return null;
  const withSound = [
    { mime: "video/mp4;codecs=avc1.42E01E,mp4a.40.2", ext: "mp4" },
    { mime: "video/webm;codecs=vp9,opus", ext: "webm" },
    { mime: "video/webm;codecs=vp8,opus", ext: "webm" },
  ];
  const anything = [
    { mime: "video/mp4;codecs=avc1.42E01E", ext: "mp4" },
    { mime: "video/mp4", ext: "mp4" },
    { mime: "video/webm;codecs=vp9", ext: "webm" },
    { mime: "video/webm", ext: "webm" },
  ];
  const list = withAudio ? [...withSound, ...anything] : anything;
  return list.find((o) => MediaRecorder.isTypeSupported(o.mime)) ?? null;
}

/** Decoding the file's audio outright beats capturing it from a playing
 *  <video>: the element is muted for frame-seeking (muting silences a
 *  MediaElementSource too), and live playback drifts against the recording.
 *  An AudioBuffer can be started at the exact moment recording begins. */
const decoded = new WeakMap<File, AudioBuffer | null>();

function makeCtx(): AudioContext {
  const Ctor =
    window.AudioContext ??
    (window as unknown as { webkitAudioContext: typeof AudioContext })
      .webkitAudioContext;
  return new Ctor();
}

export async function decodeAudio(file: File): Promise<AudioBuffer | null> {
  if (decoded.has(file)) return decoded.get(file)!;
  let buf: AudioBuffer | null = null;
  try {
    const ctx = makeCtx();
    const bytes = await file.arrayBuffer();
    buf = await ctx.decodeAudioData(bytes);
    if (!buf.length || buf.numberOfChannels === 0) buf = null;
    void ctx.close();
  } catch {
    buf = null; // no audio track, or a codec this browser will not decode
  }
  decoded.set(file, buf);
  return buf;
}

export interface EncodeOptions {
  /** the original's decoded audio, and where in it to start */
  audio?: { buffer: AudioBuffer; start: number; duration: number } | null;
  onProgress?: (done: number, total: number) => void;
}

export async function encodeFrames(
  frames: ImageData[],
  fps: number,
  { audio, onProgress }: EncodeOptions = {},
): Promise<{ blob: Blob; ext: string; hadAudio: boolean }> {
  const picked = pickMime(!!audio);
  if (!picked) throw new Error("This browser cannot record video.");

  const { width, height } = frames[0];
  const cv = document.createElement("canvas");
  cv.width = width;
  cv.height = height;
  const ctx = cv.getContext("2d")!;

  let stream = cv.captureStream(0);
  let track = stream.getVideoTracks()[0] as CanvasCaptureMediaStreamTrack;
  const manual = typeof track.requestFrame === "function";
  if (!manual) {
    stream = cv.captureStream(fps);
    track = stream.getVideoTracks()[0] as CanvasCaptureMediaStreamTrack;
  }

  let hadAudio = false;
  let actx: AudioContext | null = null;
  let source: AudioBufferSourceNode | null = null;
  if (audio) {
    try {
      actx = makeCtx();
      await actx.resume();
      const dest = actx.createMediaStreamDestination();
      source = actx.createBufferSource();
      source.buffer = audio.buffer;
      source.connect(dest); // deliberately not to the speakers
      stream.addTrack(dest.stream.getAudioTracks()[0]);
      hadAudio = true;
    } catch {
      hadAudio = false;
    }
  }

  const rec = new MediaRecorder(stream, {
    mimeType: picked.mime,
    videoBitsPerSecond: 8_000_000,
  });
  const chunks: BlobPart[] = [];
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  const done = new Promise<void>((r) => (rec.onstop = () => r()));
  rec.start();
  // started only now, so the audio lines up with frame one
  if (source && audio) {
    source.start(0, audio.start, audio.duration);
  }

  // Real time, deliberately. The recording is timestamped by the clock, so
  // pushing frames faster than fps makes the finished video play fast — which
  // is exactly what it used to do.
  const step = 1000 / fps;
  const t0 = performance.now();
  for (let i = 0; i < frames.length; i++) {
    ctx.putImageData(frames[i], 0, 0);
    if (manual) track.requestFrame();
    const target = t0 + (i + 1) * step;
    const wait = target - performance.now();
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    onProgress?.(i + 1, frames.length);
  }

  await new Promise((r) => setTimeout(r, 120));
  rec.stop();
  await done;
  try { source?.stop(); } catch { /* already ended */ }
  void actx?.close();
  stream.getTracks().forEach((t) => t.stop());
  return { blob: new Blob(chunks, { type: picked.mime }), ext: picked.ext, hadAudio };
}
