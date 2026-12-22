"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Slider from "@/lib/Slider";
import Y7Logo from "@/lib/Y7Logo";
import { degrade, loadEngine, type EngineInfo } from "@/lib/genloss";
import { estimateDepth, loadDepth } from "@/lib/depth";
import { warp, type Motion, type WarpMode } from "@/lib/warp";
import {
  decodeAudio, encodeFrames, extractFrames, fitSize, loadVideo, pickMime,
  type VideoInfo,
} from "@/lib/video";

type Phase = "idle" | "reading" | "running" | "writing" | "done";
type Effect = "genloss" | "depth";

const PRESETS: { id: string; label: string; passes: number; sigma: number }[] = [
  { id: "n1", label: "Barely", passes: 1, sigma: 0 },
  { id: "n8", label: "Showing", passes: 8, sigma: 0 },
  { id: "n32", label: "Dissolving", passes: 32, sigma: 0 },
  { id: "n96", label: "Gone", passes: 96, sigma: 0 },
  { id: "n32-noise", label: "Gritty", passes: 32, sigma: 0.02 },
];

const BASE = process.env.NEXT_PUBLIC_BASE_PATH || "";

export default function Home() {
  const [engine, setEngine] = useState<EngineInfo | null>(null);
  const [engineErr, setEngineErr] = useState<string | null>(null);
  const [booting, setBooting] = useState("Starting up…");
  const [video, setVideo] = useState<VideoInfo | null>(null);
  const [fileName, setFileName] = useState("");
  const [effect, setEffect] = useState<Effect>("genloss");

  // clip
  const [start, setStart] = useState(0);
  const [duration, setDuration] = useState(2);
  const [fps, setFps] = useState(24);
  const [keepAudio, setKeepAudio] = useState(true);
  const [audioNote, setAudioNote] = useState("");
  const [hasAudio, setHasAudio] = useState<boolean | null>(null);
  const [longEdge, setLongEdge] = useState(384);
  // generation loss
  const [passes, setPasses] = useState(12);
  const [sigma, setSigma] = useState(0);
  const [seed, setSeed] = useState(7717);
  // depth
  const [wMode, setWMode] = useState<WarpMode>("lateral");
  const [amount, setAmount] = useState(4);
  const [bands, setBands] = useState(0);
  const [motion, setMotion] = useState<Motion>("oscillate");

  const [phase, setPhase] = useState<Phase>("idle");
  const [msg, setMsg] = useState("");
  const [pct, setPct] = useState(0);
  const [outUrl, setOutUrl] = useState<string | null>(null);
  const [outExt, setOutExt] = useState("mp4");
  const [noRecorder, setNoRecorder] = useState(false);
  const [dragging, setDragging] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const workRef = useRef<HTMLCanvasElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const dragDepth = useRef(0);

  useEffect(() => {
    loadEngine(setBooting)
      .then((i) => { setEngine(i); setBooting(""); })
      .catch((e) => setEngineErr(e.message ?? String(e)));
  }, []);
  useEffect(() => setNoRecorder(!pickMime()), []);

  // ?effect=depth links straight to that one
  useEffect(() => {
    const want = new URLSearchParams(window.location.search).get("effect");
    if (want === "depth" || want === "genloss") setEffect(want);
  }, []);

  const chooseEffect = (id: Effect) => {
    setEffect(id);
    setOutUrl(null);
    const u = new URL(window.location.href);
    u.searchParams.set("effect", id);
    window.history.replaceState(null, "", u);
  };

  // a file dropped anywhere else navigates the browser away and loses the page
  useEffect(() => {
    const stop = (e: DragEvent) => e.preventDefault();
    window.addEventListener("dragover", stop);
    window.addEventListener("drop", stop);
    return () => {
      window.removeEventListener("dragover", stop);
      window.removeEventListener("drop", stop);
    };
  }, []);

  const paint = useCallback((img: ImageData) => {
    const cv = canvasRef.current;
    if (!cv) return;
    if (cv.width !== img.width || cv.height !== img.height) {
      cv.width = img.width; cv.height = img.height;
    }
    cv.getContext("2d")!.putImageData(img, 0, 0);
  }, []);

  function accept(list: FileList | null) {
    const f = list?.[0];
    if (!f) return;
    if (!f.type.startsWith("video/")) {
      setEngineErr(`"${f.name}" is not a video file.`);
      return;
    }
    setEngineErr(null);
    pick(f);
  }

  async function pick(file: File) {
    setOutUrl(null); setPhase("idle"); setPct(0); setMsg("");
    try {
      const info = await loadVideo(file);
      setVideo(info); setFileName(file.name);
      setDuration(Math.min(4, info.duration)); setStart(0);
      const { frames } = await extractFrames(info, {
        start: 0, duration: 1 / 12, fps: 12, longEdge,
      });
      paint(frames[0]);
      setHasAudio(null);
      decodeAudio(file).then((b) => setHasAudio(!!b));
    } catch (e) {
      setEngineErr(e instanceof Error ? e.message : String(e));
    }
  }

  const totalFrames = Math.max(1, Math.round(duration * fps));
  const dims = video ? fitSize(video.width, video.height, longEdge) : null;

  // Frames are held uncompressed while this runs, so length is limited by
  // memory, not by time. ~450 MB keeps a tab comfortable alongside the model.
  const FRAME_BUDGET_BYTES = 450 * 1024 * 1024;
  const bytesPerFrame = dims ? dims.width * dims.height * 4 : 1;
  const maxFrames = Math.max(8, Math.floor(FRAME_BUDGET_BYTES / bytesPerFrame));
  const maxSeconds = video
    ? Math.min(video.duration - start, maxFrames / fps)
    : 1;
  useEffect(() => {
    if (video && duration > maxSeconds) setDuration(Math.max(0.25, maxSeconds));
  }, [video, duration, maxSeconds]);
  const est = engine && dims && effect === "genloss"
    ? (totalFrames * passes * ((dims.width * dims.height) / 1e6) *
       engine.msPerMegapixelPass) / 1000
    : 0;

  async function run() {
    if (!video || !engine) return;
    const ac = new AbortController();
    abortRef.current = ac;
    setOutUrl(null);
    const t0 = performance.now();
    const left = (done: number, total: number) => {
      const per = (performance.now() - t0) / Math.max(done, 1);
      const s = (per * (total - done)) / 1000;
      return s < 1 ? "" : s < 90 ? ` · about ${Math.round(s)}s left`
        : ` · about ${(s / 60).toFixed(1)} min left`;
    };

    try {
      if (effect === "depth") {
        setPhase("running"); setPct(0);
        setMsg("Getting the depth model ready…");
        await loadDepth(engine.backend, setMsg);
      }

      setPhase("reading"); setPct(0);
      const { frames } = await extractFrames(video, {
        start, duration, fps, longEdge, signal: ac.signal,
        onProgress: (d, t) => { setPct(d / t); setMsg(`Reading frame ${d} of ${t}`); },
      });

      setPhase("running");
      const out: ImageData[] = [];
      for (let i = 0; i < frames.length; i++) {
        if (ac.signal.aborted) throw new DOMException("cancelled", "AbortError");
        let result: ImageData;
        if (effect === "genloss") {
          result = await degrade(frames[i], {
            passes, sigma, seed: seed + i, signal: ac.signal,
            previewEvery: Math.max(1, Math.round(passes / 4)),
            onPass: (_p, prev) => paint(prev),
          });
        } else {
          const disp = await estimateDepth(frames[i], workRef.current!);
          result = warp(frames[i], disp, {
            mode: wMode, amount, bands, motion,
            t: frames.length > 1 ? i / (frames.length - 1) : 0,
          });
          paint(result);
        }
        out.push(result);
        // @ts-expect-error deliberately dropping the reference so the browser
        // can reclaim the input frame while the rest are still being processed
        frames[i] = null;
        setPct((i + 1) / frames.length);
        setMsg(`Frame ${i + 1} of ${frames.length}${left(i + 1, frames.length)}`);
        await new Promise((r) => setTimeout(r, 0));
      }

      setPhase("writing"); setPct(0);
      // recorded in real time, so this step takes about as long as the clip
      const buffer = keepAudio ? await decodeAudio(video.file) : null;
      const { blob, ext, hadAudio } = await encodeFrames(out, fps, {
        audio: buffer ? { buffer, start, duration } : null,
        onProgress: (d, t) => {
          setPct(d / t);
          setMsg(`Writing frame ${d} of ${t}`);
        },
      });
      setOutUrl(URL.createObjectURL(blob)); setOutExt(ext);
      setAudioNote(
        !keepAudio ? ""
          : hadAudio ? ""
            : "No sound in the result — this browser could not read that file's audio.",
      );
      setPhase("done"); setMsg("");
    } catch (e) {
      setPhase("idle");
      setMsg(e instanceof DOMException && e.name === "AbortError"
        ? "Stopped."
        : e instanceof Error ? e.message : String(e));
    }
  }

  const busy = phase === "reading" || phase === "running" || phase === "writing";
  const activePreset = PRESETS.find((p) => p.passes === passes && p.sigma === sigma);

  const chip = (on: boolean, label: string, onClick: () => void) => (
    <button key={label} type="button" disabled={busy} onClick={onClick}
      className={on ? "chip on" : "chip"}>
      {label}
    </button>
  );
  const effects = (
    <div className="chips">
      {chip(effect === "genloss", "Generation loss", () => chooseEffect("genloss"))}
      {chip(effect === "depth", "Depth shift", () => chooseEffect("depth"))}
    </div>
  );

  return (
    <main className="page">
      <header className="top">
        <Y7Logo />
        <h1>Uncanny Lab</h1>
        <p className="lede">Make a video look slightly wrong.</p>
      </header>

      <section className="panel">
        <h2>Effect</h2>
        {effects}
        <p className="hint wide">
          {effect === "genloss"
            ? "Runs each frame through an image model over and over until it dissolves."
            : "Works out how far away things are, then moves the camera."}
        </p>
        <video key={effect} className="example" autoPlay loop muted playsInline
          src={`${BASE}/example-${effect}.mp4`} />
        <p className="example-note"><span>Before</span><span>After</span></p>
      </section>

      <section className="panel">
        <h2>Video</h2>
        <label
          className={dragging ? "drop over" : "drop"}
          onDragEnter={(e) => { e.preventDefault(); dragDepth.current++; setDragging(true); }}
          onDragOver={(e) => e.preventDefault()}
          onDragLeave={(e) => {
            e.preventDefault(); dragDepth.current--;
            if (dragDepth.current <= 0) setDragging(false);
          }}
          onDrop={(e) => {
            e.preventDefault(); dragDepth.current = 0; setDragging(false);
            accept(e.dataTransfer.files);
          }}
        >
          <input type="file" accept="video/*" onChange={(e) => accept(e.target.files)} />
          <b>{fileName || "Drop a video here"}</b>
          <small>
            {video
              ? `${video.width} × ${video.height} · ${video.duration.toFixed(1)} s · click to replace`
              : "or click to choose"}
          </small>
        </label>
      </section>

      {video && (
        <>
          <section className="panel">
            <h2>Look</h2>
            {effect === "genloss" ? (
              <>
                <div className="chips presets">
                  {PRESETS.map((p) => chip(activePreset?.id === p.id, p.label,
                    () => { setPasses(p.passes); setSigma(p.sigma); }))}
                </div>
                <Slider label="Amount" value={passes} min={1} max={96} onChange={setPasses}
                  hint="Starts to show around 8. Past 40 the picture is gone." />
                <Slider label="Noise" value={sigma} min={0} max={0.15} step={0.005}
                  onChange={setSigma} format={(v) => v.toFixed(3)} hint="Adds grit." />
                <div className="row">
                  <label className="lbl" htmlFor="seed">Seed</label>
                  <div className="ctl">
                    <input id="seed" type="number" value={seed}
                      onChange={(e) => setSeed(Number(e.target.value) || 0)} />
                    <button type="button" className="btn"
                      onClick={() => setSeed(Math.floor(Math.random() * 99999))}>
                      New
                    </button>
                  </div>
                </div>
                <p className="hint">The same number always gives the same result.</p>
              </>
            ) : (
              <>
                <div className="row">
                  <span className="lbl">Direction</span>
                  <div className="chips">
                    {chip(wMode === "lateral", "Sideways", () => setWMode("lateral"))}
                    {chip(wMode === "dolly", "Push in", () => setWMode("dolly"))}
                  </div>
                </div>
                <div className="row">
                  <span className="lbl">Movement</span>
                  <div className="chips">
                    {chip(motion === "static", "Held", () => setMotion("static"))}
                    {chip(motion === "sweep", "Drift", () => setMotion("sweep"))}
                    {chip(motion === "oscillate", "Rock", () => setMotion("oscillate"))}
                  </div>
                </div>
                <Slider label="Amount" value={amount} min={0.5} max={12} step={0.5}
                  onChange={setAmount} format={(v) => `${v}%`}
                  hint="Past about 6% you can see the torn edges." />
                <Slider label="Layers" value={bands} min={0} max={16} onChange={setBands}
                  format={(v) => (v < 2 ? "Off" : `${v}`)}
                  hint="Cuts the scene into flat cards, like a pop-up book." />
              </>
            )}
          </section>

          <section className="panel">
            <h2>Output</h2>
            <Slider label="Start" value={start} min={0}
              max={Math.max(0, video.duration - 0.25)} step={0.05}
              onChange={setStart} format={(v) => `${v.toFixed(1)} s`} />
            <Slider label="Length" value={duration} min={0.25} max={Math.max(0.25, maxSeconds)}
              step={0.25} onChange={setDuration} format={(v) => `${v.toFixed(1)} s`}
              hint={`${totalFrames} frames. Up to ${maxSeconds.toFixed(1)} s at this size.`} />
            <Slider label="Frame rate" value={fps} min={4} max={30} onChange={setFps}
              format={(v) => `${v} fps`} />
            <Slider label="Size" value={longEdge} min={128} max={768} step={64}
              onChange={setLongEdge} format={(v) => `${v} px`}
              hint={dims ? `${dims.width} × ${dims.height}. Bigger is slower.` : undefined} />
            <div className="row">
              <span className="lbl">Sound</span>
              <label className="check">
                <input type="checkbox" checked={keepAudio} disabled={hasAudio === false}
                  onChange={(e) => setKeepAudio(e.target.checked)} />
                {hasAudio === false ? "This video has no sound" : "Keep the original sound"}
              </label>
            </div>
          </section>
        </>
      )}

      <section className="panel">
        <h2>Run</h2>
        {engineErr && <p className="err">{engineErr}</p>}
        <button type="button" className={busy ? "go stop" : "go"} disabled={!engine || !video}
          onClick={busy ? () => abortRef.current?.abort() : run}>
          {busy ? "Stop" : "Make it"}
        </button>
        {!engine && !engineErr && (
          <p className="status">{booting} About 15 MB, the first time only.</p>
        )}
        {engine && !busy && !msg && phase !== "done" && (
          <p className="status">
            {engine.reason}
            {video && effect === "genloss" && ` Takes roughly ${est < 60
              ? `${Math.max(1, Math.round(est))} s` : `${(est / 60).toFixed(1)} min`}.`}
            {video && effect === "depth" && " Downloads 27 MB, the first time only."}
          </p>
        )}
        {noRecorder && <p className="err">This browser can show the result but can&rsquo;t save it.</p>}
        {(busy || msg) && (
          <>
            <div className="bar"><i style={{ width: `${Math.round(pct * 100)}%` }} /></div>
            <p className="status">{msg}</p>
          </>
        )}
      </section>

      <section className="panel" hidden={!video}>
        <h2>{outUrl ? "Result" : "Preview"}</h2>
        {outUrl && <video className="out" src={outUrl} controls autoPlay loop muted playsInline />}
        <canvas ref={canvasRef} className="out" hidden={!!outUrl} />
        {outUrl && (
          <>
            <div className="actions">
              <a className="go" href={outUrl} download={`uncanny-${effect}-${seed}.${outExt}`}>Download</a>
            </div>
            {audioNote && <p className="spec">{audioNote}</p>}
          </>
        )}
      </section>
      <canvas ref={workRef} hidden />

      <p className="foot">Runs in your browser. Nothing is uploaded.</p>
    </main>
  );
}
