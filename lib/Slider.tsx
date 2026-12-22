export default function Slider({
  label, hint, value, min, max, step = 1, onChange, format,
}: {
  label: string; hint?: string; value: number; min: number; max: number;
  step?: number; onChange: (v: number) => void; format?: (v: number) => string;
}) {
  return (
    <>
      <label className="row">
        <span className="lbl">{label}</span>
        <span className="ctl">
          <input type="range" min={min} max={max} step={step} value={value}
            onChange={(e) => onChange(Number(e.target.value))} />
        </span>
        <output>{format ? format(value) : value}</output>
      </label>
      {hint && <p className="hint">{hint}</p>}
    </>
  );
}
