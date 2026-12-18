/** Small line chart in plain SVG. Every point is a real measured value; nothing is smoothed. */
export interface Series {
  name: string;
  color: string;
  values: number[];
  dashed?: boolean;
}

export function LineChart({
  series,
  height = 90,
  xLabel,
  yLabel,
  describe,
}: {
  series: Series[];
  height?: number;
  xLabel: string;
  yLabel: string;
  /** Text alternative for screen readers. */
  describe: string;
}) {
  const W = 260;
  const H = height;
  const pad = { l: 34, r: 6, t: 6, b: 16 };
  const all = series.flatMap((s) => s.values).filter(Number.isFinite);
  const n = Math.max(2, ...series.map((s) => s.values.length));
  if (all.length === 0) {
    return <p className="py-3 text-center text-xs text-muted">No data yet.</p>;
  }
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  if (hi - lo < 1e-9) {
    hi += 1;
    lo -= 1;
  }
  const x = (i: number) => pad.l + (i / (n - 1)) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + (1 - (v - lo) / (hi - lo)) * (H - pad.t - pad.b);
  const fmt = (v: number) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(1)}k` : Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(2));

  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label={describe}>
        <line x1={pad.l} x2={W - pad.r} y1={y(hi)} y2={y(hi)} className="stroke-line" />
        <line x1={pad.l} x2={W - pad.r} y1={y(lo)} y2={y(lo)} className="stroke-line" />
        {lo < 0 && hi > 0 && <line x1={pad.l} x2={W - pad.r} y1={y(0)} y2={y(0)} className="stroke-line-strong" strokeDasharray="2 3" />}
        <text x={pad.l - 4} y={y(hi) + 3} textAnchor="end" fontSize="9" className="fill-muted">{fmt(hi)}</text>
        <text x={pad.l - 4} y={y(lo) + 3} textAnchor="end" fontSize="9" className="fill-muted">{fmt(lo)}</text>
        <text x={W - pad.r} y={H - 3} textAnchor="end" fontSize="9" className="fill-muted">{xLabel}</text>
        <text x={pad.l} y={H - 3} fontSize="9" className="fill-muted">{yLabel}</text>
        {series.map((s) =>
          s.values.length === 1 ? (
            <circle key={s.name} cx={x(0)} cy={y(s.values[0])} r="2.5" style={{ fill: s.color }} />
          ) : (
            <polyline
              key={s.name}
              fill="none"
              style={{ stroke: s.color }}
              strokeWidth="1.6"
              strokeDasharray={s.dashed ? '4 3' : undefined}
              points={s.values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ')}
            />
          ),
        )}
      </svg>
      <figcaption className="mt-1 flex flex-wrap gap-x-3 text-xs text-muted">
        {series.map((s) => (
          <span key={s.name} className="flex items-center gap-1">
            <span className="inline-block h-0.5 w-3" style={{ background: s.color }} />
            {s.name}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}
