import type { ReactNode } from 'react';

export const btn =
  'rounded border border-lab-line bg-lab-raised px-3 py-1.5 font-medium hover:border-lab-accent disabled:opacity-40';

export function Panel({ title, children, className = '' }: { title: string; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-md border border-lab-line bg-lab-panel p-3 ${className}`}>
      <h2 className="mb-2 text-xs font-semibold tracking-wider text-lab-muted uppercase">{title}</h2>
      {children}
    </section>
  );
}

export function Row({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex justify-between gap-2 py-0.5">
      <span className="text-lab-muted">{label}</span>
      <span className="font-mono tabular-nums">{value}</span>
    </div>
  );
}

export function Toggle({ label, checked, onChange, hint }: { label: string; checked: boolean; onChange: (v: boolean) => void; hint?: string }) {
  return (
    <label className="flex cursor-pointer items-start gap-2 py-0.5" title={hint}>
      <input type="checkbox" className="mt-1 accent-lab-accent" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>
        {label}
        {hint && <span className="block text-xs text-lab-muted">{hint}</span>}
      </span>
    </label>
  );
}

/** Small segmented button group. */
export function Segmented<T extends string>({
  value, options, onChange, label,
}: { value: T; options: { value: T; label: string; title?: string }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="flex flex-wrap gap-1" role="group" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.value}
          title={o.title}
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
          className={`rounded border px-2 py-1 text-sm ${o.value === value ? 'border-lab-accent bg-lab-raised text-lab-accent' : 'border-lab-line bg-lab-bg hover:border-lab-accent'}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
