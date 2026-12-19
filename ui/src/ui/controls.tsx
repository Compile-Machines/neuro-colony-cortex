import { type ReactNode, useEffect, useId, useRef, useState } from 'react';

const base =
  'inline-flex items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40';

/** Secondary action. */
export const btn = `${base} border border-line bg-raised text-ink hover:border-line-strong hover:bg-sunken active:bg-canvas`;
/** The one main action of an area. */
export const btnPrimary = `${base} bg-accent text-on-accent hover:bg-accent-strong active:bg-accent disabled:hover:bg-accent`;
/** Text-only action (inline). */
export const btnLink = 'text-[13px] text-accent underline-offset-2 hover:underline';

const FOLDED_KEY = 'folded';
function readFolded(): Record<string, boolean> {
  try {
    return (JSON.parse(localStorage.getItem(FOLDED_KEY) ?? '{}') as Record<string, boolean> | null) ?? {};
  } catch {
    return {};
  }
}

/** Whether a named part of the page is folded away, remembered between visits. */
export function useFolded(name: string): [boolean, (folded: boolean) => void] {
  const [folded, setFolded] = useState(() => readFolded()[name] === true);
  const set = (v: boolean) => {
    setFolded(v);
    localStorage.setItem(FOLDED_KEY, JSON.stringify({ ...readFolded(), [name]: v }));
  };
  return [folded, set];
}

const TURN = { right: '', down: 'rotate-90', left: 'rotate-180', up: '-rotate-90' };
export function FoldArrow({ to }: { to: keyof typeof TURN }) {
  return (
    <svg viewBox="0 0 12 12" className={`size-3 shrink-0 ${TURN[to]}`} fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M4.5 2.5 8 6l-3.5 3.5" />
    </svg>
  );
}

/**
 * A section of a side column: sections are separated by hairlines, not boxed. Click the title to
 * fold it. Pass `open` and `onOpen` when the caller keeps that state; `closedNote` shows while folded.
 */
export function Panel({ title, children, aside, className = '', open, onOpen, closedNote }: {
  title: string;
  children: ReactNode;
  aside?: ReactNode;
  className?: string;
  open?: boolean;
  onOpen?: (open: boolean) => void;
  closedNote?: ReactNode;
}) {
  const [folded, setFolded] = useFolded(title);
  const shown = open ?? !folded;
  const toggle = () => (onOpen ? onOpen(!shown) : setFolded(shown));
  return (
    <section className={`border-t border-line px-4 first:border-t-0 ${shown ? 'pb-4' : 'pb-1'} ${className}`}>
      <div className={`flex items-center justify-between gap-2 pt-1 ${shown ? 'pb-1' : ''}`}>
        <h2 className="min-w-0 flex-1 text-[13px] font-semibold text-ink">
          <button className="-ml-1 flex w-full items-center gap-1.5 rounded-md px-1 py-2 text-left hover:text-accent" aria-expanded={shown} onClick={toggle}>
            <FoldArrow to={shown ? 'down' : 'right'} />
            {title}
          </button>
        </h2>
        {aside}
      </div>
      {shown ? children : closedNote && <div className="pb-3">{closedNote}</div>}
    </section>
  );
}

/** A side column that folds to a narrow strip, giving its space to the views. */
export function SidePanel({ label, side, folded, onFold, children }: {
  label: string;
  side: 'left' | 'right';
  folded: boolean;
  onFold: (folded: boolean) => void;
  children: ReactNode;
}) {
  const outward = side;
  const inward = side === 'left' ? 'right' : 'left';
  return (
    <aside aria-label={label} className="flex min-h-0 flex-col overflow-hidden rounded-lg border border-line bg-surface">
      {/* One button in both states, so keyboard focus stays on it. */}
      <button
        className={`flex items-center gap-2 text-xs text-muted hover:bg-raised hover:text-ink ${folded ? 'h-full flex-col py-3' : 'shrink-0 justify-between border-b border-line px-4 py-2'}`}
        aria-expanded={!folded}
        title={folded ? `Open ${label.toLowerCase()}` : `Fold ${label.toLowerCase()} away`}
        onClick={() => onFold(!folded)}
      >
        <span className={folded ? 'order-2 [writing-mode:vertical-rl]' : ''}>{label}</span>
        <FoldArrow to={folded ? inward : outward} />
      </button>
      {!folded && <div className="min-h-0 flex-1 overflow-y-auto">{children}</div>}
    </aside>
  );
}

/** A labelled readout. Numbers use aligned digits. */
export function Row({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex justify-between gap-3 py-[3px] text-[13px]">
      <span className="text-muted">{label}</span>
      <span className="text-right tabular-nums">{value}</span>
    </div>
  );
}

/** Field label with an optional value shown on the right (for sliders). */
export function FieldLabel({ children, value }: { children: ReactNode; value?: ReactNode }) {
  return (
    <span className="flex justify-between text-[13px] text-muted">
      {children}
      {value !== undefined && <span className="text-ink tabular-nums">{value}</span>}
    </span>
  );
}

export function Toggle({ label, checked, onChange, hint }: { label: string; checked: boolean; onChange: (v: boolean) => void; hint?: string }) {
  return (
    <label className="flex cursor-pointer items-start gap-2.5 py-1 text-[13px]">
      <input type="checkbox" className="mt-0.5 size-4 shrink-0 cursor-pointer" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>
        {label}
        {hint && <span className="block text-xs text-muted">{hint}</span>}
      </span>
    </label>
  );
}

/** Segmented control: one track, equal segments, the chosen one raised. */
export function Segmented<T extends string>({
  value, options, onChange, label, columns,
}: {
  value: T;
  options: { value: T; label: string; title?: string }[];
  onChange: (v: T) => void;
  label: string;
  /** Lay segments on a grid of this many columns (for long option lists). */
  columns?: number;
}) {
  return (
    <div
      className={`${columns ? 'grid' : 'flex flex-wrap'} gap-0.5 rounded-md border border-line bg-sunken p-0.5`}
      style={columns ? { gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` } : undefined}
      role="group"
      aria-label={label}
    >
      {options.map((o) => {
        const on = o.value === value;
        return (
          <button
            key={o.value}
            title={o.title || undefined}
            aria-pressed={on}
            onClick={() => onChange(o.value)}
            className={`flex-auto rounded px-2 py-1 text-[13px] whitespace-nowrap transition-colors ${
              on ? 'bg-raised font-medium text-ink shadow-sm ring-1 ring-line-strong' : 'text-muted hover:bg-raised/60 hover:text-ink'
            }`}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

function Chevron() {
  return (
    <svg viewBox="0 0 24 24" className="size-4 shrink-0 text-muted" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="m6 9 6 6 6-6" />
    </svg>
  );
}

/**
 * Single-choice dropdown (listbox pattern): a button that announces the value, and a list with
 * arrow keys, Home/End, typeahead, Enter/Space to choose and Escape to close.
 */
export function Listbox<T extends string>({
  value, options, onChange, label,
}: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; label: string }) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const id = useId();
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const typed = useRef({ text: '', at: 0 });
  const current = options.find((o) => o.value === value);

  useEffect(() => {
    if (!open) return;
    const close = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', close);
    list.current?.focus();
    return () => document.removeEventListener('pointerdown', close);
  }, [open]);

  const openList = () => {
    setActive(Math.max(0, options.findIndex((o) => o.value === value)));
    setOpen(true);
  };
  const choose = (i: number) => {
    if (options[i]) onChange(options[i].value);
    setOpen(false);
    button.current?.focus();
  };
  const onListKey = (e: React.KeyboardEvent) => {
    const last = options.length - 1;
    const keys: Record<string, () => void> = {
      ArrowDown: () => setActive((a) => Math.min(last, a + 1)),
      ArrowUp: () => setActive((a) => Math.max(0, a - 1)),
      Home: () => setActive(0),
      End: () => setActive(last),
      Enter: () => choose(active),
      ' ': () => choose(active),
      Escape: () => {
        setOpen(false);
        button.current?.focus();
      },
      Tab: () => setOpen(false),
    };
    if (keys[e.key]) {
      if (e.key !== 'Tab') e.preventDefault();
      keys[e.key]();
    } else if (e.key.length === 1) {
      const now = performance.now();
      typed.current = { text: (now - typed.current.at < 600 ? typed.current.text : '') + e.key.toLowerCase(), at: now };
      const hit = options.findIndex((o) => o.label.toLowerCase().startsWith(typed.current.text));
      if (hit >= 0) setActive(hit);
    }
  };

  return (
    <div ref={root} className="relative">
      <button
        ref={button}
        type="button"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={`${id}-list`}
        aria-label={`${label}: ${current?.label ?? ''}`}
        onClick={() => (open ? setOpen(false) : openList())}
        onKeyDown={(e) => {
          if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
            e.preventDefault();
            openList();
          }
        }}
        className="flex w-full items-center justify-between gap-2 rounded-md border border-line bg-sunken py-1.5 pr-2.5 pl-3 text-left text-[13px] text-ink transition-colors hover:border-line-strong"
      >
        <span className="truncate">{current?.label ?? 'Choose'}</span>
        <Chevron />
      </button>
      {open && (
        <ul
          ref={list}
          id={`${id}-list`}
          role="listbox"
          tabIndex={-1}
          aria-label={label}
          aria-activedescendant={`${id}-${active}`}
          onKeyDown={onListKey}
          className="absolute z-20 mt-1 max-h-72 w-full overflow-auto rounded-md border border-line-strong bg-raised p-1 shadow-lg outline-none"
        >
          {options.map((o, i) => (
            <li
              key={o.value}
              id={`${id}-${i}`}
              role="option"
              aria-selected={o.value === value}
              onPointerEnter={() => setActive(i)}
              onClick={() => choose(i)}
              className={`flex cursor-pointer items-center justify-between rounded px-2.5 py-1.5 text-[13px] ${i === active ? 'bg-sunken text-ink' : 'text-ink'}`}
            >
              {o.label}
              {o.value === value && (
                <svg viewBox="0 0 24 24" className="size-4 text-accent" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M20 6 9 17l-5-5" />
                </svg>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
