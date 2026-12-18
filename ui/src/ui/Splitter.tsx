import { useRef } from 'react';

/**
 * Draggable vertical divider. Drag with the mouse, or focus it and use the arrow keys
 * (Shift for bigger steps, Home/End for the limits). Double-click resets.
 * `value` is in whatever unit the caller uses (pixels or a share); `fromPointer` turns a
 * pointer position into that unit, given the rectangle of the divider's parent.
 */
export function Splitter({
  value,
  min,
  max,
  step,
  reset,
  onChange,
  fromPointer,
  label,
}: {
  value: number;
  min: number;
  max: number;
  /** Arrow-key step (Shift: 5x). */
  step: number;
  reset: number;
  onChange: (v: number) => void;
  fromPointer: (clientX: number, parent: DOMRect) => number;
  label: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const clamp = (v: number) => Math.min(max, Math.max(min, v));
  const pct = (v: number) => Math.round(((v - min) / (max - min)) * 100);

  const drag = (clientX: number) => {
    const box = ref.current?.parentElement?.getBoundingClientRect();
    if (box && box.width > 0) onChange(clamp(fromPointer(clientX, box)));
  };

  return (
    <div
      ref={ref}
      role="separator"
      aria-orientation="vertical"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct(value)}
      tabIndex={0}
      title="Drag to resize (double-click to reset)"
      className="group flex min-h-0 cursor-col-resize touch-none items-center justify-center outline-none"
      onPointerDown={(e) => {
        e.preventDefault();
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) drag(e.clientX);
      }}
      onDoubleClick={() => onChange(reset)}
      onKeyDown={(e) => {
        const s = e.shiftKey ? step * 5 : step;
        const next =
          e.key === 'ArrowLeft' ? value - s : e.key === 'ArrowRight' ? value + s : e.key === 'Home' ? min : e.key === 'End' ? max : null;
        if (next !== null) {
          e.preventDefault();
          onChange(clamp(next));
        }
      }}
    >
      <div className="h-16 w-1 rounded-full bg-lab-line transition-colors group-hover:bg-lab-accent group-focus-visible:bg-lab-accent group-active:bg-lab-accent" />
    </div>
  );
}
