import { useRef } from 'react';

/**
 * Draggable divider between two side-by-side panes. Drag with the mouse, or focus it and use
 * the arrow keys (Home/End for the limits). Double-click resets to an even split.
 */
export function Splitter({
  value,
  onChange,
  min = 0.2,
  max = 0.8,
  label,
}: {
  /** Share of the width given to the left pane, 0..1. */
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  label: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const clamp = (v: number) => Math.min(max, Math.max(min, v));

  const fromPointer = (clientX: number) => {
    const box = ref.current?.parentElement?.getBoundingClientRect();
    if (box && box.width > 0) onChange(clamp((clientX - box.left) / box.width));
  };

  return (
    <div
      ref={ref}
      role="separator"
      aria-orientation="vertical"
      aria-label={label}
      aria-valuemin={Math.round(min * 100)}
      aria-valuemax={Math.round(max * 100)}
      aria-valuenow={Math.round(value * 100)}
      tabIndex={0}
      title="Drag to resize (double-click to reset)"
      className="group flex cursor-col-resize touch-none items-center justify-center outline-none"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        fromPointer(e.clientX);
      }}
      onPointerMove={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) fromPointer(e.clientX);
      }}
      onDoubleClick={() => onChange(0.5)}
      onKeyDown={(e) => {
        const step = e.shiftKey ? 0.1 : 0.02;
        const next =
          e.key === 'ArrowLeft' ? value - step : e.key === 'ArrowRight' ? value + step : e.key === 'Home' ? min : e.key === 'End' ? max : null;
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
