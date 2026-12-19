import { useEffect, useRef } from 'react';
import type { UndergroundFrame } from '../engine/engine';
import { NestRenderer } from '../render/nestRenderer';

/** The nest underground, as a vertical cross-section of the soil. Hover an ant to see what it is
 *  doing; click it to select it (and follow it, if following is on). */
export function NestView({
  attach, selected, follow, onSelectAnt,
}: {
  attach: (n: { draw(f: UndergroundFrame): void } | null) => void;
  selected: number | null;
  follow: boolean;
  onSelectAnt: (id: number | null) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const viewRef = useRef<NestRenderer | null>(null);
  const selectRef = useRef(onSelectAnt);
  selectRef.current = onSelectAnt;
  useEffect(() => viewRef.current?.setSelected(selected, follow), [selected, follow]);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const view = new NestRenderer(canvas);
    viewRef.current = view;
    attach(view);
    const ro = new ResizeObserver(() => view.resize());
    ro.observe(canvas);
    let drag: { x: number; y: number } | null = null;
    let travelled = 0;
    const down = (e: PointerEvent) => {
      if (e.button !== 0) return;
      drag = { x: e.clientX, y: e.clientY };
      travelled = 0;
      view.setHover(e.clientX, e.clientY);
      canvas.setPointerCapture(e.pointerId);
    };
    const move = (e: PointerEvent) => {
      if (drag) {
        travelled += Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y);
        view.panBy(e.clientX - drag.x, e.clientY - drag.y);
        drag = { x: e.clientX, y: e.clientY };
      } else view.setHover(e.clientX, e.clientY);
    };
    const up = () => {
      // A click (not a drag) selects the ant under the pointer.
      if (drag && travelled < 4) {
        const id = view.hovered();
        if (id !== null) selectRef.current(id);
      }
      drag = null;
    };
    const leave = () => view.setHover(null, null);
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      view.zoomAt(e.clientX, e.clientY, e.deltaY < 0 ? 1.15 : 1 / 1.15);
    };
    const reset = () => view.resetView();
    canvas.addEventListener('pointerdown', down);
    canvas.addEventListener('pointermove', move);
    canvas.addEventListener('pointerup', up);
    canvas.addEventListener('pointerleave', leave);
    canvas.addEventListener('wheel', wheel, { passive: false });
    canvas.addEventListener('dblclick', reset);
    return () => {
      ro.disconnect();
      canvas.removeEventListener('pointerdown', down);
      canvas.removeEventListener('pointermove', move);
      canvas.removeEventListener('pointerup', up);
      canvas.removeEventListener('pointerleave', leave);
      canvas.removeEventListener('wheel', wheel);
      canvas.removeEventListener('dblclick', reset);
      attach(null);
      view.dispose();
      viewRef.current = null;
    };
  }, [attach]);

  return <canvas ref={canvasRef} className="absolute inset-0 block h-full w-full cursor-grab active:cursor-grabbing" role="img" aria-label="Cross-section of the nest underground" />;
}
