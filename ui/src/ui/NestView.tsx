import { useEffect, useRef } from 'react';
import type { UndergroundFrame } from '../engine/engine';
import { NestRenderer } from '../render/nestRenderer';

/** The nest underground, as a vertical cross-section of the soil. Hover a worker to see what it is doing. */
export function NestView({ attach }: { attach: (n: { draw(f: UndergroundFrame): void } | null) => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const view = new NestRenderer(canvas);
    attach(view);
    const ro = new ResizeObserver(() => view.resize());
    ro.observe(canvas);
    let drag: { x: number; y: number } | null = null;
    const down = (e: PointerEvent) => {
      if (e.button !== 0) return;
      drag = { x: e.clientX, y: e.clientY };
      canvas.setPointerCapture(e.pointerId);
    };
    const move = (e: PointerEvent) => {
      if (drag) {
        view.panBy(e.clientX - drag.x, e.clientY - drag.y);
        drag = { x: e.clientX, y: e.clientY };
      } else view.setHover(e.clientX, e.clientY);
    };
    const up = () => (drag = null);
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
    };
  }, [attach]);

  return <canvas ref={canvasRef} className="absolute inset-0 block h-full w-full cursor-grab active:cursor-grabbing" role="img" aria-label="Cross-section of the nest underground" />;
}
