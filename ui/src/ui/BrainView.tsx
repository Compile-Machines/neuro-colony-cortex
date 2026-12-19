import { useEffect, useRef } from 'react';
import { Brain3D, type BrainEvents } from '../render3d/Brain3D';
import type { LiveFrame } from '../workers/protocol';

export function BrainView({
  attachBrain, events, selected,
}: { attachBrain: (b: { draw(f: LiveFrame): void } | null) => void; events: BrainEvents; selected: number | null }) {
  const boxRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelRef = useRef<HTMLSpanElement>(null);
  const viewRef = useRef<Brain3D | null>(null);

  useEffect(() => {
    const view = new Brain3D(canvasRef.current!);
    viewRef.current = view;
    const box = boxRef.current!;
    const ro = new ResizeObserver(() => view.resize(box.clientWidth, box.clientHeight));
    ro.observe(box);
    view.resize(box.clientWidth, box.clientHeight);
    attachBrain(view);
    let raf = 0;
    const place = () => {
      raf = requestAnimationFrame(place);
      const el = labelRef.current, p = view.selectedAt();
      if (!el) return;
      el.style.visibility = p ? 'visible' : 'hidden';
      if (p) el.style.transform = `translate(${p.x + 16}px, ${p.y - 8}px)`;
    };
    place();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      attachBrain(null);
      view.dispose();
      viewRef.current = null;
    };
  }, [attachBrain]);

  useEffect(() => viewRef.current?.setEvents(events), [events]);
  useEffect(() => {
    if (selected === null) viewRef.current?.resetView();
    viewRef.current?.setSelected(selected);
  }, [selected]);

  return (
    <div ref={boxRef} className="absolute inset-0 overflow-hidden">
      <canvas ref={canvasRef} className="block h-full w-full cursor-grab" role="img" aria-label="3D colony brain: every point is a real neuron" />
      <span ref={labelRef} className="pointer-events-none invisible absolute top-0 left-0 text-xs font-medium whitespace-nowrap text-[#9fcfff]">Ant {selected}</span>
    </div>
  );
}
