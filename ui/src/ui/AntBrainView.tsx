import { useEffect, useRef } from 'react';
import type { EngineInfo } from '../engine/engine';
import { AntBrain3D } from '../render3d/AntBrain3D';
import type { LiveFrame } from '../workers/protocol';

/** One ant's own network in 3D, with neuron labels that follow the camera. */
export function AntBrainView({ attach, info }: { attach: (v: { draw(f: LiveFrame): void } | null) => void; info: EngineInfo | null }) {
  const boxRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelsRef = useRef<HTMLDivElement>(null);
  const names = info ? [...info.inputNames, ...Array.from({ length: info.hiddenCount }, (_, k) => (k < info.hiddenCount / 2 ? `L${k + 1}` : `R${k + 1 - info.hiddenCount / 2}`)), ...info.outputNames] : [];

  useEffect(() => {
    const view = new AntBrain3D(canvasRef.current!);
    const box = boxRef.current!;
    const ro = new ResizeObserver(() => view.resize(box.clientWidth, box.clientHeight));
    ro.observe(box);
    view.resize(box.clientWidth, box.clientHeight);
    attach({ draw: (f) => f.antBrain && view.draw(f, f.antBrain) });
    let raf = 0;
    const place = () => {
      raf = requestAnimationFrame(place);
      const els = labelsRef.current?.children;
      if (!els) return;
      for (let i = 0; i < els.length; i++) {
        const p = view.project(i);
        (els[i] as HTMLElement).style.transform = `translate(${p.x}px, ${p.y}px)`;
      }
    };
    place();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      attach(null);
      view.dispose();
    };
  }, [attach]);

  const nI = info?.inputNames.length ?? 0, nH = info?.hiddenCount ?? 0;
  return (
    <div ref={boxRef} className="absolute inset-0">
      <canvas ref={canvasRef} className="block h-full w-full cursor-grab" role="img" aria-label="This ant's own neural network" />
      <div ref={labelsRef} className="pointer-events-none absolute inset-0 overflow-hidden text-[11px] text-muted" aria-hidden="true">
        {names.map((n, i) => (
          <span
            key={i}
            className={`absolute top-0 left-0 whitespace-nowrap ${i < nI ? '-translate-x-full pr-3' : i < nI + nH ? 'pl-2.5' : 'pl-3'}`}
            style={{ marginTop: '-0.6em' }}
          >
            {n}
          </span>
        ))}
      </div>
    </div>
  );
}
