import { useEffect, useRef } from 'react';
import type { EngineInfo } from '../engine/engine';
import { AntBrain3D } from '../render3d/AntBrain3D';
import type { LiveFrame } from '../workers/protocol';

/** One ant's own brain as a connectome. Labels follow the camera; where they would overlap, only
 *  the first is shown, and pointing at a neuron always names it. */
export function AntBrainView({ attach, info }: { attach: (v: { draw(f: LiveFrame): void } | null) => void; info: EngineInfo | null }) {
  const boxRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelsRef = useRef<HTMLDivElement>(null);
  const sided = (kind: string, n: number) => Array.from({ length: n }, (_, k) => (k < n / 2 ? `${kind} L${k + 1}` : `${kind} R${k + 1 - n / 2}`));
  const names = info ? [...info.inputNames, ...sided('memory', info.memoryCount), ...sided('association', info.assocCount), ...info.outputNames] : [];

  const hiddenStart = info?.inputNames.length ?? 0, hiddenEnd = hiddenStart + (info ? info.memoryCount + info.assocCount : 0);

  useEffect(() => {
    const view = new AntBrain3D(canvasRef.current!);
    const box = boxRef.current!;
    const ro = new ResizeObserver(() => view.resize(box.clientWidth, box.clientHeight));
    ro.observe(box);
    view.resize(box.clientWidth, box.clientHeight);
    attach({ draw: (f) => f.antBrain && view.draw(f, f.antBrain) });
    let raf = 0;
    const widths: number[] = [];
    const place = () => {
      raf = requestAnimationFrame(place);
      const els = labelsRef.current?.children;
      if (!els) return;
      const n = els.length, hover = view.hover, taken: number[][] = [];
      const show = (i: number) => {
        const el = els[i] as HTMLElement, p = view.project(i);
        const w = (widths[i] ||= el.offsetWidth), y = p.y - 8;
        // To the right of its neuron, or to the left where it would leave the panel.
        const x = p.x + 8 + w > box.clientWidth - 4 ? p.x - 8 - w : p.x + 8;
        const free = i === hover || (hover === null && taken.every(([a, b, c]) => x > a + c || x + w < a || Math.abs(y - b) > 14));
        el.style.visibility = free ? 'visible' : 'hidden';
        if (!free) return;
        taken.push([x, y, w]);
        el.style.transform = `translate(${x}px, ${y}px)`;
      };
      // Actions first, then senses; hidden neurons have no meaning of their own, so only on pointing.
      for (let i = hiddenEnd; i < n; i++) show(i);
      for (let i = 0; i < hiddenStart; i++) show(i);
      for (let i = hiddenStart; i < hiddenEnd; i++) {
        if (i === hover) show(i);
        else (els[i] as HTMLElement).style.visibility = 'hidden';
      }
    };
    place();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      attach(null);
      view.dispose();
    };
  }, [attach, hiddenStart, hiddenEnd]);

  return (
    <div ref={boxRef} className="absolute inset-0">
      <canvas ref={canvasRef} className="block h-full w-full cursor-grab" role="img" aria-label="This ant's own neurons and connections" />
      <div ref={labelsRef} className="pointer-events-none absolute inset-0 overflow-hidden text-[11px] text-muted" aria-hidden="true">
        {names.map((n, i) => (
          <span
            key={i}
            className={`invisible absolute top-0 left-0 whitespace-nowrap ${i >= hiddenEnd ? 'text-data-action' : ''}`}
            style={{ textShadow: '0 0 3px #0e0d0c, 0 0 3px #0e0d0c' }}
          >
            {n}
          </span>
        ))}
      </div>
    </div>
  );
}
