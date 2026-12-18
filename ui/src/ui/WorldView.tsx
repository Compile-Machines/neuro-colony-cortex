import { useEffect, useRef } from 'react';
import { WorldRenderer, type WorldDrawer } from '../render/worldRenderer';
import { World3D } from '../render3d/World3D';

/** Flat top-down map (Canvas 2D): good for seeing the whole colony at once. */
export function WorldMapView({ attach, onResize }: { attach: (r: WorldDrawer | null) => void; onResize: () => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = canvasRef.current!;
    attach(new WorldRenderer(canvas));
    const ro = new ResizeObserver(onResize);
    ro.observe(canvas);
    return () => {
      ro.disconnect();
      attach(null);
    };
  }, [attach, onResize]);
  return (
    <canvas ref={canvasRef} className="block h-full w-full" role="img" aria-label="Top-down map of the colony world" />
  );
}

/** 3D view (WebGL): modelled ants, terrain, water and material. Drag to orbit, scroll to zoom, right-drag to pan. */
export function World3DView({ attach }: { attach: (r: WorldDrawer | null) => void }) {
  const boxRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const view = new World3D(canvasRef.current!);
    const box = boxRef.current!;
    const ro = new ResizeObserver(() => view.resize(box.clientWidth, box.clientHeight));
    ro.observe(box);
    view.resize(box.clientWidth, box.clientHeight);
    attach(view);
    return () => {
      ro.disconnect();
      attach(null);
      view.dispose();
    };
  }, [attach]);
  return (
    <div ref={boxRef} className="absolute inset-0">
      <canvas
        ref={canvasRef}
        className="block h-full w-full"
        role="img"
        aria-label="3D view of the colony: drag to orbit, scroll to zoom, right-drag to pan"
      />
    </div>
  );
}
