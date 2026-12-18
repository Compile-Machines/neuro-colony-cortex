import { useEffect, useRef, type RefObject } from 'react';
import { WorldRenderer } from '../render/worldRenderer';

export function WorldView({
  rendererRef,
  onResize,
}: {
  rendererRef: RefObject<WorldRenderer | null>;
  onResize: () => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current!;
    if (!rendererRef.current) rendererRef.current = new WorldRenderer(canvas);
    const ro = new ResizeObserver(onResize);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [rendererRef, onResize]);

  return (
    <canvas
      ref={canvasRef}
      className="block h-full w-full"
      role="img"
      aria-label="Colony world: terrain, water, pheromone trails, food, material and ants"
    />
  );
}
