import { useEffect, useRef } from 'react';
import { WorldRenderer, type WorldDrawer } from '../render/worldRenderer';
import { World3D, type FollowMode, type Interaction, type WorldEvents } from '../render3d/World3D';

interface ViewProps {
  attach: (r: WorldDrawer | null) => void;
  interaction: Interaction;
  events: WorldEvents;
  selected: number | null;
  follow: FollowMode;
  /** 3D only: cut the world open at the nest to show it underground. */
  cutaway?: boolean;
  /** 3D only: the cutaway opened or closed by itself (following an ant underground). */
  onCutaway?: (on: boolean) => void;
  /** 3D only: spectator camera (fly freely, through soil). */
  spectate?: boolean;
  onSpectate?: (on: boolean) => void;
}

/** 3D view (WebGL): modelled ants, terrain, water and material. */
export function World3DView({ attach, interaction, events, selected, follow, cutaway = false, onCutaway, spectate = false, onSpectate }: ViewProps) {
  const boxRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const viewRef = useRef<World3D | null>(null);

  useEffect(() => {
    const view = new World3D(canvasRef.current!);
    viewRef.current = view;
    const box = boxRef.current!;
    const ro = new ResizeObserver(() => view.resize(box.clientWidth, box.clientHeight));
    ro.observe(box);
    view.resize(box.clientWidth, box.clientHeight);
    attach(view);
    return () => {
      ro.disconnect();
      attach(null);
      view.dispose();
      viewRef.current = null;
    };
  }, [attach]);

  useEffect(() => viewRef.current?.setInteraction(interaction), [interaction]);
  useEffect(() => viewRef.current?.setEvents(events), [events]);
  useEffect(() => viewRef.current?.setSelected(selected), [selected]);
  useEffect(() => viewRef.current?.setFollow(follow), [follow]);
  useEffect(() => viewRef.current?.setCutaway(cutaway), [cutaway]);
  useEffect(() => {
    if (viewRef.current) viewRef.current.onCutawayChange = onCutaway ?? null;
  }, [onCutaway]);
  useEffect(() => viewRef.current?.setSpectator(spectate), [spectate]);
  useEffect(() => {
    if (viewRef.current) viewRef.current.onSpectatorChange = onSpectate ?? null;
  }, [onSpectate]);

  return (
    <div ref={boxRef} className="absolute inset-0">
      <canvas
        ref={canvasRef}
        className={`block h-full w-full ${spectate ? 'cursor-crosshair' : interaction.mode === 'paint' ? 'cursor-crosshair' : 'cursor-grab'}`}
        role="img"
        aria-label="3D view of the colony"
      />
    </div>
  );
}

/** Flat top-down map (Canvas 2D): the whole colony at once. Click selects, drag paints. */
export function WorldMapView({ attach, onResize, interaction, events, selected, follow }: ViewProps & { onResize: () => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const viewRef = useRef<WorldRenderer | null>(null);
  const evRef = useRef(events);
  evRef.current = events;
  const modeRef = useRef(interaction);
  modeRef.current = interaction;

  useEffect(() => {
    const canvas = canvasRef.current!;
    const view = new WorldRenderer(canvas);
    viewRef.current = view;
    attach(view);
    const ro = new ResizeObserver(onResize);
    ro.observe(canvas);
    let painting = false, last = 0;
    const paint = (e: PointerEvent, force: boolean) => {
      const now = performance.now();
      if (!force && now - last < 90) return;
      const p = view.gridAt(e.clientX, e.clientY);
      if (p) { last = now; evRef.current.onPaint?.(p.x, p.y); }
    };
    const down = (e: PointerEvent) => {
      if (e.button !== 0) return;
      if (modeRef.current.mode === 'paint') { painting = true; canvas.setPointerCapture(e.pointerId); paint(e, true); }
      else {
        const p = view.gridAt(e.clientX, e.clientY);
        evRef.current.onSelectAnt?.(p ? view.nearestAnt(p.x, p.y, 2.5) : null);
      }
    };
    const move = (e: PointerEvent) => { if (painting) paint(e, false); };
    const up = (e: PointerEvent) => { if (painting) { painting = false; canvas.releasePointerCapture(e.pointerId); } };
    canvas.addEventListener('pointerdown', down);
    canvas.addEventListener('pointermove', move);
    canvas.addEventListener('pointerup', up);
    return () => {
      ro.disconnect();
      canvas.removeEventListener('pointerdown', down);
      canvas.removeEventListener('pointermove', move);
      canvas.removeEventListener('pointerup', up);
      attach(null);
    };
  }, [attach, onResize]);


  // Following: zoom in and keep the selected ant centred.
  useEffect(() => viewRef.current?.setFollow(follow !== 'off' ? selected : null), [follow, selected]);
  return (
    <canvas
      ref={canvasRef}
      className={`block h-full w-full ${interaction.mode === 'paint' ? 'cursor-crosshair' : 'cursor-pointer'}`}
      role="img"
      aria-label="Top-down map of the colony world"
    />
  );
}
