import { Carry, MAX_SOIL_STACK, Material } from '../engine/constants';
import type { LiveFrame, StaticFrame } from '../workers/protocol';

export const JOB_COLORS = ['#f2ece0', '#e3b25b', '#e07a6a', '#8d867c'] as const;

/** Anything that can draw the world (2D map or 3D view). */
export interface WorldDrawer {
  setStatic(s: StaticFrame): void;
  draw(f: LiveFrame, layers: Layers): void;
}

export interface Layers {
  /** 3D only: coloured ring under each ant showing its job. */
  jobRings: boolean;
  pheromone: boolean;
  scent: boolean;
  water: boolean;
}

/**
 * Draws the world with Canvas 2D. The grid is painted pixel-per-cell into an
 * ImageData, scaled up without smoothing, then ants are drawn on top.
 */
/** Alive and above ground (ants down in the nest are drawn in the nest views). */
export function onSurface(f: LiveFrame, a: number): boolean {
  return f.antAlive[a] !== 0 && !f.underground?.below[a];
}

export class WorldRenderer implements WorldDrawer {
  private ctx: CanvasRenderingContext2D;
  private grid = document.createElement('canvas');
  private gctx: CanvasRenderingContext2D;
  private base: Uint8ClampedArray | null = null;
  private image: ImageData | null = null;
  private stat: StaticFrame | null = null;
  private view = { ox: 0, oy: 0, scale: 1, dpr: 1 };
  /** Ant the map follows (zoomed in, centred on it), or null for the whole map. */
  private followAnt: number | null = null;

  setFollow(ant: number | null): void {
    this.followAnt = ant;
    if (this.lastFrame && this.layers) this.draw(this.lastFrame, this.layers);
  }

  constructor(private canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext('2d')!;
    this.gctx = this.grid.getContext('2d')!;
  }

  setStatic(s: StaticFrame): void {
    this.stat = s;
    this.grid.width = s.width;
    this.grid.height = s.height;
    this.image = this.gctx.createImageData(s.width, s.height);
    const base = new Uint8ClampedArray(s.width * s.height * 4);
    let lo = Infinity, hi = -Infinity;
    for (const e of s.elevation) { if (e < lo) lo = e; if (e > hi) hi = e; }
    const span = hi - lo || 1;
    for (let i = 0; i < s.width * s.height; i++) {
      const t = (s.elevation[i] - lo) / span;
      let r = 46 + t * 56, g = 38 + t * 44, b = 30 + t * 30;
      if (s.wall[i]) { r = 92; g = 98; b = 110; }
      else if (s.nest[i]) { r = r * 0.4 + 150 * 0.6; g = g * 0.4 + 96 * 0.6; b = b * 0.4 + 200 * 0.6; }
      base[i * 4] = r; base[i * 4 + 1] = g; base[i * 4 + 2] = b; base[i * 4 + 3] = 255;
    }
    this.base = base;
  }

  private lastFrame: LiveFrame | null = null;
  private layers: Layers | null = null;

  /** Closest living ant to a grid position, within maxDist cells. */
  nearestAnt(x: number, y: number, maxDist: number): number | null {
    const f = this.lastFrame;
    if (!f) return null;
    let best: number | null = null, bd = maxDist * maxDist;
    for (let a = 0; a < f.antX.length; a++) {
      if (!onSurface(f, a)) continue;
      const d = (f.antX[a] - x) ** 2 + (f.antY[a] - y) ** 2;
      if (d < bd) { bd = d; best = a; }
    }
    return best;
  }

  /** Grid position under a screen point, or null outside the map. */
  gridAt(clientX: number, clientY: number): { x: number; y: number } | null {
    const s = this.stat;
    if (!s) return null;
    const r = this.canvas.getBoundingClientRect();
    const { ox, oy, scale, dpr } = this.view;
    const x = ((clientX - r.left) * dpr - ox) / scale, y = ((clientY - r.top) * dpr - oy) / scale;
    return x >= 0 && y >= 0 && x < s.width && y < s.height ? { x, y } : null;
  }

  draw(f: LiveFrame, layers: Layers): void {
    const s = this.stat, img = this.image, base = this.base;
    this.lastFrame = f;
    this.layers = layers;
    if (!s || !img || !base) return;
    const px = img.data;
    px.set(base);
    const n = s.width * s.height;
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      let r = px[o], g = px[o + 1], b = px[o + 2];
      if (layers.scent && f.scent[i] > 0.01) {
        const a = Math.min(0.5, f.scent[i] * 0.4);
        r += (230 - r) * a; g += (140 - g) * a; b += (60 - b) * a;
      }
      if (layers.pheromone && f.pheromone[i] > 0.01) {
        const a = Math.min(0.85, f.pheromone[i] / 6);
        r += (70 - r) * a; g += (230 - g) * a; b += (130 - b) * a;
      }
      const mc = f.materialCount[i];
      if (mc) {
        const k = 0.65 + 0.35 * (mc / 3);
        if (f.materialType[i] === Material.Twig) { r = 196 * k; g = 140 * k; b = 72 * k; }
        else if (f.materialType[i] === Material.Soil) {
          // Soil brought up from the nest: darker for a pellet or two, lighter as the pile grows.
          const q = 0.62 + 0.38 * (mc / MAX_SOIL_STACK);
          r = 150 * q; g = 104 * q; b = 66 * q;
        }
        else { r = 190 * k; g = 196 * k; b = 206 * k; }
      }
      if (f.food[i]) { r = 250; g = 214; b = 70; }
      if (layers.water && f.water[i] > 0.004) {
        const a = Math.min(0.92, 0.3 + f.water[i] * 1.6);
        r += (30 - r) * a; g += (110 - g) * a; b += (235 - b) * a;
      }
      px[o] = r; px[o + 1] = g; px[o + 2] = b;
    }
    this.gctx.putImageData(img, 0, 0);

    const c = this.canvas, ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const cssW = c.clientWidth, cssH = c.clientHeight;
    if (c.width !== Math.round(cssW * dpr) || c.height !== Math.round(cssH * dpr)) {
      c.width = Math.round(cssW * dpr);
      c.height = Math.round(cssH * dpr);
    }
    let scale = Math.min(c.width / s.width, c.height / s.height);
    let ox = (c.width - s.width * scale) / 2, oy = (c.height - s.height * scale) / 2;
    const fa = this.followAnt;
    if (fa !== null && fa < f.antX.length && f.antAlive[fa]) {
      scale *= 4;
      ox = c.width / 2 - f.antX[fa] * scale;
      oy = c.height / 2 - f.antY[fa] * scale;
    }
    this.view = { ox, oy, scale, dpr };
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#0e0d0c';
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.grid, ox, oy, s.width * scale, s.height * scale);

    // Ants: a dot coloured by job, a short line showing heading, a dot of what they carry.
    const r = Math.max(1.2, scale * 0.32);
    ctx.lineWidth = Math.max(1, scale * 0.15);
    for (let job = 0; job < 4; job++) {
      ctx.fillStyle = JOB_COLORS[job];
      ctx.strokeStyle = JOB_COLORS[job];
      ctx.beginPath();
      for (let a = 0; a < f.antX.length; a++) {
        if (!onSurface(f, a) || f.antJob[a] !== job) continue;
        const x = ox + f.antX[a] * scale, y = oy + f.antY[a] * scale;
        ctx.moveTo(x + r, y);
        ctx.arc(x, y, r, 0, Math.PI * 2);
      }
      ctx.fill();
      ctx.beginPath();
      for (let a = 0; a < f.antX.length; a++) {
        if (!onSurface(f, a) || f.antJob[a] !== job) continue;
        const x = ox + f.antX[a] * scale, y = oy + f.antY[a] * scale, h = f.antHeading[a];
        ctx.moveTo(x, y);
        ctx.lineTo(x + Math.cos(h) * r * 2.4, y + Math.sin(h) * r * 2.4);
      }
      ctx.stroke();
    }
    for (let a = 0; a < f.antX.length; a++) {
      if (!onSurface(f, a) || f.antCarry[a] === Carry.None) continue;
      const h = f.antHeading[a];
      const x = ox + (f.antX[a] + Math.cos(h) * 0.6) * scale, y = oy + (f.antY[a] + Math.sin(h) * 0.6) * scale;
      const ca = f.antCarry[a];
      ctx.fillStyle = ca === Carry.Food ? '#fde047' : ca === Carry.Twig ? '#d6a15c' : ca === Carry.Soil ? '#9a6b45' : '#d8d2c6';
      ctx.fillRect(x - r * 0.6, y - r * 0.6, r * 1.2, r * 1.2);
    }
    if (fa !== null && fa < f.antX.length && f.antAlive[fa]) {
      // Ring around the ant being followed.
      ctx.strokeStyle = '#ffd98a';
      ctx.lineWidth = Math.max(1.5, r * 0.5);
      ctx.beginPath();
      ctx.arc(ox + f.antX[fa] * scale, oy + f.antY[fa] * scale, r * 3.2, 0, Math.PI * 2);
      ctx.stroke();
      ctx.lineWidth = 1;
    }
  }
}
