import { UG_ROCK, UgEvent, type UndergroundFrame } from '../engine/engine';

/** Activity colours, indexed like underground::activity (digging, hauling, dumping, following, exploring, resting, nursing). */
export const ACTIVITY_COLORS = ['#e3b25b', '#d8c3a0', '#9ec28a', '#c99ab5', '#8d867c', '#5b5650', '#e58f7b'] as const;
/** What an ant holds in its jaws down here, indexed by antCarry (nothing, soil, food). */
export const LOAD_COLORS = ['', '#8a6443', '#e8c14a'] as const;

const SKY_TOP = [24, 22, 20];
const SKY_LOW = [44, 38, 32];
/** Soil by hardness (pellets per cell): topsoil, subsoil, clay. */
const SOIL = [
  [0, 0, 0],
  [112, 80, 54],
  [92, 64, 43],
  [74, 51, 35],
];
const ROCK = [104, 99, 92];
const TUNNEL = [26, 19, 14];
const SPOIL = [140, 104, 72];
/** Brood by stage: egg (pearly), larva (cream), pupa (tan cocoon). */
export const BROOD_COLORS = ['#efe9dc', '#e6d7b3', '#c9a676'] as const;
const QUEEN_HALO = 'rgba(217, 168, 91, 0.22)';

/** Stable per-cell texture noise in -1..1. */
function grain(i: number): number {
  let h = Math.imul(i ^ 0x5bd1e995, 0x27d4eb2d);
  h ^= h >>> 15;
  return ((h & 0xffff) / 0xffff) * 2 - 1;
}

/**
 * Canvas 2D drawing of the nest cross-section. Every pixel comes from the engine's state:
 * soil left in each cell, loose pellets, pheromone, the mound, and each worker's position,
 * heading, load and current activity.
 */
export class NestRenderer {
  private ctx: CanvasRenderingContext2D;
  private img: ImageData | null = null;
  private cellCanvas = document.createElement('canvas');
  private frame: UndergroundFrame | null = null;
  private view = { ox: 0, oy: 0, s: 1, dpr: 1 };
  /** Zoom (1 = whole slice fits) and the slice point at the view centre, in cells. */
  /** Opens zoomed in on the nest itself; double-click returns here. */
  private static readonly HOME_ZOOM = 1.8;
  private zoom = NestRenderer.HOME_ZOOM;
  private center: { x: number; y: number } | null = null;
  private hover: number | null = null;
  private selectedId: number | null = null;
  private followSel = false;
  /** Recent digs and dumps, flashed briefly where they happened. */
  private flashes: { x: number; y: number; kind: number; at: number }[] = [];
  private raf = 0;

  constructor(private canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext('2d')!;
  }

  draw(f: UndergroundFrame): void {
    this.frame = f;
    const now = performance.now();
    for (const e of f.events) {
      if (e.kind === UgEvent.Dug || e.kind === UgEvent.CarriedUp) this.flashes.push({ x: e.x, y: e.y + f.ground, kind: e.kind, at: now });
    }
    if (this.flashes.length > 300) this.flashes.splice(0, this.flashes.length - 300);
    this.paintCells(f);
    this.schedule();
  }

  /** Ant under the pointer (or null), for the tooltip. */
  setHover(clientX: number | null, clientY: number | null): void {
    const f = this.frame;
    this.hover = null;
    if (f && clientX !== null && clientY !== null) {
      const r = this.canvas.getBoundingClientRect();
      const { ox, oy, s, dpr } = this.view;
      const gx = ((clientX - r.left) * dpr - ox) / s, gy = ((clientY - r.top) * dpr - oy) / s;
      let best = 2.2 * 2.2;
      for (let a = 0; a < f.workers; a++) {
        const d = (f.antX[a] - gx) ** 2 + (f.antY[a] - gy) ** 2;
        if (d < best) {
          best = d;
          this.hover = a;
        }
      }
    }
    this.schedule();
  }

  /** Colony id of the ant under the pointer, or null. */
  hovered(): number | null {
    const f = this.frame;
    return f && this.hover !== null && this.hover < f.workers ? f.antIds[this.hover] : null;
  }

  /** The selected colony ant (ringed), and whether the view keeps it centred while it is down here. */
  setSelected(id: number | null, follow: boolean): void {
    this.selectedId = id;
    this.followSel = follow;
    this.schedule();
  }

  resize(): void {
    this.schedule();
  }

  /** Zoom by `factor` around a screen point. */
  zoomAt(clientX: number, clientY: number, factor: number): void {
    const f = this.frame;
    if (!f) return;
    const r = this.canvas.getBoundingClientRect();
    const { ox, oy, s, dpr } = this.view;
    const gx = ((clientX - r.left) * dpr - ox) / s, gy = ((clientY - r.top) * dpr - oy) / s;
    const c = this.center ?? { x: f.entranceX, y: f.ground + 14 };
    const z = Math.min(8, Math.max(0.9, this.zoom * factor));
    const k = this.zoom / z;
    // Keep the grid point under the pointer where it is.
    this.center = { x: gx + (c.x - gx) * k, y: gy + (c.y - gy) * k };
    this.zoom = z;
    this.schedule();
  }

  /** Pan by a screen-pixel delta. */
  panBy(dx: number, dy: number): void {
    const f = this.frame;
    if (!f) return;
    const { s, dpr } = this.view;
    const c = this.center ?? { x: f.entranceX, y: f.ground + 14 };
    this.center = { x: c.x - (dx * dpr) / s, y: c.y - (dy * dpr) / s };
    this.schedule();
  }

  resetView(): void {
    this.zoom = NestRenderer.HOME_ZOOM;
    this.center = null;
    this.schedule();
  }

  dispose(): void {
    cancelAnimationFrame(this.raf);
  }

  private schedule(): void {
    if (!this.raf) {
      this.raf = requestAnimationFrame(() => {
        this.raf = 0;
        this.render();
        // Keep animating while flashes fade.
        if (this.flashes.length && performance.now() - this.flashes[this.flashes.length - 1].at < 700) this.schedule();
      });
    }
  }

  /** SUB x SUB texture pixels per cell, so soil has grain and tunnel edges stay sharp. */
  private paintCells(f: UndergroundFrame): void {
    const { width: W, height: H, ground } = f;
    if (f.grid.length !== W * H) return;
    const SUB = 4, TW = W * SUB;
    if (!this.img || this.img.width !== TW || this.img.height !== H * SUB) {
      this.cellCanvas.width = TW;
      this.cellCanvas.height = H * SUB;
      this.img = new ImageData(TW, H * SUB);
    }
    const px = this.img.data;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        let c: number[];
        if (y < ground) {
          // Sky outside, with the spoil mound (3 pellets per cell of height) on the ground line.
          const t = y / ground;
          const sky = SKY_TOP.map((v, k) => v + (SKY_LOW[k] - v) * t);
          c = f.mound[x] / 3 >= ground - y ? SPOIL : sky;
        } else {
          const s = f.grid[i];
          if (s === 0) {
            c = [...TUNNEL];
            const p = f.pheromone[i], a = Math.min(0.55, p / (p + 3));
            c = c.map((v, k) => v + ([170, 120, 50][k] - v) * a);
            if (f.loose[i]) c = c.map((v, k) => v + (SPOIL[k] - v) * Math.min(0.8, f.loose[i] * 0.22));
          } else c = s === UG_ROCK ? ROCK : SOIL[Math.min(3, s)];
        }
        const solid = y >= ground && f.grid[i] !== 0;
        const amp = y < ground ? 0 : solid ? (f.grid[i] === UG_ROCK ? 12 : 9) : 4;
        for (let sy = 0; sy < SUB; sy++) {
          for (let sx = 0; sx < SUB; sx++) {
            const ti = (y * SUB + sy) * TW + x * SUB + sx, o = ti * 4;
            const g = amp ? grain(ti) * amp + grain(i * 7) * amp * 0.5 : 0;
            px[o] = c[0] + g;
            px[o + 1] = c[1] + g;
            px[o + 2] = c[2] + g;
            px[o + 3] = 255;
          }
        }
      }
    }
    this.cellCanvas.getContext('2d')!.putImageData(this.img, 0, 0);
  }

  private render(): void {
    const f = this.frame, c = this.canvas, ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.max(1, Math.round(c.clientWidth * dpr)), ch = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== cw || c.height !== ch) {
      c.width = cw;
      c.height = ch;
    }
    ctx.fillStyle = '#0e0d0c';
    ctx.fillRect(0, 0, cw, ch);
    if (!f) return;
    const sel = this.selectedId === null ? -1 : f.antIds.indexOf(this.selectedId);
    if (this.followSel && sel >= 0) {
      // Following: keep the ant in the middle, zoomed in close enough to see what it does.
      this.center = { x: f.antX[sel], y: f.antY[sel] };
      this.zoom = Math.max(this.zoom, 3);
    }
    const s = Math.min(cw / f.width, ch / f.height) * this.zoom;
    // Default view: centred on the entrance, the surface at the top.
    const c0 = this.center ?? { x: f.entranceX, y: f.ground + 14 };
    // Keep the slice on screen when zoomed in.
    const hw = cw / 2 / s, hh = ch / 2 / s;
    const cx = f.width * s <= cw ? f.width / 2 : Math.min(f.width - hw, Math.max(hw, c0.x));
    const cy = f.height * s <= ch ? f.height / 2 : Math.min(f.height - hh, Math.max(hh, c0.y));
    if (this.center) this.center = { x: cx, y: cy };
    const ox = cw / 2 - cx * s, oy = ch / 2 - cy * s;
    this.view = { ox, oy, s, dpr };

    ctx.imageSmoothingEnabled = s < 4;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(this.cellCanvas, ox, oy, f.width * s, f.height * s);

    // Ground line.
    ctx.strokeStyle = 'rgba(236, 231, 223, 0.18)';
    ctx.lineWidth = Math.max(1, dpr);
    ctx.beginPath();
    ctx.moveTo(ox, oy + f.ground * s);
    ctx.lineTo(ox + f.width * s, oy + f.ground * s);
    ctx.stroke();

    // Flashes where soil was just dug (amber) or dumped (sage).
    const now = performance.now();
    this.flashes = this.flashes.filter((e) => now - e.at < 700);
    for (const e of this.flashes) {
      const k = 1 - (now - e.at) / 700;
      ctx.fillStyle = e.kind === UgEvent.Dug ? `rgba(227, 178, 91, ${0.55 * k})` : `rgba(158, 194, 138, ${0.55 * k})`;
      ctx.beginPath();
      ctx.arc(ox + (e.x + 0.5) * s, oy + (e.y + 0.5) * s, s * (0.6 + (1 - k) * 0.9), 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = LOAD_COLORS[2];
    for (let i = 0; i + 2 < f.food.length; i += 3) {
      ctx.beginPath();
      ctx.arc(ox + (f.food[i] + 0.5) * s, oy + (f.food[i + 1] + f.ground + 0.7) * s, Math.max(1.5, s * 0.22), 0, Math.PI * 2);
      ctx.fill();
    }
    this.drawQueen(f, ox, oy, s, dpr);
    for (let a = 0; a < f.workers; a++) this.drawAnt(f, a, ox, oy, s);
    if (sel >= 0) {
      ctx.strokeStyle = '#ffd98a';
      ctx.lineWidth = 2 * dpr;
      ctx.beginPath();
      ctx.arc(ox + f.antX[sel] * s, oy + f.antY[sel] * s, s * 1.6, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Tooltip for the worker under the pointer.
    const hv = this.hover;
    if (hv !== null && hv < f.workers) {
      const x = ox + f.antX[hv] * s, y = oy + f.antY[hv] * s;
      ctx.strokeStyle = '#ece7df';
      ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath();
      ctx.arc(x, y, s * 1.3, 0, Math.PI * 2);
      ctx.stroke();
      const depth = Math.max(0, Math.floor(f.antY[hv]) - f.ground);
      const text = `Ant ${f.antIds[hv]}: ${f.activityNames[f.antActivity[hv]]}, depth ${depth}. Click to select`;
      ctx.font = `${12 * dpr}px Inter, "Segoe UI", system-ui, sans-serif`;
      const w = ctx.measureText(text).width + 16 * dpr, hgt = 24 * dpr;
      const tx = Math.min(cw - w - 4, Math.max(4, x - w / 2)), ty = y - s * 1.6 - hgt < 4 ? y + s * 1.6 : y - s * 1.6 - hgt;
      ctx.fillStyle = 'rgba(26, 25, 23, 0.94)';
      ctx.beginPath();
      ctx.roundRect(tx, ty, w, hgt, 5 * dpr);
      ctx.fill();
      ctx.fillStyle = '#ece7df';
      ctx.fillText(text, tx + 8 * dpr, ty + 16 * dpr);
    }
  }

  /** The queen (large, long abdomen) and her brood: eggs, larvae and pupae, from the engine. */
  private drawQueen(f: UndergroundFrame, ox: number, oy: number, s: number, dpr: number): void {
    const q = f.queen;
    if (!q) return;
    const ctx = this.ctx;
    const b = q.brood;
    for (let i = 0; i + 3 < b.length; i += 4) {
      const x = ox + b[i] * s, y = oy + (b[i + 1] + f.ground) * s, st = b[i + 3];
      const r = Math.max(1.5, s * (st === 0 ? 0.16 : st === 1 ? 0.26 : 0.3));
      ctx.fillStyle = BROOD_COLORS[st] ?? BROOD_COLORS[0];
      ctx.beginPath();
      ctx.ellipse(x, y, r * (st === 2 ? 1.5 : 1.25), r, 0.3, 0, Math.PI * 2);
      ctx.fill();
      if (st === 1) {
        // Larva segments.
        ctx.strokeStyle = 'rgba(120, 100, 70, 0.6)';
        ctx.lineWidth = Math.max(0.6, r * 0.18);
        ctx.beginPath();
        ctx.moveTo(x - r * 0.3, y - r * 0.85);
        ctx.lineTo(x - r * 0.3, y + r * 0.85);
        ctx.moveTo(x + r * 0.35, y - r * 0.8);
        ctx.lineTo(x + r * 0.35, y + r * 0.8);
        ctx.stroke();
      }
    }
    // The queen: about twice a worker's length, wings long gone, a big abdomen for laying.
    const x = ox + q.pos[0] * s, y = oy + (q.pos[1] + f.ground) * s;
    const L = Math.max(16, s * 3.2);
    ctx.fillStyle = QUEEN_HALO;
    ctx.beginPath();
    ctx.arc(x, y, L * 0.7, 0, Math.PI * 2);
    ctx.fill();
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(Math.cos(q.heading) >= 0 ? 0 : Math.PI);
    ctx.strokeStyle = '#2a1a12';
    ctx.lineWidth = Math.max(1, L * 0.05);
    ctx.beginPath();
    for (const lx of [-0.02, 0.1, 0.2]) {
      for (const sgn of [-1, 1]) {
        ctx.moveTo(lx * L, 0);
        ctx.lineTo((lx - 0.1) * L, sgn * 0.3 * L);
      }
    }
    ctx.stroke();
    ctx.fillStyle = '#5e2c17';
    ctx.beginPath();
    ctx.ellipse(-0.25 * L, 0, 0.3 * L, 0.17 * L, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(0.1 * L, 0, 0.13 * L, 0.09 * L, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(0.3 * L, 0, 0.08 * L, 0.075 * L, 0, 0, Math.PI * 2);
    ctx.fill();
    // Abdomen bands.
    ctx.strokeStyle = 'rgba(217, 168, 91, 0.45)';
    ctx.lineWidth = Math.max(0.8, L * 0.025);
    ctx.beginPath();
    for (const bx of [-0.38, -0.25, -0.12]) {
      ctx.moveTo(bx * L, -0.15 * L);
      ctx.lineTo(bx * L, 0.15 * L);
    }
    ctx.stroke();
    ctx.restore();
    if (s >= 5) {
      ctx.font = `${11 * dpr}px Inter, "Segoe UI", system-ui, sans-serif`;
      ctx.fillStyle = 'rgba(236, 231, 223, 0.8)';
      ctx.textAlign = 'center';
      ctx.fillText('Queen', x, y + L * 0.55 + 12 * dpr);
      ctx.textAlign = 'start';
    }
  }

  /** A small ant seen from the side of the slice: abdomen, thorax, head, six legs. */
  private drawAnt(f: UndergroundFrame, a: number, ox: number, oy: number, s: number): void {
    const ctx = this.ctx;
    const x = ox + f.antX[a] * s, y = oy + f.antY[a] * s, h = f.antHeading[a];
    const L = Math.max(8, s * 1.5);
    const act = f.antActivity[a];
    // Activity halo.
    ctx.fillStyle = ACTIVITY_COLORS[act] + '55';
    ctx.beginPath();
    ctx.arc(x, y, L * 0.75, 0, Math.PI * 2);
    ctx.fill();

    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(h);
    ctx.strokeStyle = '#2a1a12';
    ctx.lineWidth = Math.max(0.8, L * 0.07);
    ctx.beginPath();
    for (const lx of [-0.08, 0.05, 0.18]) {
      for (const sgn of [-1, 1]) {
        ctx.moveTo(lx * L, 0);
        ctx.lineTo((lx - 0.12) * L, sgn * 0.36 * L);
      }
    }
    ctx.stroke();
    ctx.fillStyle = '#7a3f22';
    ctx.beginPath();
    ctx.ellipse(-0.3 * L, 0, 0.24 * L, 0.17 * L, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(0.04 * L, 0, 0.14 * L, 0.09 * L, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(0.3 * L, 0, 0.12 * L, 0.11 * L, 0, 0, Math.PI * 2);
    ctx.fill();
    if (f.antCarry[a]) {
      ctx.fillStyle = LOAD_COLORS[f.antCarry[a]];
      ctx.beginPath();
      ctx.arc(0.5 * L, 0, 0.13 * L, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }
}
