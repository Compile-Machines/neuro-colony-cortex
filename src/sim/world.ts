import { Material, PERMEABILITY } from './constants';

export interface NestSite {
  id: number; // 1-based, matches values in World.nest
  x: number;
  y: number;
  radius: number;
}

/**
 * The world is a grid stored as flat typed arrays (index = y * width + x).
 * Typed arrays keep it fast, compact and cheap to copy between workers.
 */
export interface World {
  width: number;
  height: number;
  size: number;
  /** Ground height. Water flows from high to low surface level. */
  elevation: Float32Array;
  /** 1 = permanent wall. */
  wall: Uint8Array;
  /** 0 = no nest, otherwise the nest id. */
  nest: Uint8Array;
  nests: NestSite[];
  /** Food units in each cell. */
  food: Uint8Array;
  /** Movable building material (twig or pebble) and how many units are stacked. */
  materialType: Uint8Array;
  materialCount: Uint8Array;
  /** Water depth. */
  water: Float32Array;
  /** Trail pheromone laid by ants. */
  pheromone: Float32Array;
  /** Smell that spreads out from food. */
  scent: Float32Array;
  /** Cells that add water every tick (top of a stream). */
  waterSources: Int32Array;
  waterSourceRate: number;
  /** Cells where water leaves the map (bottom of a stream). */
  waterDrain: Uint8Array;
  /** Scratch buffers reused every tick. */
  scratch: {
    water: Float32Array;
    flux: Float32Array;
    field: Float32Array;
  };
}

export function createWorld(width: number, height: number): World {
  const size = width * height;
  return {
    width,
    height,
    size,
    elevation: new Float32Array(size),
    wall: new Uint8Array(size),
    nest: new Uint8Array(size),
    nests: [],
    food: new Uint8Array(size),
    materialType: new Uint8Array(size),
    materialCount: new Uint8Array(size),
    water: new Float32Array(size),
    pheromone: new Float32Array(size),
    scent: new Float32Array(size),
    waterSources: new Int32Array(0),
    waterSourceRate: 0,
    waterDrain: new Uint8Array(size),
    scratch: {
      water: new Float32Array(size),
      flux: new Float32Array(size * 4),
      field: new Float32Array(size),
    },
  };
}

export function inBounds(w: World, x: number, y: number): boolean {
  return x >= 0 && y >= 0 && x < w.width && y < w.height;
}

/** How easily water passes through cell i (0 = sealed, 1 = open). */
export function permeability(w: World, i: number): number {
  if (w.wall[i]) return 0;
  const c = w.materialCount[i];
  if (c === 0) return 1;
  return PERMEABILITY[w.materialType[i]][c];
}

export function setMaterial(w: World, i: number, type: number, count: number): void {
  w.materialType[i] = count > 0 ? type : Material.None;
  w.materialCount[i] = count > 0 ? count : 0;
}

export function sumArray(a: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return s;
}
