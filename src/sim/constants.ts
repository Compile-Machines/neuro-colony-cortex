/** Simulated time: 10 ticks = 1 simulated second. */
export const TICKS_PER_SECOND = 10;

export const Material = { None: 0, Twig: 1, Pebble: 2 } as const;
export type MaterialId = (typeof Material)[keyof typeof Material];

/** What an ant is holding. */
export const Carry = { None: 0, Food: 1, Twig: 2, Pebble: 3 } as const;

/** Current job, derived from what the ant actually did this tick (used for colour). */
export const Job = { Searching: 0, Carrying: 1, Building: 2, Resting: 3 } as const;
export const JOB_NAMES = ['searching', 'carrying', 'building', 'resting'] as const;

/** Max units of material stacked in one cell. */
export const MAX_STACK = 3;
export const MAX_FOOD_PER_CELL = 8;

/** Ants cannot walk into water deeper than this. */
export const WADE_DEPTH = 0.12;

/**
 * How easily water passes through a cell holding material, per stack height.
 * 1 = open ground, 0 = sealed. A single twig leaks a lot; stacked pebbles barely leak.
 */
export const PERMEABILITY: Record<number, number[]> = {
  [Material.None]: [1, 1, 1, 1],
  [Material.Twig]: [1, 0.35, 0.12, 0.04],
  [Material.Pebble]: [1, 0.12, 0.015, 0.002],
};

export const ANT_MAX_SPEED = 0.6; // cells per tick
export const ANT_MAX_TURN = 0.5; // radians per tick
export const PHEROMONE_DEPOSIT = 1.0;
export const PHEROMONE_MAX = 20;
