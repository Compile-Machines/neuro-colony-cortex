/** UI-side copies of engine ids (engine/src/constants.rs). */
export const TICKS_PER_SECOND = 10;
export const Material = { None: 0, Twig: 1, Pebble: 2 } as const;
export const Carry = { None: 0, Food: 1, Twig: 2, Pebble: 3 } as const;
export const JOB_NAMES = ['searching', 'carrying', 'building', 'resting'] as const;
export const DEFAULT_ANTS = 200;
