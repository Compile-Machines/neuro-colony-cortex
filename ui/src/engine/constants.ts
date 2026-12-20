/** UI-side copies of engine ids (engine/src/common/constants.rs). */
export const TICKS_PER_SECOND = 10;
export const Material = { None: 0, Twig: 1, Pebble: 2, Soil: 3 } as const;
export const Carry = { None: 0, Food: 1, Twig: 2, Pebble: 3, Soil: 4 } as const;
/** Most soil pellets one cell holds (engine MAX_SOIL_STACK); twigs and pebbles stack to 3. */
export const MAX_SOIL_STACK = 8;
export const JOB_NAMES = ['searching', 'carrying', 'building', 'resting'] as const;
export const DEFAULT_ANTS = 200;
