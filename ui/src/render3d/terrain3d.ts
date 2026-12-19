import * as THREE from 'three';

/**
 * Ground and water drawn as smooth, detailed surfaces (no per-cell blocks).
 *
 * - The engine's one height per cell is interpolated with Catmull-Rom splines and meshed at
 *   RES vertices per cell, so slopes are curved. A skirt around the map slopes down to the
 *   plain outside it, so there is no hard map edge.
 * - Surface detail is procedural, on the GPU: sand grain, mottled patches, pebble specks and a
 *   bump map from the same noise; slopes are darker and compacted; soil next to water is damp.
 * - Pheromone trails, food scent and water depth reach the shader as a small texture (one texel
 *   per cell, filtered), so trails are soft rather than per-cell squares.
 * - Water is its own surface: level = ground + depth, carried a little past the edge of the wet
 *   cells so it meets the banks in a smooth shoreline. Colour by depth, animated ripples that
 *   drift downstream, foam on the shore and sky reflection at grazing angles.
 */

/** Cells of skirt around the map. */
export const SKIRT = 48;
/** Height the skirt settles to (the plain outside the map). */
export const PLAIN_Y = -0.4;
/** Most vertices for the ground mesh (resolution adapts to the world size). */
const MAX_VERTS = 650_000;

/**
 * Heights for drawing: the engine carves features (a stream bed) as sudden steps between cells;
 * a few gentle blur passes turn those steps into sloped banks. Volume-preserving [1 2 1] kernel.
 */
export function softenHeights(h: Float32Array, W: number, H: number, passes = 3): Float32Array<ArrayBuffer> {
  let a = new Float32Array(h), b = new Float32Array(h.length);
  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        let s = 0, ws = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = Math.min(H - 1, Math.max(0, y + dy));
          for (let dx = -1; dx <= 1; dx++) {
            const xx = Math.min(W - 1, Math.max(0, x + dx));
            const w = (dx ? 1 : 2) * (dy ? 1 : 2);
            s += a[yy * W + xx] * w;
            ws += w;
          }
        }
        b[y * W + x] = s / ws;
      }
    [a, b] = [b, a];
  }
  return a;
}

/** Catmull-Rom weights. */
function cr(p0: number, p1: number, p2: number, p3: number, t: number): number {
  return p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
}

/**
 * Smooth height at a continuous grid position (cell centres at +0.5). Outside the map it
 * settles toward PLAIN_Y over the skirt.
 */
export function smoothHeight(h: Float32Array, W: number, H: number, x: number, y: number): number {
  const fx = x - 0.5, fy = y - 0.5;
  const ix = Math.floor(fx), iy = Math.floor(fy), tx = fx - ix, ty = fy - iy;
  const at = (cx: number, cy: number) => h[Math.min(H - 1, Math.max(0, cy)) * W + Math.min(W - 1, Math.max(0, cx))];
  const row = (cy: number) => cr(at(ix - 1, cy), at(ix, cy), at(ix + 1, cy), at(ix + 2, cy), tx);
  let v = cr(row(iy - 1), row(iy), row(iy + 1), row(iy + 2), ty);
  // Outside the map: ease down to the plain.
  const out = Math.max(0, -x, x - W, -y, y - H);
  if (out > 0) {
    const k = Math.min(1, out / SKIRT);
    v += (PLAIN_Y - v) * k * k * (3 - 2 * k);
  }
  return v;
}

const NOISE_GLSL = /* glsl */ `
float nHash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vNoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(nHash(i), nHash(i + vec2(1, 0)), u.x), mix(nHash(i + vec2(0, 1)), nHash(i + vec2(1, 1)), u.x), u.y);
}
/** Round pebbles: x = how much a pebble covers this point (0..1, domed), y = its shade (0..1).
 *  Only some cells hold a pebble, each with its own size and position. */
vec2 pebbles(vec2 p) {
  vec2 i = floor(p);
  vec2 best = vec2(0.0);
  for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++) {
      vec2 c = i + vec2(dx, dy);
      float has = nHash(c + 3.7);
      if (has < 0.86) continue;
      vec2 o = vec2(nHash(c), nHash(c + 17.3));
      float r = 0.1 + 0.16 * nHash(c + 5.1);
      vec2 d = (p - c - o) / vec2(r, r * (0.7 + 0.3 * nHash(c + 9.9)));
      float cover = clamp(1.0 - dot(d, d), 0.0, 1.0);
      if (cover > best.x) best = vec2(cover, nHash(c + 1.3));
    }
  return best;
}
/** 1 while noise of frequency f is larger than a pixel, fading to 0 as it shrinks below one
 *  (filters detail that would otherwise shimmer as static at a distance). */
float aaFade(float f, float fw) { return 1.0 - smoothstep(0.25, 0.6, f * fw); }
float fbm(vec2 p) {
  float s = 0.0, a = 0.5;
  for (int k = 0; k < 4; k++) { s += a * vNoise(p); p = p * 2.03 + vec2(17.1, 9.7); a *= 0.5; }
  return s;
}
`;

/** Bump the view-space normal by a height function's screen-space derivatives (Mikkelsen). */
const BUMP_GLSL = /* glsl */ `
vec3 bumpNormal(vec3 n, float hgt, float strength) {
  vec3 sx = dFdx(-vViewPosition), sy = dFdy(-vViewPosition);
  float dhx = dFdx(hgt) * strength, dhy = dFdy(hgt) * strength;
  vec3 r1 = cross(sy, n), r2 = cross(n, sx);
  float det = dot(sx, r1);
  vec3 grad = sign(det) * (dhx * r1 + dhy * r2);
  return normalize(abs(det) * n - grad);
}
`;

export interface TerrainUniforms {
  uOverlay: { value: THREE.DataTexture | null };
  uMapSize: { value: THREE.Vector2 };
  uOverlayOn: { value: number };
}

/** The detailed ground material (also used for the plain outside the map). */
export function groundMaterial(u: TerrainUniforms): THREE.MeshStandardMaterial {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95 });
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, u);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vWPos;\nvarying vec3 vWNormal;')
      .replace(
        '#include <project_vertex>',
        '#include <project_vertex>\nvWPos = (modelMatrix * vec4(transformed, 1.0)).xyz;\nvWNormal = normalize(mat3(modelMatrix) * objectNormal);',
      );
    sh.fragmentShader = sh.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vWPos;
varying vec3 vWNormal;
uniform sampler2D uOverlay;
uniform vec2 uMapSize;
uniform float uOverlayOn;
float gDetail;
float gWet;
${NOISE_GLSL}`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
{
  vec2 p = vWPos.xz;
  float fw = length(fwidth(p));
  float patches = fbm(p * 0.055);
  float mottle = mix(0.5, fbm(p * 0.45 + 3.1), aaFade(1.8, fw));
  float grain = 0.5 + ((vNoise(p * 4.0) - 0.5) * 0.6 * aaFade(4.0, fw) + (vNoise(p * 9.0) - 0.5) * 0.4 * aaFade(9.0, fw));
  // Pebbles cluster: more in some patches, almost none in others.
  vec2 peb = pebbles(p * 2.2);
  peb.x *= smoothstep(0.35, 0.6, fbm(p * 0.12 + 40.0));
  float pfade = aaFade(5.0, fw);
  float speck = peb.x * pfade;
  vec3 c = diffuseColor.rgb;
  // Large drier / darker patches, a faint green where it is low and sheltered.
  c *= 0.86 + 0.26 * patches;
  c = mix(c, c * vec3(0.84, 0.95, 0.72), smoothstep(0.58, 0.75, patches) * 0.45);
  c *= 0.9 + 0.2 * mottle;
  c *= 0.93 + 0.14 * grain;
  // Pebbles: grey to warm stone, a dark rim where they sit in the sand.
  vec3 stone = mix(vec3(0.5, 0.48, 0.45), vec3(0.72, 0.66, 0.58), peb.y);
  c = mix(c, c * 0.7, smoothstep(0.0, 0.25, peb.x) * (1.0 - smoothstep(0.25, 0.5, peb.x)) * pfade);
  c = mix(c, stone, smoothstep(0.2, 0.45, peb.x) * pfade);
  // Steeper ground is bare, compacted and darker.
  float slope = 1.0 - clamp(vWNormal.y, 0.0, 1.0);
  c = mix(c, c * vec3(0.72, 0.66, 0.6), smoothstep(0.08, 0.35, slope));
  gDetail = grain * 0.5 + mottle * 0.3 + speck * 0.35;
  gWet = 0.0;
  vec2 uv = p / uMapSize;
  if (uOverlayOn > 0.5 && uv.x > 0.0 && uv.y > 0.0 && uv.x < 1.0 && uv.y < 1.0) {
    vec4 o = texture2D(uOverlay, uv);
    // Damp soil along the water's edge (dampness is spread out on the CPU, see updateOverlay).
    gWet = smoothstep(0.05, 0.6, o.b);
    c = mix(c, c * vec3(0.55, 0.5, 0.46), gWet * 0.7);
    // Nest ground: trodden, darker earth.
    c = mix(c, c * vec3(0.7, 0.6, 0.5), o.a * 0.55);
    // Food scent: warm haze. Pheromone trail: soft green glow along the path.
    c = mix(c, vec3(0.92, 0.6, 0.28), o.r * 0.45);
    c = mix(c, vec3(0.32, 0.78, 0.46), o.g * 0.8);
  }
  diffuseColor.rgb = c;
}`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        '#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, 0.45, gWet * 0.8);',
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
normal = bumpNormal(normal, gDetail, 0.32);`,
      )
      .replace('#include <normal_pars_fragment>', `#include <normal_pars_fragment>\n${BUMP_GLSL}`);
  };
  m.customProgramCacheKey = () => 'ground-v5';
  return m;
}

/** A grid mesh of (cols x rows) vertices spanning [x0, x1] x [y0, y1] in grid units. */
function gridMesh(x0: number, y0: number, x1: number, y1: number, cols: number, rows: number): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  const pos = new Float32Array(cols * rows * 3);
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      const o = (r * cols + c) * 3;
      pos[o] = x0 + ((x1 - x0) * c) / (cols - 1);
      pos[o + 2] = y0 + ((y1 - y0) * r) / (rows - 1);
    }
  const idx = new Uint32Array((cols - 1) * (rows - 1) * 6);
  let k = 0;
  for (let r = 0; r < rows - 1; r++)
    for (let c = 0; c < cols - 1; c++) {
      const i = r * cols + c;
      // Alternate the diagonal so long slopes do not show a directional grain.
      if ((r + c) & 1) {
        idx[k++] = i; idx[k++] = i + cols; idx[k++] = i + 1;
        idx[k++] = i + 1; idx[k++] = i + cols; idx[k++] = i + cols + 1;
      } else {
        idx[k++] = i; idx[k++] = i + cols; idx[k++] = i + cols + 1;
        idx[k++] = i; idx[k++] = i + cols + 1; idx[k++] = i + 1;
      }
    }
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  return g;
}

/** Vertices per cell for a world of this size. */
export function resolutionFor(W: number, H: number): number {
  const cells = (W + 2 * SKIRT) * (H + 2 * SKIRT);
  return Math.max(1, Math.min(3, Math.sqrt(MAX_VERTS / cells)));
}

export class Terrain {
  readonly mesh: THREE.Mesh;
  readonly uniforms: TerrainUniforms;
  private overlayData: Uint8Array;
  private damp: Float32Array;
  private dampTmp: Float32Array;
  private lastDamp = -1e9;
  private W: number;
  private H: number;

  /**
   * `heights`: scene height per cell. `color(x, y)`: base colour of the ground at a grid point
   * (elevation tint, nest), linear RGB.
   */
  constructor(heights: Float32Array, W: number, H: number, nest: Uint8Array, color: (x: number, y: number, out: THREE.Color) => void) {
    this.W = W;
    this.H = H;
    const res = resolutionFor(W, H);
    const cols = Math.round((W + 2 * SKIRT) * res) + 1, rows = Math.round((H + 2 * SKIRT) * res) + 1;
    const g = gridMesh(-SKIRT, -SKIRT, W + SKIRT, H + SKIRT, cols, rows);
    const pos = g.attributes.position.array as Float32Array;
    const col = new Float32Array((pos.length / 3) * 3);
    const c = new THREE.Color();
    for (let i = 0; i < pos.length / 3; i++) {
      const x = pos[i * 3], y = pos[i * 3 + 2];
      pos[i * 3 + 1] = smoothHeight(heights, W, H, x, y);
      color(x, y, c);
      col[i * 3] = c.r;
      col[i * 3 + 1] = c.g;
      col[i * 3 + 2] = c.b;
    }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.computeVertexNormals();
    g.computeBoundingSphere();

    this.overlayData = new Uint8Array(W * H * 4);
    this.damp = new Float32Array(W * H);
    this.dampTmp = new Float32Array(W * H);
    // The nest's trodden ground, softened so its edge is round rather than cell-shaped.
    const soft = softenHeights(Float32Array.from(nest, (v) => (v ? 1 : 0)), W, H, 3);
    for (let i = 0; i < W * H; i++) this.overlayData[i * 4 + 3] = Math.round(Math.min(1, soft[i] * 1.6) * 255);
    const tex = new THREE.DataTexture(this.overlayData, W, H, THREE.RGBAFormat);
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    this.uniforms = { uOverlay: { value: tex }, uMapSize: { value: new THREE.Vector2(W, H) }, uOverlayOn: { value: 1 } };
    this.mesh = new THREE.Mesh(g, groundMaterial(this.uniforms));
    this.mesh.receiveShadow = true;
  }

  /** Trails, scent and water depth for this frame (water depth in engine units). */
  updateOverlay(pheromone: Float32Array | null, scent: Float32Array | null, water: Float32Array): void {
    const d = this.overlayData, n = this.W * this.H;
    // Dampness: wet cells, spread a couple of cells into the banks and blurred, so the damp band
    // has a soft natural edge. Water changes slowly, so this runs a few times a second.
    const now = performance.now();
    const doDamp = now - this.lastDamp > 200;
    if (doDamp) {
      this.lastDamp = now;
      const { W, H } = this;
      let a = this.damp, b = this.dampTmp;
      for (let i = 0; i < n; i++) a[i] = water[i] > 0.004 ? 1 : 0;
      for (let p = 0; p < 3; p++) {
        for (let y = 0; y < H; y++)
          for (let x = 0; x < W; x++) {
            let s = 0, c = 0;
            for (let dy = -1; dy <= 1; dy++) {
              const yy = y + dy;
              if (yy < 0 || yy >= H) continue;
              for (let dx = -1; dx <= 1; dx++) {
                const xx = x + dx;
                if (xx < 0 || xx >= W) continue;
                s += a[yy * W + xx];
                c++;
              }
            }
            // Max with itself: wet cells stay fully damp, the spread only adds outward.
            b[y * W + x] = Math.max(a[y * W + x] * 0.98, (s / c) * 1.25);
          }
        [a, b] = [b, a];
      }
      if (a !== this.damp) this.damp.set(a);
    }
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      d[o] = scent ? Math.min(255, scent[i] > 0.01 ? scent[i] * 0.8 * 255 : 0) : 0;
      d[o + 1] = pheromone ? Math.min(255, pheromone[i] > 0.01 ? (pheromone[i] / 6) * 255 : 0) : 0;
      if (doDamp) d[o + 2] = Math.min(255, this.damp[i] * 255);
    }
    this.uniforms.uOverlay.value!.needsUpdate = true;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    (this.mesh.material as THREE.Material).dispose();
    this.uniforms.uOverlay.value?.dispose();
  }
}

const WATER_SHALLOW = new THREE.Color(0x7dbdb0);
const WATER_DEEP = new THREE.Color(0x1f5560);

export class Water {
  readonly mesh: THREE.Mesh;
  private level: Float32Array;
  private tmp: Float32Array;
  private wet: Uint8Array;
  private flow: Float32Array;
  private cols: number;
  private rows: number;
  private res: number;
  private time = { value: 0 };
  /** Ground height under each water vertex (static). */
  private groundAt: Float32Array;
  private lastUpdate = -1e9;

  /** `heights`: true ground per cell (sets the water level); `ground`: the softened surface drawn. */
  constructor(private heights: Float32Array, private W: number, private H: number, private hs: number, sky: THREE.Color, ground: Float32Array = heights) {
    this.res = Math.min(3, resolutionFor(W, H) + 0.5);
    this.cols = Math.round(W * this.res) + 1;
    this.rows = Math.round(H * this.res) + 1;
    const g = gridMesh(0, 0, W, H, this.cols, this.rows);
    (g.attributes.position as THREE.BufferAttribute).setUsage(THREE.DynamicDrawUsage);
    const nv = this.cols * this.rows;
    const depth = new THREE.BufferAttribute(new Float32Array(nv), 1);
    depth.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('aDepth', depth);
    const flow = new THREE.BufferAttribute(new Float32Array(nv * 2), 2);
    flow.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('aFlow', flow);
    this.level = new Float32Array(W * H);
    this.tmp = new Float32Array(W * H);
    this.wet = new Uint8Array(W * H);
    this.flow = new Float32Array(W * H * 2);
    this.groundAt = new Float32Array(nv);
    for (let r = 0; r < this.rows; r++)
      for (let c = 0; c < this.cols; c++) this.groundAt[r * this.cols + c] = smoothHeight(ground, W, H, (W * c) / (this.cols - 1), (H * r) / (this.rows - 1));

    const m = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.18, metalness: 0.0, transparent: true });
    m.onBeforeCompile = (sh) => {
      sh.uniforms.uTime = this.time;
      sh.uniforms.uShallow = { value: WATER_SHALLOW };
      sh.uniforms.uDeep = { value: WATER_DEEP };
      sh.uniforms.uSky = { value: sky };
      sh.vertexShader = sh.vertexShader
        .replace('#include <common>', '#include <common>\nattribute float aDepth;\nattribute vec2 aFlow;\nvarying float vDepth;\nvarying vec2 vFlow;\nvarying vec3 vWPos;')
        .replace('#include <project_vertex>', '#include <project_vertex>\nvDepth = aDepth;\nvFlow = aFlow;\nvWPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
      sh.fragmentShader = sh.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
varying float vDepth;
varying vec2 vFlow;
varying vec3 vWPos;
uniform float uTime;
uniform vec3 uShallow;
uniform vec3 uDeep;
uniform vec3 uSky;
vec2 wGrad;
float wFoam;
float wDetail;
${NOISE_GLSL}
// Gentle wave height: two broad layers drifting with the flow (and a slow sway when still).
float waveH(vec2 p, vec2 drift, float fine) {
  return vNoise(p * 0.9 - drift) * 0.6 + vNoise(p * 2.1 - drift * 1.6 + vec2(uTime * 0.25, -uTime * 0.18) + 7.0) * 0.4 * fine;
}`,
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
{
  if (vDepth <= 0.0) discard;
  vec2 p = vWPos.xz;
  vec2 drift = vFlow * uTime * 1.2 + vec2(uTime * 0.05, uTime * 0.03);
  // World units per pixel: ripples smaller than a few pixels are faded out, or they would
  // shimmer as static (each pixel catching its own glint).
  float fw = length(fwidth(p));
  float fine = 1.0 - smoothstep(0.04, 0.16, 2.1 * fw);
  wDetail = 1.0 - smoothstep(0.05, 0.3, 0.9 * fw);
  // Slope of the waves by central differences in world space: smooth at every pixel.
  float e = 0.12;
  wGrad = vec2(waveH(p + vec2(e, 0.0), drift, fine) - waveH(p - vec2(e, 0.0), drift, fine),
               waveH(p + vec2(0.0, e), drift, fine) - waveH(p - vec2(0.0, e), drift, fine)) / (2.0 * e);
  wGrad *= wDetail;
  float d = clamp(vDepth / 0.9, 0.0, 1.0);
  vec3 c = mix(uShallow, uDeep, smoothstep(0.0, 1.0, d));
  // Foam only in a thin band at the shore, broken up, and faded where it would be sub-pixel.
  float shore = 1.0 - smoothstep(0.0, 0.05, vDepth);
  wFoam = shore * smoothstep(0.45, 0.8, vNoise(p * 3.0 - drift * 1.5)) * (1.0 - smoothstep(0.05, 0.25, 3.0 * fw));
  c = mix(c, vec3(0.9, 0.93, 0.92), clamp(wFoam, 0.0, 1.0) * 0.7);
  diffuseColor.rgb = c;
  // Shallow water is clear (the bed shows), deep water is not.
  diffuseColor.a = mix(0.28, 0.82, smoothstep(0.0, 0.6, vDepth)) + wFoam * 0.25;
}`,
        )
        .replace(
          '#include <roughnessmap_fragment>',
          `#include <roughnessmap_fragment>
// Where the ripples are faded out, a little roughness stands in for them, so distant water
// does not turn into a mirror of single bright pixels.
roughnessFactor = mix(0.38, 0.14, wDetail);`,
        )
        .replace(
          '#include <normal_fragment_maps>',
          `#include <normal_fragment_maps>
{
  vec3 tilt = (viewMatrix * vec4(-wGrad.x * 0.22, 0.0, -wGrad.y * 0.22, 0.0)).xyz;
  normal = normalize(normal + tilt);
}`,
        )
        .replace(
          '#include <opaque_fragment>',
          `{
  vec3 vdir = normalize(vViewPosition);
  float fres = pow(1.0 - clamp(dot(normal, vdir), 0.0, 1.0), 5.0);
  outgoingLight = mix(outgoingLight, uSky, fres * 0.45 * (1.0 - wFoam));
}
#include <opaque_fragment>`,
        );
    };
    m.customProgramCacheKey = () => 'water-v4';
    this.mesh = new THREE.Mesh(g, m);
    this.mesh.receiveShadow = true;
    this.mesh.renderOrder = 2;
  }

  tick(dt: number): void {
    this.time.value += dt;
  }

  /** Water depth per cell (engine units). Water changes slowly: rebuilt at most every `minMs`. */
  update(water: Float32Array, minMs = 90): void {
    const now = performance.now();
    if (now - this.lastUpdate < minMs) return;
    this.lastUpdate = now;
    const { W, H, heights, hs, level, wet } = this;
    const n = W * H;
    let anyWet = false;
    for (let i = 0; i < n; i++) {
      const d = water[i];
      wet[i] = d > 0.004 ? 1 : 0;
      if (wet[i]) anyWet = true;
      level[i] = wet[i] ? heights[i] + d * hs : -Infinity;
    }
    this.mesh.visible = anyWet;
    if (!anyWet) return;
    // Carry the water level two cells past the wet edge (slightly lowered), so the surface
    // slices into the bank in a smooth shoreline instead of dropping off at the last wet cell.
    for (let pass = 0; pass < 2; pass++) {
      this.tmp.set(level);
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (level[i] !== -Infinity) continue;
          let s = 0, c = 0;
          for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]]) {
            const xx = x + dx, yy = y + dy;
            if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
            const v = level[yy * W + xx];
            if (v !== -Infinity) { s += v; c++; }
          }
          // Below the neighbours' level: the surface dips under the bank inside this cell, so
          // the shoreline (surface = ground) falls between cells, not on a cell edge.
          if (c) this.tmp[i] = Math.min(s / c - 0.12, heights[i] - 0.06);
        }
      level.set(this.tmp);
    }
    // Smooth the surface itself (only between cells that have one): one continuous sheet.
    for (let pass = 0; pass < 2; pass++) {
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (level[i] === -Infinity) { this.tmp[i] = -Infinity; continue; }
          let s = level[i] * 2, c = 2;
          for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
            const xx = x + dx, yy = y + dy;
            if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
            const v = level[yy * W + xx];
            if (v !== -Infinity) { s += v; c++; }
          }
          this.tmp[i] = s / c;
        }
      level.set(this.tmp);
    }
    // Downhill direction of the surface: which way ripples drift.
    const flow = this.flow;
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const L = (xx: number, yy: number) => {
          const v = level[Math.min(H - 1, Math.max(0, yy)) * W + Math.min(W - 1, Math.max(0, xx))];
          return v === -Infinity ? level[i] : v;
        };
        if (level[i] === -Infinity) { flow[i * 2] = flow[i * 2 + 1] = 0; continue; }
        const gx = L(x + 1, y) - L(x - 1, y), gy = L(x, y + 1) - L(x, y - 1);
        const k = Math.min(1, Math.hypot(gx, gy) * 12);
        const len = Math.hypot(gx, gy) || 1;
        flow[i * 2] = (-gx / len) * k;
        flow[i * 2 + 1] = (-gy / len) * k;
      }

    const g = this.mesh.geometry;
    const pos = g.attributes.position.array as Float32Array;
    const dep = g.attributes.aDepth.array as Float32Array;
    const fl = g.attributes.aFlow.array as Float32Array;
    const { cols, rows } = this;
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < cols; c++) {
        const v = r * cols + c;
        const x = (W * c) / (cols - 1), y = (H * r) / (rows - 1);
        // Bilinear between cell centres.
        const fx = Math.min(W - 1.001, Math.max(0, x - 0.5)), fy = Math.min(H - 1.001, Math.max(0, y - 0.5));
        const ix = Math.floor(fx), iy = Math.floor(fy), tx = fx - ix, ty = fy - iy;
        const i00 = iy * W + ix, i10 = i00 + 1, i01 = i00 + W, i11 = i01 + 1;
        const l = [level[i00], level[i10], level[i01], level[i11]];
        const wts = [(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty];
        let s = 0, ws = 0, fx2 = 0, fy2 = 0;
        for (let k = 0; k < 4; k++) {
          if (l[k] === -Infinity) continue;
          s += l[k] * wts[k];
          ws += wts[k];
        }
        for (const [k, ii] of [i00, i10, i01, i11].entries()) {
          fx2 += flow[ii * 2] * wts[k];
          fy2 += flow[ii * 2 + 1] * wts[k];
        }
        const ground = this.groundAt[v];
        // No water near: just under the ground, so the shoreline contour stays smooth.
        const surf = ws > 0.001 ? s / ws : ground - 0.2;
        pos[v * 3 + 1] = surf;
        // The fragment shader cuts the surface where this crosses zero: the shoreline.
        dep[v] = surf - ground;
        fl[v * 2] = fx2;
        fl[v * 2 + 1] = fy2;
      }
    g.attributes.position.needsUpdate = true;
    g.attributes.aDepth.needsUpdate = true;
    g.attributes.aFlow.needsUpdate = true;
    g.computeVertexNormals();
    g.computeBoundingSphere();
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    (this.mesh.material as THREE.Material).dispose();
  }
}
