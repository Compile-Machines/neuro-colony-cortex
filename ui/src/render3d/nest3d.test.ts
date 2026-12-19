import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import { Nest3D } from './Nest3D';

// A hollow sphere of open cells inside solid soil: every tunnel face must face into the hollow,
// so from outside (or from inside the soil, no-clip) the near walls are culled and the inside shows.
describe('Nest3D tunnel surface', () => {
  it('faces point into the open space, not into the soil', () => {
    const W = 20, D = 20, L = 20, c = 10, r = 5;
    const soil = new Uint8Array(W * D * L).fill(1);
    for (let y = 0; y < D; y++)
      for (let z = 0; z < L; z++)
        for (let x = 0; x < W; x++)
          if ((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2 <= r * r) soil[(y * L + z) * W + x] = 0;
    const nest = new Nest3D();
    nest.place(0, 0, 100, () => 0);
    const u = { width: W, depth: D, length: L, entranceX: c, entranceZ: c, block: { soil, version: 1, loose: new Uint8Array(W * L * D) } };
    (nest as unknown as { buildTunnels(u: unknown): void }).buildTunnels(u);
    const mesh = (nest as unknown as { tunnels: THREE.Mesh }).tunnels;
    const g = mesh.geometry, p = g.getAttribute('position'), idx = g.index!;
    // Centre of the hollow in world units (depth down -> y negative).
    let sx = 0, sy = 0, sz = 0;
    for (let i = 0; i < p.count; i++) { sx += p.getX(i); sy += p.getY(i); sz += p.getZ(i); }
    const centre = new THREE.Vector3(sx, sy, sz).divideScalar(p.count);
    const a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3(), n = new THREE.Vector3();
    let inward = 0;
    const tris = idx.count / 3;
    for (let t = 0; t < tris; t++) {
      a.fromBufferAttribute(p, idx.getX(t * 3));
      b.fromBufferAttribute(p, idx.getX(t * 3 + 1));
      d.fromBufferAttribute(p, idx.getX(t * 3 + 2));
      n.crossVectors(b.clone().sub(a), d.clone().sub(a));
      if (n.dot(centre.clone().sub(a)) > 0) inward++;
    }
    expect(tris).toBeGreaterThan(100);
    expect(inward / tris).toBeGreaterThan(0.99);
  });
});
