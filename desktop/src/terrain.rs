//! Smooth ground: the engine's one height per cell, softened, interpolated with Catmull-Rom
//! splines and meshed finely, sloping down to a plain outside the map. Surface detail (sand
//! grain, patches, pebbles, bumps) is made in ground.wgsl. Port of ui/src/render3d/terrain3d.ts.

use bevy::asset::{RenderAssetUsages, embedded_asset};
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::prelude::*;
use bevy::render::render_resource::AsBindGroup;
use bevy::shader::ShaderRef;

use crate::sim_thread::Ground;

/// Cells of skirt around the map.
pub const SKIRT: f32 = 48.0;
/// Height the skirt settles to.
pub const PLAIN_Y: f32 = -0.4;
/// Engine height units to scene units (1 cell = 1 unit).
const HEIGHT_SCALE: f32 = 3.0;
/// Most vertices for the ground mesh, as in the web app.
const MAX_VERTS: f32 = 650_000.0;

pub type GroundMaterial = ExtendedMaterial<StandardMaterial, GroundDetail>;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
pub struct GroundDetail {}

impl MaterialExtension for GroundDetail {
    fn fragment_shader() -> ShaderRef {
        "embedded://cortex_desktop/ground.wgsl".into()
    }
}

pub struct TerrainPlugin;

impl Plugin for TerrainPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "ground.wgsl");
        app.add_plugins(MaterialPlugin::<GroundMaterial>::default());
    }
}

/// Ground heights in scene units, for drawing and for standing things on.
#[derive(Resource)]
pub struct Heights {
    pub width: usize,
    pub height: usize,
    h: Vec<f32>,
    span: f32,
}

impl Heights {
    pub fn new(g: &Ground) -> Self {
        let lo = g.elevation.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = g.elevation.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let raw: Vec<f32> = g.elevation.iter().map(|e| (e - lo) * HEIGHT_SCALE).collect();
        let span = if hi > lo { (hi - lo) * HEIGHT_SCALE } else { HEIGHT_SCALE };
        Self { width: g.width, height: g.height, h: soften(raw, g.width, g.height, 3), span }
    }

    /// Smooth height at a continuous grid position (cell centres at +0.5).
    pub fn at(&self, x: f32, y: f32) -> f32 {
        let (w, h) = (self.width as i32, self.height as i32);
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (ix, iy) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - ix, fy - iy);
        let (ix, iy) = (ix as i32, iy as i32);
        let cell = |cx: i32, cy: i32| self.h[(cy.clamp(0, h - 1) * w + cx.clamp(0, w - 1)) as usize];
        let row = |cy: i32| catmull_rom([cell(ix - 1, cy), cell(ix, cy), cell(ix + 1, cy), cell(ix + 2, cy)], tx);
        let v = catmull_rom([row(iy - 1), row(iy), row(iy + 1), row(iy + 2)], ty);
        let k = (self.outside(x, y) / SKIRT).min(1.0);
        v + (PLAIN_Y - v) * k * k * (3.0 - 2.0 * k)
    }

    /// How far outside the map a position is (0 inside).
    fn outside(&self, x: f32, y: f32) -> f32 {
        0.0f32.max(-x).max(x - self.width as f32).max(-y).max(y - self.height as f32)
    }

    /// The ground as one mesh, coloured by height.
    pub fn mesh(&self) -> Mesh {
        let (w, h) = (self.width as f32 + 2.0 * SKIRT, self.height as f32 + 2.0 * SKIRT);
        let res = (MAX_VERTS / (w * h)).sqrt().clamp(1.0, 3.0);
        let (cols, rows) = ((w * res).round() as usize + 1, (h * res).round() as usize + 1);
        let low = Color::srgb_u8(0x8f, 0x75, 0x53).to_linear();
        let high = Color::srgb_u8(0xcd, 0xb9, 0x94).to_linear();
        let plain = plain_color().to_linear();
        let mut pos = Vec::with_capacity(cols * rows);
        let mut col = Vec::with_capacity(cols * rows);
        for r in 0..rows {
            for c in 0..cols {
                let x = -SKIRT + w * c as f32 / (cols - 1) as f32;
                let z = -SKIRT + h * r as f32 / (rows - 1) as f32;
                let y = self.at(x, z);
                pos.push([x, y, z]);
                let ground = low.mix(&high, (y / self.span).clamp(0.0, 1.0));
                col.push(ground.mix(&plain, (self.outside(x, z) / SKIRT).min(1.0)).to_f32_array());
            }
        }
        let mut idx = Vec::with_capacity((cols - 1) * (rows - 1) * 6);
        let n = cols as u32;
        for r in 0..rows - 1 {
            for c in 0..cols - 1 {
                let i = (r * cols + c) as u32;
                // Alternate the diagonal so long slopes do not show a directional grain.
                if (r + c) & 1 == 1 {
                    idx.extend([i, i + n, i + 1, i + 1, i + n, i + n + 1]);
                } else {
                    idx.extend([i, i + n, i + n + 1, i, i + n + 1, i + 1]);
                }
            }
        }
        // Not kept in main memory once it is on the graphics card.
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
            .with_inserted_indices(Indices::U32(idx))
            .with_computed_smooth_normals()
    }
}

/// Colour of the plain around the map.
pub fn plain_color() -> Color {
    Color::srgb_u8(0xbf, 0xae, 0x8c)
}

/// Blur with the [1 2 1] kernel: carved steps become sloped banks.
fn soften(mut a: Vec<f32>, w: usize, h: usize, passes: usize) -> Vec<f32> {
    let mut b = a.clone();
    for _ in 0..passes {
        for y in 0..h {
            for x in 0..w {
                let mut s = 0.0;
                for (yy, wy) in [(y.saturating_sub(1), 1.0), (y, 2.0), ((y + 1).min(h - 1), 1.0)] {
                    for (xx, wx) in [(x.saturating_sub(1), 1.0), (x, 2.0), ((x + 1).min(w - 1), 1.0)] {
                        s += a[yy * w + xx] * wx * wy;
                    }
                }
                b[y * w + x] = s / 16.0;
            }
        }
        std::mem::swap(&mut a, &mut b);
    }
    a
}

fn catmull_rom(p: [f32; 4], t: f32) -> f32 {
    p[1] + 0.5 * t * (p[2] - p[0] + t * (2.0 * p[0] - 5.0 * p[1] + 4.0 * p[2] - p[3] + t * (3.0 * (p[1] - p[2]) + p[3] - p[0])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heights_are_smooth_and_settle_to_the_plain() {
        let (w, h) = (20, 10);
        let elevation = (0..w * h).map(|i| if i % w < 10 { 0.0 } else { 1.0 }).collect();
        let g = Heights::new(&Ground { width: w, height: h, elevation });
        assert!(g.at(3.0, 5.0).abs() < 1e-4);
        assert!((g.at(17.0, 5.0) - HEIGHT_SCALE).abs() < 1e-4);
        let mut last = g.at(0.5, 5.0);
        for k in 1..190 {
            let v = g.at(0.5 + k as f32 * 0.1, 5.0);
            assert!((v - last).abs() < 0.2, "no steps");
            last = v;
        }
        assert!((g.at(-SKIRT, 5.0) - PLAIN_Y).abs() < 1e-4);
    }
}
