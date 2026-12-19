//! The ants: one modelled body drawn for every ant (instanced by Bevy), legs swung in the vertex
//! shader by how far each ant really moved. Port of ui/src/render3d/antModel.ts.

use std::f32::consts::{PI, TAU};
use std::sync::Arc;
use std::time::Instant;

use bevy::asset::{RenderAssetUsages, embedded_asset};
use bevy::mesh::{Indices, MeshTag, PrimitiveTopology};
use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::prelude::*;
use bevy::render::render_resource::AsBindGroup;
use bevy::shader::ShaderRef;

use crate::Colony;
use crate::sim_thread::Snapshot;
use crate::terrain::Heights;

const ANT_SCALE: f32 = 1.1;
/// Walking phase per cell travelled (one full stride every half cell or so).
const GAIT_PER_CELL: f32 = 12.0;

type AntMaterial = ExtendedMaterial<StandardMaterial, WalkingLegs>;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
struct WalkingLegs {}

impl MaterialExtension for WalkingLegs {
    fn vertex_shader() -> ShaderRef {
        "embedded://cortex_desktop/ant.wgsl".into()
    }
}

pub struct AntsPlugin;

impl Plugin for AntsPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "ant.wgsl");
        app.add_plugins(MaterialPlugin::<AntMaterial>::default())
            .init_resource::<Motion>()
            .add_systems(Startup, load_model)
            .add_systems(Update, (receive, spawn_missing, walk).chain());
    }
}

#[derive(Resource)]
struct AntModel {
    mesh: Handle<Mesh>,
    material: Handle<AntMaterial>,
}

#[derive(Component)]
struct Ant {
    index: usize,
    gait: f32,
    /// Where it was last drawn (x, y, heading).
    shown: Option<Vec3>,
}

/// The two latest snapshots; ants are drawn moving from one to the next.
#[derive(Resource, Default)]
struct Motion {
    from: Option<Arc<Snapshot>>,
    to: Option<Arc<Snapshot>>,
    arrived: Option<Instant>,
}

fn load_model(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<AntMaterial>>) {
    commands.insert_resource(AntModel {
        mesh: meshes.add(ant_mesh()),
        material: materials.add(AntMaterial {
            base: StandardMaterial { perceptual_roughness: 0.38, metallic: 0.1, ..default() },
            extension: WalkingLegs {},
        }),
    });
}

fn receive(colony: Res<Colony>, mut m: ResMut<Motion>) {
    let Some(new) = colony.sim.latest() else { return };
    if m.to.as_ref().is_none_or(|t| !Arc::ptr_eq(t, &new)) {
        m.from = m.to.take();
        m.to = Some(new);
        m.arrived = Some(Instant::now());
    }
}

/// One entity per ant; newborn workers get theirs when they first appear.
fn spawn_missing(mut commands: Commands, m: Res<Motion>, model: Res<AntModel>, mut made: Local<usize>) {
    let Some(to) = &m.to else { return };
    for index in *made..to.x.len() {
        commands.spawn((
            // Each ant starts at its own point in the stride.
            Ant { index, gait: (index as f32 * 2.4) % TAU, shown: None },
            Mesh3d(model.mesh.clone()),
            MeshMaterial3d(model.material.clone()),
            MeshTag(0),
            Visibility::Hidden,
        ));
    }
    *made = to.x.len();
}

fn walk(m: Res<Motion>, heights: Res<Heights>, mut ants: Query<(&mut Ant, &mut Transform, &mut MeshTag, &mut Visibility)>) {
    let (Some(to), Some(arrived)) = (&m.to, m.arrived) else { return };
    let from = m.from.as_ref().unwrap_or(to);
    let gap = (to.taken - from.taken).as_secs_f32().max(0.001);
    let t = (arrived.elapsed().as_secs_f32() / gap).min(1.0);
    ants.par_iter_mut().for_each(|(mut ant, mut tf, mut tag, mut vis)| {
        let i = ant.index;
        let seen = to.visible[i];
        vis.set_if_neq(if seen { Visibility::Inherited } else { Visibility::Hidden });
        if !seen {
            ant.shown = None;
            return;
        }
        // Newborn, or just came up from the nest: start from where it is now.
        let f = if i < from.x.len() && from.visible[i] { from } else { to };
        let x = f.x[i] + (to.x[i] - f.x[i]) * t;
        let y = f.y[i] + (to.y[i] - f.y[i]) * t;
        let h = f.heading[i] + wrap(to.heading[i] - f.heading[i]) * t;
        if let Some(s) = ant.shown {
            let moved = (x - s.x).hypot(y - s.y);
            if moved < 3.0 {
                ant.gait = (ant.gait + moved * GAIT_PER_CELL + wrap(h - s.z).abs() * 2.0) % TAU;
            }
        }
        ant.shown = Some(Vec3::new(x, y, h));
        tag.set_if_neq(MeshTag(ant.gait.to_bits()));
        *tf = Transform::from_xyz(x, heights.at(x, y), y)
            .with_rotation(Quat::from_rotation_y(-h))
            .with_scale(Vec3::splat(ANT_SCALE));
    });
}

/// An angle as the same direction between -PI and PI.
fn wrap(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

/// Collects body parts into one mesh. UV 0 holds the leg number (-1 = body) and UV 1 the hip
/// joint (x, z) the leg swings around.
#[derive(Default)]
struct Builder {
    pos: Vec<[f32; 3]>,
    normal: Vec<[f32; 3]>,
    color: Vec<[f32; 4]>,
    leg: Vec<[f32; 2]>,
    hip: Vec<[f32; 2]>,
    idx: Vec<u32>,
}

/// Which leg a part belongs to, and where that leg joins the body.
#[derive(Clone, Copy)]
struct Joint {
    leg: f32,
    hip: Vec3,
}

const BODY: Joint = Joint { leg: -1.0, hip: Vec3::ZERO };

impl Builder {
    fn vertex(&mut self, p: Vec3, n: Vec3, color: LinearRgba, joint: Joint) {
        self.pos.push(p.to_array());
        self.normal.push(n.normalize().to_array());
        self.color.push(color.to_f32_array());
        self.leg.push([joint.leg, 0.0]);
        self.hip.push([joint.hip.x, joint.hip.z]);
    }

    /// Faces between rings of (around + 1) vertices, starting at vertex `start`.
    fn faces(&mut self, start: u32, around: u32, rings: u32) {
        for r in 0..rings {
            for s in 0..around {
                let a = start + r * (around + 1) + s;
                let b = a + around + 1;
                self.idx.extend([a, a + 1, b, a + 1, b + 1, b]);
            }
        }
    }

    fn ellipsoid(&mut self, r: Vec3, centre: Vec3, color: LinearRgba) {
        const AROUND: u32 = 14;
        const RINGS: u32 = 9;
        let start = self.pos.len() as u32;
        for i in 0..=RINGS {
            let v = PI * i as f32 / RINGS as f32;
            for j in 0..=AROUND {
                let u = TAU * j as f32 / AROUND as f32;
                let d = Vec3::new(v.sin() * u.cos(), v.cos(), v.sin() * u.sin());
                self.vertex(centre + d * r, d / r, color, BODY);
            }
        }
        self.faces(start, AROUND, RINGS);
    }

    /// A thin tapered tube from a to b.
    fn tube(&mut self, a: Vec3, b: Vec3, radius: f32, color: LinearRgba, joint: Joint) {
        const AROUND: u32 = 6;
        let dir = (b - a).normalize();
        let side = dir.any_orthonormal_vector();
        let up = dir.cross(side);
        let start = self.pos.len() as u32;
        for (end, r) in [(b, radius * 0.8), (a, radius)] {
            for j in 0..=AROUND {
                let u = TAU * j as f32 / AROUND as f32;
                let n = side * u.cos() - up * u.sin();
                self.vertex(end + n * r, n, color, joint);
            }
        }
        self.faces(start, AROUND, 1);
    }
}

/// Faces +x, stands on y = 0, about one cell long.
fn ant_mesh() -> Mesh {
    const H: f32 = 0.16;
    let chitin = Color::srgb_u8(0x2a, 0x1a, 0x12).to_linear();
    let abdomen = chitin.mix(&LinearRgba::rgb(0.32, 0.12, 0.07), 0.35);
    let v = Vec3::new;
    let mut b = Builder::default();
    // Head, thorax, waist, abdomen.
    b.ellipsoid(v(0.11, 0.085, 0.095), v(0.3, H + 0.02, 0.0), chitin);
    b.ellipsoid(v(0.15, 0.07, 0.065), v(0.1, H, 0.0), chitin);
    b.ellipsoid(v(0.04, 0.04, 0.035), v(-0.06, H - 0.005, 0.0), chitin);
    b.ellipsoid(v(0.2, 0.13, 0.13), v(-0.25, H + 0.03, 0.0), abdomen);
    for s in [-1.0, 1.0] {
        // Mandible, then the elbowed antenna.
        b.tube(v(0.38, H - 0.01, 0.035 * s), v(0.45, H - 0.03, 0.012 * s), 0.012, chitin, BODY);
        let elbow = v(0.43, H + 0.2, 0.1 * s);
        b.tube(v(0.36, H + 0.07, 0.04 * s), elbow, 0.01, chitin, BODY);
        b.tube(elbow, v(0.58, H + 0.14, 0.16 * s), 0.008, chitin, BODY);
    }
    // Six legs: hip position along the thorax, and how far the foot reaches forward or back.
    for (side, s) in [(0, 1.0), (1, -1.0)] {
        for (k, (hip_x, reach)) in [(0.17, 0.16), (0.1, 0.02), (0.03, -0.16)].into_iter().enumerate() {
            let hip = v(hip_x, H - 0.02, 0.05 * s);
            let knee = v(hip_x + reach * 0.5, H + 0.08, 0.22 * s);
            let foot = v(hip_x + reach, 0.0, 0.36 * s);
            let joint = Joint { leg: (side * 3 + k) as f32, hip };
            b.tube(hip, knee, 0.016, chitin, joint);
            b.tube(knee, foot, 0.012, chitin, joint);
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, b.pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, b.normal)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, b.color)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, b.leg)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, b.hip)
        .with_inserted_indices(Indices::U32(b.idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Faces wound the wrong way would be invisible; checked against the vertex normals.
    #[test]
    fn every_face_points_outward() {
        let mut b = Builder::default();
        b.ellipsoid(Vec3::new(0.2, 0.1, 0.1), Vec3::ONE, LinearRgba::WHITE);
        b.tube(Vec3::ZERO, Vec3::new(0.3, 0.2, 0.1), 0.02, LinearRgba::WHITE, BODY);
        for t in b.idx.chunks(3) {
            let p: Vec<Vec3> = t.iter().map(|&i| Vec3::from(b.pos[i as usize])).collect();
            let face = (p[1] - p[0]).cross(p[2] - p[0]);
            if face.length() < 1e-6 {
                continue; // the zero-size triangles at an ellipsoid's poles
            }
            let n: Vec3 = t.iter().map(|&i| Vec3::from(b.normal[i as usize])).sum();
            assert!(face.dot(n) > 0.0);
        }
    }

    #[test]
    fn turning_takes_the_short_way() {
        assert!((wrap(1.9 * PI) + 0.1 * PI).abs() < 1e-5);
        assert!((wrap(-1.9 * PI) - 0.1 * PI).abs() < 1e-5);
    }
}
