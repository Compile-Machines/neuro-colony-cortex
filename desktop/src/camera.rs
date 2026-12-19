//! Orbit camera: left-drag turns, right-drag moves, wheel zooms. Motion eases out.

use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit};
use bevy::prelude::*;

use crate::terrain::Heights;

const NEAREST: f32 = 2.0;
const FARTHEST: f32 = 170.0;

#[derive(Component, Clone, Copy)]
pub struct Orbit {
    pub target: Vec3,
    pub yaw: f32,
    /// Angle above the horizon.
    pub pitch: f32,
    pub distance: f32,
}

impl Orbit {
    pub fn transform(&self) -> Transform {
        let dir = Vec3::new(self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), self.yaw.cos() * self.pitch.cos());
        Transform::from_translation(self.target + dir * self.distance).looking_at(self.target, Vec3::Y)
    }
}

/// Where the camera is heading; `Orbit` eases toward it.
#[derive(Component)]
pub struct Goal(pub Orbit);

pub fn orbit(
    time: Res<Time>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    heights: Res<Heights>,
    camera: Single<(&mut Orbit, &mut Goal, &mut Transform)>,
) {
    let (mut now, mut goal, mut tf) = camera.into_inner();
    let g = &mut goal.0;
    if buttons.pressed(MouseButton::Left) {
        g.yaw -= motion.delta.x * 0.005;
        g.pitch = (g.pitch + motion.delta.y * 0.005).clamp(0.12, 1.55);
    }
    if buttons.pressed(MouseButton::Right) {
        let k = g.distance * 0.0012;
        let right = Vec3::new(g.yaw.cos(), 0.0, -g.yaw.sin());
        let forward = Vec3::new(-g.yaw.sin(), 0.0, -g.yaw.cos());
        g.target += (forward * motion.delta.y - right * motion.delta.x) * k;
        g.target.x = g.target.x.clamp(0.0, heights.width as f32);
        g.target.z = g.target.z.clamp(0.0, heights.height as f32);
        g.target.y = heights.at(g.target.x, g.target.z);
    }
    let lines = match scroll.unit {
        MouseScrollUnit::Line => scroll.delta.y,
        MouseScrollUnit::Pixel => scroll.delta.y / 100.0,
    };
    g.distance = (g.distance * (-lines * 0.12).exp()).clamp(NEAREST, FARTHEST);

    let k = 1.0 - (-time.delta_secs() * 14.0).exp();
    now.target = now.target.lerp(g.target, k);
    now.yaw += (g.yaw - now.yaw) * k;
    now.pitch += (g.pitch - now.pitch) * k;
    now.distance += (g.distance - now.distance) * k;
    *tf = now.transform();
    // Never inside the ground.
    let floor = heights.at(tf.translation.x, tf.translation.z) + 0.3;
    tf.translation.y = tf.translation.y.max(floor);
}
