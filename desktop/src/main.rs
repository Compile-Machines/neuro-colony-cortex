//! Neuro Colony Cortex as a native desktop app (stage 1: ground, walking ants, orbit camera).
//!
//!   cargo run --release -- [--preset foraging|stream|wild] [--ants 200] [--seed 1] [--speed 1]
//!                          [--size 1280x800] [--gpu low|high] [--look X,Y,DISTANCE]
//!                          [--bench SECONDS] [--uncapped] [--shot FILE.png]
//!
//! `--bench` prints the frame rate after warming up, then exits.

mod ants;
mod camera;
mod sim_thread;
mod terrain;

use std::time::{Duration, Instant};

use bevy::camera::Exposure;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap, GlobalAmbientLight};
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::render::renderer::RenderAdapterInfo;
use bevy::render::settings::{PowerPreference, WgpuSettings};
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk};
use bevy::window::{PresentMode, WindowResolution};
use bevy::winit::WinitSettings;
use cortex_engine::sim::{MAX_ANTS, MIN_ANTS};
use cortex_engine::worldgen::presets;

use crate::camera::{Goal, Orbit, orbit};
use crate::sim_thread::{Run, SimThread};
use crate::terrain::{GroundDetail, GroundMaterial, Heights};

/// The running colony.
#[derive(Resource)]
pub struct Colony {
    pub sim: SimThread,
}

#[derive(Resource, Clone)]
struct Options {
    preset: String,
    ants: usize,
    seed: u32,
    speed: u32,
    size: (u32, u32),
    low_power: bool,
    bench: Option<f32>,
    uncapped: bool,
    shot: Option<String>,
    /// Start looking at this grid position from this far away.
    look: Option<[f32; 3]>,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut o = Self {
            preset: "foraging".into(),
            ants: 200,
            seed: 1,
            speed: 1,
            size: (1280, 800),
            low_power: false,
            bench: None,
            uncapped: false,
            shot: None,
            look: None,
        };
        fn number<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, String> {
            v.parse().map_err(|_| format!("{flag} needs a number, got \"{v}\""))
        }
        while let Some(flag) = args.next() {
            if flag == "--uncapped" {
                o.uncapped = true;
                continue;
            }
            let v = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--preset" => o.preset = v,
                "--ants" => o.ants = number::<usize>(&flag, &v)?.clamp(MIN_ANTS, MAX_ANTS),
                "--seed" => o.seed = number(&flag, &v)?,
                "--speed" => o.speed = number(&flag, &v)?,
                "--bench" => o.bench = Some(number(&flag, &v)?),
                "--shot" => o.shot = Some(v),
                "--look" => {
                    let n = v.split(',').map(|p| number(&flag, p)).collect::<Result<Vec<f32>, _>>()?;
                    o.look = Some(n.try_into().map_err(|_| "--look looks like 60,45,12")?);
                }
                "--gpu" if v == "low" || v == "high" => o.low_power = v == "low",
                "--size" => {
                    let (w, h) = v.split_once('x').ok_or("--size looks like 1280x800")?;
                    o.size = (number(&flag, w)?, number(&flag, h)?);
                }
                _ => return Err(format!("unknown option {flag} {v}")),
            }
        }
        Ok(o)
    }
}

fn main() -> Result<AppExit, String> {
    let o = Options::parse(std::env::args().skip(1))?;
    let list = presets();
    let Some(preset) = list.iter().find(|p| p.id == o.preset) else {
        return Err(format!("unknown preset \"{}\": use one of {}", o.preset, list.iter().map(|p| p.id).collect::<Vec<_>>().join(", ")));
    };
    let run = Run { world: preset.config.clone(), ants: o.ants, seed: o.seed };
    let (sim, ground) = SimThread::start(run, o.speed);

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Neuro Colony Cortex".into(),
                    // Real pixels, so benchmarks compare like with like on any display scaling.
                    resolution: WindowResolution::new(o.size.0, o.size.1).with_scale_factor_override(1.0),
                    present_mode: if o.uncapped { PresentMode::AutoNoVsync } else { PresentMode::AutoVsync },
                    ..default()
                }),
                ..default()
            })
            .set(RenderPlugin {
                render_creation: WgpuSettings {
                    // Laptops with two graphics cards: use the fast one.
                    power_preference: if o.low_power { PowerPreference::LowPower } else { PowerPreference::HighPerformance },
                    ..default()
                }
                .into(),
                ..default()
            }),
    )
    .add_plugins((terrain::TerrainPlugin, ants::AntsPlugin))
    .insert_resource(WinitSettings::continuous())
    .insert_resource(ClearColor(Color::srgb_u8(0xcf, 0xe2, 0xf2)))
    .insert_resource(GlobalAmbientLight { color: Color::srgb_u8(0xd6, 0xe8, 0xff), brightness: 520.0, ..default() })
    .insert_resource(DirectionalLightShadowMap { size: 2048 })
    .insert_resource(Heights::new(&ground))
    .insert_resource(Colony { sim })
    .insert_resource(o.clone())
    .add_systems(Startup, build_scene)
    .add_systems(Update, (orbit, speed_keys));
    if o.bench.is_some() || o.shot.is_some() {
        app.add_systems(Last, measure);
    }
    Ok(app.run())
}

fn build_scene(mut commands: Commands, o: Res<Options>, heights: Res<Heights>, mut meshes: ResMut<Assets<Mesh>>, mut grounds: ResMut<Assets<GroundMaterial>>) {
    let (w, h) = (heights.width as f32, heights.height as f32);
    commands.spawn((
        Mesh3d(meshes.add(heights.mesh())),
        MeshMaterial3d(grounds.add(GroundMaterial {
            base: StandardMaterial { perceptual_roughness: 0.95, ..default() },
            extension: GroundDetail {},
        })),
    ));
    // The plain beyond the map, fading into the fog.
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(2000.0, 2000.0))),
        MeshMaterial3d(grounds.add(GroundMaterial {
            base: StandardMaterial { base_color: terrain::plain_color(), perceptual_roughness: 0.95, ..default() },
            extension: GroundDetail {},
        })),
        Transform::from_xyz(w / 2.0, terrain::PLAIN_Y - 0.02, h / 2.0),
    ));
    commands.spawn((
        DirectionalLight {
            color: Color::srgb_u8(0xff, 0xf3, 0xe0),
            // The web app's sun and sky, converted to Bevy's physical units and exposure.
            illuminance: 3_700.0,
            shadow_maps_enabled: true,
            ..default()
        },
        CascadeShadowConfigBuilder { num_cascades: 3, maximum_distance: 260.0, first_cascade_far_bound: 25.0, ..default() }.build(),
        Transform::from_xyz(-60.0, 120.0, -40.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    // The same starting view as the web app.
    let to_camera = Vec3::new(0.0, 76.0, 92.0);
    let mut view = Orbit {
        target: Vec3::new(w / 2.0, 2.0, h / 2.0),
        yaw: 0.0,
        pitch: to_camera.y.atan2(to_camera.z),
        distance: to_camera.length(),
    };
    if let Some([x, y, distance]) = o.look {
        (view.target, view.pitch, view.distance) = (Vec3::new(x, heights.at(x, y), y), 0.5, distance);
    }
    commands.spawn((
        Camera3d::default(),
        Projection::from(PerspectiveProjection { fov: 42f32.to_radians(), near: 0.1, far: 1500.0, ..default() }),
        Tonemapping::AcesFitted,
        Exposure::default(),
        DistanceFog {
            color: Color::srgb_u8(0xdf, 0xe8, 0xee),
            falloff: FogFalloff::Linear { start: 180.0, end: 520.0 },
            ..default()
        },
        view.transform(),
        view,
        Goal(view),
    ));
}

/// Space pauses; 1 to 4 set the speed (1x, 2x, 5x, 20x).
fn speed_keys(keys: Res<ButtonInput<KeyCode>>, colony: Res<Colony>, mut o: ResMut<Options>, mut paused: Local<bool>) {
    for (key, speed) in [(KeyCode::Digit1, 1), (KeyCode::Digit2, 2), (KeyCode::Digit3, 5), (KeyCode::Digit4, 20)] {
        if keys.just_pressed(key) {
            (o.speed, *paused) = (speed, false);
            colony.sim.set_speed(speed);
        }
    }
    if keys.just_pressed(KeyCode::Space) {
        *paused = !*paused;
        colony.sim.set_speed(if *paused { 0 } else { o.speed });
    }
}

#[derive(Default)]
struct Bench {
    /// Set once warmed up.
    started: Option<Instant>,
    last: Option<Instant>,
    frames: Vec<Duration>,
    seen: u32,
    reported: bool,
}

/// `--bench` and `--shot`: warm up, measure, save a picture, exit.
fn measure(mut b: Local<Bench>, o: Res<Options>, colony: Res<Colony>, card: Res<RenderAdapterInfo>, window: Single<&Window>, mut commands: Commands, mut exit: MessageWriter<AppExit>) {
    if b.reported {
        return;
    }
    let now = Instant::now();
    b.seen += 1;
    let tick = colony.sim.latest().map_or(0, |s| s.tick);
    let Some(started) = b.started else {
        // Shaders compiled, meshes uploaded and the colony moving.
        if b.seen > 200 && tick > 30 {
            (b.started, b.last) = (Some(now), Some(now));
        }
        return;
    };
    if let Some(last) = b.last.replace(now) {
        b.frames.push(now - last);
    }
    if now - started < Duration::from_secs_f32(o.bench.unwrap_or(0.0)) {
        return;
    }
    b.reported = true;
    if o.bench.is_some() {
        let total: Duration = b.frames.iter().sum();
        let fps = b.frames.len() as f64 / total.as_secs_f64();
        b.frames.sort();
        let ms = |q: f64| b.frames[((b.frames.len() as f64 * q) as usize).min(b.frames.len() - 1)].as_secs_f64() * 1000.0;
        println!(
            "{} {} {:4} ants  {fps:6.1} fps  median {:.2} ms  p99 {:.2} ms  worst {:.2} ms  {}x{} tick {tick} | {} ({:?})",
            if o.low_power { "low " } else { "high" },
            if o.uncapped { "uncapped" } else { "capped  " },
            o.ants,
            ms(0.5),
            ms(0.99),
            ms(1.0),
            window.physical_width(),
            window.physical_height(),
            card.name,
            card.backend,
        );
    }
    match &o.shot {
        Some(path) => {
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path.clone()))
                .observe(|_: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                    exit.write(AppExit::Success);
                });
        }
        None => {
            exit.write(AppExit::Success);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Result<Options, String> {
        Options::parse(s.split_whitespace().map(String::from))
    }

    #[test]
    fn options() {
        let o = parse("--ants 5000 --size 516x786 --uncapped --gpu low --bench 5").unwrap();
        assert_eq!((o.ants, o.size, o.uncapped, o.low_power, o.bench), (MAX_ANTS, (516, 786), true, true, Some(5.0)));
        assert_eq!(parse("--look 60,45,12").unwrap().look, Some([60.0, 45.0, 12.0]));
        assert!(parse("--look 60,45").is_err());
        assert!(parse("--ants many").is_err());
        assert!(parse("--nonsense 1").is_err());
        assert!(parse("--seed").is_err());
    }
}
