// Ground detail: sand grain, patches, scattered pebbles and bumps, all computed per pixel.
// Detail finer than a pixel fades out instead of shimmering. Port of terrain3d.ts (GLSL).
#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
}

// Random value 0..1 per whole-number cell. Integer arithmetic: the usual fract() hashes round
// differently on either side of a cell edge on some drivers, which shows as seams.
fn hash(cell: vec2<f32>, salt: u32) -> f32 {
    let c = bitcast<vec2<u32>>(vec2<i32>(cell));
    var h = c.x * 0x85ebca6bu ^ (c.y * 0xc2b2ae35u + salt * 0x9e3779b9u);
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12u)) * 0x297a2d39u;
    h = h ^ (h >> 15u);
    return f32(h >> 8u) / 16777216.0;
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash(i, 0u), hash(i + vec2(1.0, 0.0), 0u), u.x),
        mix(hash(i + vec2(0.0, 1.0), 0u), hash(i + vec2(1.0, 1.0), 0u), u.x),
        u.y,
    );
}

fn fbm(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var s = 0.0;
    var a = 0.5;
    for (var k = 0; k < 4; k++) {
        s += a * value_noise(p);
        p = p * 2.03 + vec2(17.1, 9.7);
        a *= 0.5;
    }
    return s;
}

// x: how much a pebble covers this point (domed), y: its shade.
fn pebbles(p: vec2<f32>) -> vec2<f32> {
    let i = floor(p);
    var best = vec2(0.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let c = i + vec2(f32(dx), f32(dy));
            if hash(c, 1u) < 0.86 {
                continue;
            }
            let o = vec2(hash(c, 2u), hash(c, 3u));
            let r = 0.1 + 0.16 * hash(c, 4u);
            let d = (p - c - o) / vec2(r, r * (0.7 + 0.3 * hash(c, 5u)));
            let cover = clamp(1.0 - dot(d, d), 0.0, 1.0);
            if cover > best.x {
                best = vec2(cover, hash(c, 6u));
            }
        }
    }
    return best;
}

fn fade(frequency: f32, pixel: f32) -> f32 {
    return 1.0 - smoothstep(0.25, 0.6, frequency * pixel);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let p = in.world_position.xz;
    let px = length(fwidth(p));
    let patches = fbm(p * 0.055);
    let mottle = mix(0.5, fbm(p * 0.45 + 3.1), fade(1.8, px));
    let grain = 0.5
        + (value_noise(p * 4.0) - 0.5) * 0.6 * fade(4.0, px)
        + (value_noise(p * 9.0) - 0.5) * 0.4 * fade(9.0, px);
    var peb = pebbles(p * 2.2);
    peb.x *= smoothstep(0.35, 0.6, fbm(p * 0.12 + 40.0));
    let pebble_fade = fade(5.0, px);

    var c = pbr.material.base_color.rgb;
    c *= 0.86 + 0.26 * patches;
    c = mix(c, c * vec3(0.84, 0.95, 0.72), smoothstep(0.58, 0.75, patches) * 0.45);
    c *= 0.9 + 0.2 * mottle;
    c *= 0.93 + 0.14 * grain;
    let stone = mix(vec3(0.5, 0.48, 0.45), vec3(0.72, 0.66, 0.58), peb.y);
    c = mix(c, c * 0.7, smoothstep(0.0, 0.25, peb.x) * (1.0 - smoothstep(0.25, 0.5, peb.x)) * pebble_fade);
    c = mix(c, stone, smoothstep(0.2, 0.45, peb.x) * pebble_fade);
    let slope = 1.0 - clamp(in.world_normal.y, 0.0, 1.0);
    c = mix(c, c * vec3(0.72, 0.66, 0.6), smoothstep(0.08, 0.35, slope));
    pbr.material.base_color = vec4(c, 1.0);

    // Bump the normal by the height of the detail (Mikkelsen).
    let height = (grain * 0.5 + mottle * 0.3 + peb.x * pebble_fade * 0.35) * 0.32;
    let sx = dpdx(in.world_position.xyz);
    let sy = dpdy(in.world_position.xyz);
    let n = normalize(pbr.N);
    let r1 = cross(sy, n);
    let r2 = cross(n, sx);
    let det = dot(sx, r1);
    let gradient = sign(det) * (dpdx(height) * r1 + dpdy(height) * r2);
    pbr.N = normalize(abs(det) * n - gradient);

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
