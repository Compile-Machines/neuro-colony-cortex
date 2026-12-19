// Ant legs: a tripod gait, as real ants walk (front and back legs of one side move with the
// middle leg of the other). The walking phase arrives per ant in the mesh tag.
#import bevy_pbr::{
    mesh_functions,
    forward_io::{Vertex, VertexOutput},
    view_transformations::position_world_to_clip,
}

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var p = v.position;
    var n = v.normal;
    let leg = v.uv.x;
    if leg >= 0.0 {
        let side = select(1.0, 0.0, leg < 3.0);
        let group = (leg % 3.0 + side) % 2.0;
        let phase = bitcast<f32>(mesh_functions::get_tag(v.instance_index));
        let s = sin(phase + group * 3.14159265);
        let hip = vec3(v.uv_b.x, 0.0, v.uv_b.y);
        let q = p - hip;
        let co = cos(s * 0.45);
        let si = sin(s * 0.45);
        p = vec3(co * q.x - si * q.z, q.y, si * q.x + co * q.z);
        // Lift while swinging forward.
        p.y += max(0.0, -s) * 0.07 * clamp(length(p.xz) / 0.3, 0.0, 1.0);
        p += hip;
        n = vec3(co * n.x - si * n.z, n.y, si * n.x + co * n.z);
    }

    var out: VertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(v.instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(world_from_local, vec4(p, 1.0));
    out.position = position_world_to_clip(out.world_position.xyz);
    out.world_normal = mesh_functions::mesh_normal_local_to_world(n, v.instance_index);
    out.uv = v.uv;
    out.uv_b = v.uv_b;
    out.color = v.color;
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = v.instance_index;
#endif
    return out;
}
