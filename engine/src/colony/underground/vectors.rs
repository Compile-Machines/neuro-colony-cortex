//! Small 3D vector maths for bodies walking on any surface.

pub(crate) type V3 = [f32; 3];

#[inline]
pub(crate) fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
pub(crate) fn add(a: V3, b: V3, k: f32) -> V3 {
    [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k]
}

#[inline]
pub(super) fn norm(a: V3) -> Option<V3> {
    let l = dot(a, a).sqrt();
    (l > 1e-5).then(|| [a[0] / l, a[1] / l, a[2] / l])
}

/// `h` turned by `angle` around the unit axis `up` (Rodrigues).
pub(super) fn rotate(h: V3, up: V3, angle: f32) -> V3 {
    let (c, s) = (libm::cosf(angle), libm::sinf(angle));
    let k = cross(up, h);
    let d = dot(up, h) * (1.0 - c);
    [h[0] * c + k[0] * s + up[0] * d, h[1] * c + k[1] * s + up[1] * d, h[2] * c + k[2] * s + up[2] * d]
}

/// `h` flattened onto the surface whose normal is `up`, as a unit vector.
pub(super) fn tangent(h: V3, up: V3) -> V3 {
    norm(add(h, up, -dot(up, h))).unwrap_or_else(|| {
        let other = if up[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
        norm(cross(up, other)).unwrap_or([1.0, 0.0, 0.0])
    })
}
