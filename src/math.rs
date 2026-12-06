use glam::{Vec3, Vec2};

/// Точка на cubesphere: (u,v) в [0,1]^2 грани face_id -> единичный вектор.
pub fn uv_to_sphere(uv: Vec2, face_id: u32) -> Vec3 {
    let u = uv.x * 2.0 - 1.0;
    let v = uv.y * 2.0 - 1.0;

    let (x, y, z) = match face_id {
        0 => (1.0, v, -u),
        1 => (-1.0, v, u),
        2 => (u, 1.0, -v),
        3 => (u, -1.0, v),
        4 => (u, v, 1.0),
        5 => (-u, v, -1.0),
        _ => (1.0, 0.0, 0.0),
    };

    let len = (x * x + y * y + z * z).sqrt();
    Vec3::new(x / len, y / len, z / len)
}

/// murmur3-финализатор. Детерминированный, равномерный.
pub fn hash_u64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^= x >> 33;
    x
}