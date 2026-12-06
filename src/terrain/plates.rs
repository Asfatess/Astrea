//! Детерминированная тектоника: плиты с кинематикой.
//!
//! Площадь коры определяется числом зёрен Вороного, а не радиусом шапки,
//! поэтому радиусы континентальных и океанических плит лежат в одном
//! диапазоне. Горы возникают из относительного движения соседей.

use glam::Vec3;
use crate::math::hash_u64;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PlateGpu {
    /// xyz — единичный центр, w — угловой радиус (рад)
    pub center: [f32; 4],
    /// xyz — единичная тангенциальная скорость, w — 1.0 если кора океаническая
    pub vel:    [f32; 4],
    /// x — базовая высота коры [-1..1]
    pub props:  [f32; 4],
}

/// 12 океанических + 8 континентальных -> ~40 % континентальной коры,
/// после шумового размытия берегов остаётся ~27 % суши.
pub const PLATE_COUNT: usize = 20;

pub fn generate_plates(seed: u64) -> Vec<PlateGpu> {
    let n = PLATE_COUNT;
    let golden = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let mut out = Vec::with_capacity(n);

    let h = |k: u64| -> f32 {
        (hash_u64(seed ^ k) >> 11) as f32 / ((1u64 << 53) as f32)
    };

    for i in 0..n {
        // Равномерное распределение центров (спираль Фибоначчи)
        let u = (i as f32 + 0.5) / n as f32;
        let y = 1.0 - 2.0 * u;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let th = 2.0 * std::f32::consts::PI * (i as f32) / golden;
        let base = Vec3::new(th.cos() * r, y, th.sin() * r);

        let jitter = Vec3::new(
            h(0x11 + i as u64) - 0.5,
            h(0x22 + i as u64) - 0.5,
            h(0x33 + i as u64) - 0.5,
        ) * 0.55;
        let center = (base + jitter).normalize();

        let oceanic = h(0x44 + i as u64) < 0.60;
        // Один диапазон для обоих типов: площадь задаётся числом плит
        let radius = 0.30 + 0.20 * h(0x55 + i as u64);

        // Тангенциальная скорость
        let rv = Vec3::new(
            h(0x77 + i as u64) - 0.5,
            h(0x88 + i as u64) - 0.5,
            h(0x99 + i as u64) - 0.5,
        );
        let mut tang = rv - center * rv.dot(center);
        if tang.length_squared() < 1e-8 {
            tang = center.any_orthonormal_vector();
        }
        let speed = 0.55 + 0.65 * h(0xAA + i as u64);
        let tang = tang.normalize() * speed;

        // Кора центрирована около нуля: порог суши реально работает
        let base_elev = if oceanic {
            -0.78 - 0.22 * h(0xBB + i as u64)
        } else {
            0.06 + 0.24 * h(0xCC + i as u64)
        };

        out.push(PlateGpu {
            center: [center.x, center.y, center.z, radius],
            vel:    [tang.x, tang.y, tang.z, if oceanic { 1.0 } else { 0.0 }],
            props:  [base_elev, 0.0, 0.0, 0.0],
        });
    }

    out
}