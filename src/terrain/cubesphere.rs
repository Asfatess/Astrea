use bytemuck::{Pod, Zeroable};
use crate::math::uv_to_sphere;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub face_id: u32,
    pub _pad: u32,
}

pub fn generate_cubesphere_geometry(res: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for face in 0..6u32 {
        let start_idx = vertices.len() as u32;

        for y in 0..=res {
            for x in 0..=res {
                let u = x as f32 / res as f32;
                let v = y as f32 / res as f32;
                let pos = uv_to_sphere(glam::vec2(u, v), face);

                vertices.push(Vertex {
                    position: pos.into(),
                    normal: pos.into(),
                    uv: [u, v],
                    face_id: face,
                    _pad: 0,
                });
            }
        }

        for y in 0..res {
            for x in 0..res {
                let i0 = start_idx + y * (res + 1) + x;
                let i1 = i0 + 1;
                let i2 = i0 + (res + 1);
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }
    }

    (vertices, indices)
}