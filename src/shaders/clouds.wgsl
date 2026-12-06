// clouds.wgsl
struct CameraUniform {
    view_proj:  mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir:    vec4<f32>,
    flags:      vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(1) @binding(0) var density_textures: binding_array<texture_2d<f32>>;

const CLOUD_R: f32 = 1.0145;
const SHELL:   f32 = 0.0075;
const PI:      f32 = 3.14159265;

fn auto_face_uv(d: vec3<f32>) -> vec4<f32> {
    let a = abs(d);
    var f = 0u;
    var uv = vec2<f32>(0.5, 0.5);
    if (a.x >= a.y && a.x >= a.z) {
        let s = select(-1.0, 1.0, d.x > 0.0);
        f = select(1u, 0u, d.x > 0.0);
        uv = vec2<f32>(d.z * s * -1.0, d.y) / a.x;
    } else if (a.y >= a.z) {
        let s = select(-1.0, 1.0, d.y > 0.0);
        f = select(3u, 2u, d.y > 0.0);
        uv = vec2<f32>(d.x, d.z * s * -1.0) / a.y;
    } else {
        let s = select(-1.0, 1.0, d.z > 0.0);
        f = select(5u, 4u, d.z > 0.0);
        uv = vec2<f32>(d.x * s, d.y) / a.z;
    }
    return vec4<f32>(uv * 0.5 + 0.5, f32(f), 0.0);
}

/// Билинейная выборка поля облаков: без интерполяции низкая сетка
/// выглядит набором квадратов.
fn cloud_dens(d_in: vec3<f32>) -> f32 {
    let d = normalize(d_in);
    let q = auto_face_uv(d);
    let idx = i32(q.z + 0.5);
    let dims = vec2<f32>(textureDimensions(density_textures[idx]));
    let px = clamp(q.xy, vec2<f32>(0.0), vec2<f32>(1.0)) * dims - 0.5;
    let p0 = floor(px);
    let fr = px - p0;
    let mx = vec2<i32>(dims) - vec2<i32>(1);
    let c00 = clamp(vec2<i32>(p0), vec2<i32>(0), mx);
    let c10 = clamp(vec2<i32>(p0) + vec2<i32>(1, 0), vec2<i32>(0), mx);
    let c01 = clamp(vec2<i32>(p0) + vec2<i32>(0, 1), vec2<i32>(0), mx);
    let c11 = clamp(vec2<i32>(p0) + vec2<i32>(1, 1), vec2<i32>(0), mx);
    let a = textureLoad(density_textures[idx], c00, 0).r;
    let b = textureLoad(density_textures[idx], c10, 0).r;
    let c = textureLoad(density_textures[idx], c01, 0).r;
    let e = textureLoad(density_textures[idx], c11, 0).r;
    return mix(mix(a, b, fr.x), mix(c, e, fr.x), fr.y);
}

fn ray_sphere(o: vec3<f32>, d: vec3<f32>, r: f32) -> vec2<f32> {
    let b = dot(o, d);
    let c = dot(o, o) - r * r;
    let disc = b * b - c;
    if (disc < 0.0) { return vec2<f32>(-1.0, -1.0); }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s);
}

fn phase_m(mu: f32) -> f32 {
    let g = 0.76;
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * mu, 1.5));
}

struct CloudOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> CloudOut {
    var out: CloudOut;
    let pos = normalize(position) * CLOUD_R;
    out.clip_position = camera.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos     = pos;
    return out;
}

@fragment
fn fs_main(in: CloudOut) -> @location(0) vec4<f32> {
    let o  = camera.camera_pos.xyz;
    let rd = normalize(in.world_pos - o);
    let L  = normalize(camera.sun_dir.xyz);

    // тонкий слой: одна точка входа в оболочку, без реймарша
    let hit = ray_sphere(o, rd, CLOUD_R);
    if (hit.y <= 0.0) { discard; }
    let t0 = max(hit.x, 0.0);
    if (hit.y <= t0) { discard; }

    let pr  = normalize(o + rd * t0);
    let raw = cloud_dens(pr);
    if (raw < 0.01) { discard; }

    // яркость наследуется от освещения поверхности под облаком
    let cs    = dot(pr, L);
    let sun_v = smoothstep(-0.08, 0.25, cs);
    let tw    = exp(-pow((cs + 0.01) / 0.09, 2.0));   // узкая полоса сумерек

    // самозатенение: накопление плотности к солнцу
    var occ = 0.0;
    for (var j = 1; j <= 3; j = j + 1) {
        occ += cloud_dens(pr + L * (f32(j) * 0.004));
    }
    let light = exp(-occ * 0.75);

    // чисто-белая полупрозрачная пелена; ночная сторона почти чёрная
    let alpha = clamp(smoothstep(0.02, 0.85, raw) * 1.15, 0.0, 1.0);
    let amb   = 0.006 + 0.05 * tw * (1.0 - sun_v);
    var col = vec3<f32>(1.00, 0.99, 0.97) * (amb + sun_v * (0.30 + 0.70 * light));
    // закатный оттенок на терминаторе
    col = mix(col, vec3<f32>(1.00, 0.62, 0.40), tw * 0.35 * (1.0 - sun_v));
    // слабое переднее рассеяние у солнца
    col += vec3<f32>(0.9, 0.95, 1.0) * 0.10 * pow(max(dot(rd, L), 0.0), 8.0) * sun_v;

    return vec4<f32>(col * alpha, alpha);
}
