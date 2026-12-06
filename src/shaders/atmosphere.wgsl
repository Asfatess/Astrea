// atmosphere.wgsl
struct CameraUniform {
    view_proj:  mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir:    vec4<f32>,
    flags:      vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;

const R_PLANET: f32 = 1.0;
const R_ATMO:   f32 = 1.030;
const H_R:      f32 = 0.0016;              // высота шкалы Релея (~10 км)
const H_M:      f32 = 0.0005;              // аэрозоли (~3 км)
// вертикальные оптические толщи Земли: Релей ~(0.045, 0.10, 0.23), аэрозоль ~0.03
const TAU_R:    vec3<f32> = vec3<f32>(0.045, 0.100, 0.230);
const TAU_M:    f32 = 0.030;
// освещённость при солнце: Lambert-поверхность с albedo ~0.8 даёт ~1
const E_SUN:    f32 = 3.0;
const SUN_COLOR: vec3<f32> = vec3<f32>(1.00, 0.98, 0.95);
const PI: f32 = 3.14159265;

fn ray_sphere(o: vec3<f32>, d: vec3<f32>, r: f32) -> vec2<f32> {
    let b = dot(o, d);
    let c = dot(o, o) - r * r;
    let disc = b * b - c;
    if (disc < 0.0) { return vec2<f32>(-1.0, -1.0); }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s);
}

/// Относительная воздушная масса по Кастену–Янгу.
fn airmass(cos_z: f32) -> f32 {
    let cz  = max(cos_z, 0.0005);
    let deg = degrees(acos(clamp(cz, -1.0, 1.0)));
    return min(1.0 / (cz + 0.50572 * pow(deg + 6.07995, -1.6364)), 42.0);
}

fn phase_r(mu: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + mu * mu); }

fn phase_m(mu: f32) -> f32 {
    let g = 0.78;
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * mu, 1.5));
}

struct AtmoOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> AtmoOut {
    var out: AtmoOut;
    let pos = normalize(position) * R_ATMO;
    out.clip_position = camera.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos     = pos;
    return out;
}

@fragment
fn fs_main(in: AtmoOut) -> @location(0) vec4<f32> {
    let o  = camera.camera_pos.xyz;
    let rd = normalize(in.world_pos - o);
    let L  = normalize(camera.sun_dir.xyz);

    let hit = ray_sphere(o, rd, R_ATMO);
    if (hit.y <= 0.0) { discard; }

    let t0 = max(hit.x, 0.0);
    var t1 = hit.y;

    // планета перекрывает дальнюю часть пути
    let rs = ray_sphere(o, rd, R_PLANET);
    if (rs.x > 0.0) { t1 = min(t1, rs.x); }
    if (t1 <= t0) { discard; }

    // точка наименьшей высоты на пути: у поверхности — точка падения,
    // у лимба — точка наибольшего сближения с центром
    let tc   = clamp(-dot(o, rd), t0, t1);
    let pmin = o + rd * tc;
    let rmin = max(length(pmin), R_PLANET);
    let hmin = max(rmin - R_PLANET, 0.0);
    let up   = normalize(pmin);

    // луч всегда идёт внутрь: |cos| верен и для падающего, и для касательного
    let cos_v = clamp(abs(dot(rd, up)), 0.0, 1.0);
    let cos_s = clamp(dot(up, L), -1.0, 1.0);

    let dR = exp(-hmin / H_R);
    let dM = exp(-hmin / H_M);

    // оптическая толща до глаза; у лимба путь в ~40 раз длиннее вертикали
    let tauR = TAU_R * dR * airmass(cos_v);
    let tauM = TAU_M * dM * airmass(cos_v);

    // свет солнца до этой точки воздуха: на терминаторе синий гаснет, остаётся красный
    let sunR = TAU_R * dR * airmass(cos_s);
    let sunM = TAU_M * dM * airmass(cos_s);
    let t_sun = exp(-(sunR + vec3<f32>(sunM)));

    // воздух освещён тогда же, когда и поверхность под ним
    let vis = smoothstep(-0.07, 0.06, cos_s);

    let Tv = exp(-(tauR + vec3<f32>(tauM)));
    let mu = dot(rd, L);

    var col = SUN_COLOR * t_sun * vis * E_SUN
            * ((1.0 - Tv) * phase_r(mu)
             + vec3<f32>(1.0) * (1.0 - exp(-tauM)) * phase_m(mu));

    return vec4<f32>(col, 1.0);
}
