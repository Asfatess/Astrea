// render.wgsl

struct CameraUniform {
    view_proj:  mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir:    vec4<f32>,
    flags:      vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(1) @binding(0) var height_textures: binding_array<texture_2d<f32>>;
@group(1) @binding(1) var density_textures: binding_array<texture_2d<f32>>;

const SEA_LEVEL:  f32 = 0.500;
const LAND_AMP:   f32 = 0.440;
const OCEAN_AMP:  f32 = 0.440;

const HEIGHT_SCALE: f32 = 0.022;
const BUMP_GAIN:    f32 = 3.10;
const SUN_GAIN:     f32 = 2.40;
const AMBIENT:      f32 = 0.010;

// ---------------------------------------------------------------- выборка
fn unpack_h(t: vec4<f32>) -> f32 {
    let lo = floor(t.r * 255.0 + 0.5);
    let hi = floor(t.g * 255.0 + 0.5);
    return (hi * 256.0 + lo) / 65535.0;
}

struct SurfSample {
    h:     f32,
    temp:  f32,
    moist: f32,
};

fn fetch_texel(idx: i32, c: vec2<i32>) -> SurfSample {
    let t = textureLoad(height_textures[idx], c, 0);
    var s: SurfSample;
    s.h     = unpack_h(t);
    s.temp  = t.b;
    s.moist = t.a;
    return s;
}

fn sample_surface(idx: i32, uv: vec2<f32>) -> SurfSample {
    let dims = vec2<f32>(textureDimensions(height_textures[idx]));
    let px   = uv * dims - 0.5;
    let p0   = floor(px);
    let f    = px - p0;
    let mx   = vec2<i32>(dims) - vec2<i32>(1);

    let c00 = clamp(vec2<i32>(p0),                   vec2<i32>(0), mx);
    let c10 = clamp(vec2<i32>(p0) + vec2<i32>(1, 0), vec2<i32>(0), mx);
    let c01 = clamp(vec2<i32>(p0) + vec2<i32>(0, 1), vec2<i32>(0), mx);
    let c11 = clamp(vec2<i32>(p0) + vec2<i32>(1, 1), vec2<i32>(0), mx);

    let a = fetch_texel(idx, c00);
    let b = fetch_texel(idx, c10);
    let c = fetch_texel(idx, c01);
    let d = fetch_texel(idx, c11);

    var s: SurfSample;
    s.h     = mix(mix(a.h,     b.h,     f.x), mix(c.h,     d.h,     f.x), f.y);
    s.temp  = mix(mix(a.temp,  b.temp,  f.x), mix(c.temp,  d.temp,  f.x), f.y);
    s.moist = mix(mix(a.moist, b.moist, f.x), mix(c.moist, d.moist, f.x), f.y);
    return s;
}

fn sample_h(idx: i32, uv: vec2<f32>) -> f32 {
    return sample_surface(idx, uv).h;
}

// аналитическое отображение грани (нужно для тангентов)
fn uv_to_sphere_w(uv: vec2<f32>, face_id: u32) -> vec3<f32> {
    let u = uv.x * 2.0 - 1.0;
    let v = uv.y * 2.0 - 1.0;
    var pos = vec3<f32>(1.0, 0.0, 0.0);
    switch face_id {
        case 0u: { pos = vec3<f32>( 1.0,  v, -u); }
        case 1u: { pos = vec3<f32>(-1.0,  v,  u); }
        case 2u: { pos = vec3<f32>(   u, 1.0, -v); }
        case 3u: { pos = vec3<f32>(   u,-1.0,  v); }
        case 4u: { pos = vec3<f32>(   u,  v, 1.0); }
        case 5u: { pos = vec3<f32>(  -u,  v,-1.0); }
        default: { pos = vec3<f32>(1.0, 0.0, 0.0); }
    }
    return normalize(pos);
}

/// Нормаль поверхности из градиента карты высот.
/// Шаблон фиксированный (шаг текселя), поэтому результат не зависит от
/// экранных производных: артефактов на плоских участках и на обратной
/// стороне планеты не возникает.
fn surf_normal(idx: i32, uv: vec2<f32>, face: u32, geo_n: vec3<f32>, h0: f32) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(height_textures[idx]));
    let eps  = 1.0 / dims;

    let hu = sample_h(idx, uv + vec2<f32>(eps.x, 0.0));
    let hv = sample_h(idx, uv + vec2<f32>(0.0, eps.y));

    let dhu = (hu - h0) / eps.x;   // d(h)/d(u)
    let dhv = (hv - h0) / eps.y;

    // Аналитическое продолжение отображения за край грани — корректный тангент
    let pu = uv_to_sphere_w(uv + vec2<f32>(eps.x, 0.0), face);
    let pv = uv_to_sphere_w(uv + vec2<f32>(0.0, eps.y), face);
    let Tu = (pu - geo_n) / eps.x;
    let Tv = (pv - geo_n) / eps.y;

    let su = dhu * HEIGHT_SCALE * BUMP_GAIN;
    let sv = dhv * HEIGHT_SCALE * BUMP_GAIN;

    var nraw = cross(Tu + geo_n * su, Tv + geo_n * sv);
    if (dot(nraw, geo_n) < 0.0) { nraw = -nraw; }
    return normalize(nraw);
}

// ---------------------------------------------------------------- шум покрова
fn hash33(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q = q + vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    q = q + vec3<f32>(dot(q, q.zxy + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}

fn vnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash33(i);
    let n100 = hash33(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash33(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash33(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash33(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash33(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash33(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash33(i + vec3<f32>(1.0, 1.0, 1.0));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
               mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}

// ---- тени облаков на поверхности ----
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

fn cloud_texel(idx: i32, uv: vec2<f32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(density_textures[idx]));
    let c = clamp(vec2<i32>(floor(uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(density_textures[idx], c, 0).r;
}

/// Билинейная выборка поля облаков (сглаживает сетку в тенях)
fn cloud_dens_bilin(d: vec3<f32>) -> f32 {
    let q = auto_face_uv(normalize(d));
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
    let a = cloud_texel(idx, vec2<f32>(c00) + vec2<f32>(0.5));
    let b = cloud_texel(idx, vec2<f32>(c10) + vec2<f32>(0.5));
    let c = cloud_texel(idx, vec2<f32>(c01) + vec2<f32>(0.5));
    let e = cloud_texel(idx, vec2<f32>(c11) + vec2<f32>(0.5));
    return mix(mix(a, b, fr.x), mix(c, e, fr.x), fr.y);
}

fn cloud_shadow(d: vec3<f32>, L: vec3<f32>) -> f32 {
    var s = cloud_dens_bilin(d);
    for (var i = 1; i <= 3; i = i + 1) {
        s = max(s, cloud_dens_bilin(d + L * (f32(i) * 0.006)));
    }
    return smoothstep(0.15, 0.75, s);
}

// ---------------------------------------------------------------- палитры
fn srgb2lin(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn sea_albedo(depth: f32, temp: f32) -> vec3<f32> {
    // глубокий синий открытого океана, бирюза у берега — как на спутниковых фото
    var c = mix(vec3<f32>(0.030, 0.170, 0.240),
                vec3<f32>(0.010, 0.070, 0.180),
                smoothstep(0.0, 0.10, depth));
    c = mix(c, vec3<f32>(0.005, 0.028, 0.100), smoothstep(0.10, 0.65, depth));
    c = mix(c * vec3<f32>(0.92, 1.02, 1.00), c, smoothstep(0.10, 0.50, temp));
    return c;
}

fn land_albedo(elev: f32, temp: f32, moist: f32, slope: f32, lat: f32, cover: f32) -> vec3<f32> {
    let wet = smoothstep(0.30, 0.70, moist);

    // холодные пояса
    let tundra = mix(vec3<f32>(0.42, 0.39, 0.31), vec3<f32>(0.28, 0.32, 0.24), wet);
    let boreal = mix(vec3<f32>(0.30, 0.29, 0.20), vec3<f32>(0.12, 0.19, 0.13), wet);
    // умеренные
    let steppe = vec3<f32>(0.50, 0.44, 0.27);
    let forest = mix(vec3<f32>(0.24, 0.31, 0.15), vec3<f32>(0.13, 0.22, 0.12), wet);
    // жаркие
    let desert  = vec3<f32>(0.76, 0.61, 0.40);
    let savanna = vec3<f32>(0.47, 0.42, 0.22);
    let jungle  = vec3<f32>(0.09, 0.22, 0.09);

    var c: vec3<f32>;
    if (temp < 0.26) {
        c = tundra;
    } else if (temp < 0.46) {
        c = mix(tundra, boreal, smoothstep(0.24, 0.44, temp));
    } else if (temp < 0.70) {
        c = mix(steppe, forest, wet);
    } else {
        c = mix(desert, mix(savanna, jungle, smoothstep(0.40, 0.85, moist)),
                smoothstep(0.16, 0.52, moist));
    }

    // обнажённые породы на склонах
    c = mix(c, vec3<f32>(0.33, 0.30, 0.27), smoothstep(0.16, 0.52, slope) * 0.78);
    // скалы и осыпи на высоте
    c = mix(c, vec3<f32>(0.36, 0.33, 0.30), smoothstep(0.72, 0.92, elev) * 0.55);

    // снег: высоко И холодно, линия опускается к полюсам
    let polar    = smoothstep(0.30, 0.92, lat);
    let snowline = mix(1.02, 0.22, polar);
    let coldness = 1.0 - smoothstep(0.18, 0.44, temp);
    let snow = smoothstep(snowline - 0.06, snowline + 0.10, elev) * (0.35 + 0.65 * coldness);
    c = mix(c, vec3<f32>(0.93, 0.95, 0.98), clamp(snow, 0.0, 1.0));

    // полярные ледники
    let ice = smoothstep(0.80, 0.95, lat) * (1.0 - smoothstep(0.04, 0.20, temp));
    c = mix(c, vec3<f32>(0.90, 0.93, 0.97), ice);

    // фактура покрова (специфика биома)
    let amp = mix(0.10, 0.26, smoothstep(0.40, 0.85, moist));   // лес зернистее пустыни
    c = c * (1.0 - amp * 0.5 + amp * cover);

    return c;
}

// ---------------------------------------------------------------- вершины
struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal:   vec3<f32>,
    @location(2) uv:       vec2<f32>,
    @location(3) face_id:  u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv:        vec2<f32>,
    @location(2) @interpolate(flat) face_id: u32,
};

@vertex
fn vs_main(v: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let idx = i32(v.face_id);
    let s   = sample_surface(idx, v.uv);
    let d   = max(s.h - SEA_LEVEL, 0.0);
    let pos = v.position * (1.0 + d * HEIGHT_SCALE);

    out.clip_position = camera.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos     = pos;
    out.uv            = v.uv;
    out.face_id       = v.face_id;
    return out;
}

// ---------------------------------------------------------------- пиксель
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let idx   = i32(in.face_id);
    let s     = sample_surface(idx, in.uv);
    let geo_n = normalize(in.world_pos);

    if (camera.flags.x > 0.5) {
        let g = clamp(s.temp, 0.0, 1.0);
        return vec4<f32>(vec3<f32>(g), 1.0);
    }

    let L = normalize(camera.sun_dir.xyz);
    let V = normalize(camera.camera_pos.xyz - in.world_pos);

    let ndv_g = clamp(dot(geo_n, V), 0.0, 1.0);
    let ndl_g = dot(geo_n, L);

    // маска рельефа: только видимый фронт и только освещённая зона
    let front = smoothstep(0.04, 0.28, ndv_g);
    let lit_m = smoothstep(-0.06, 0.26, ndl_g);
    let bmask = front * lit_m;

    let n_b = surf_normal(idx, in.uv, in.face_id, geo_n, s.h);
    let n   = normalize(mix(geo_n, n_b, bmask));

    let is_water = 1.0 - smoothstep(SEA_LEVEL - 0.0015, SEA_LEVEL + 0.0015, s.h);
    let elev     = clamp((s.h - SEA_LEVEL) / LAND_AMP, 0.0, 1.0);
    let depth    = clamp((SEA_LEVEL - s.h) / OCEAN_AMP, 0.0, 1.0);
    let lat      = abs(geo_n.y);
    let slope    = (1.0 - clamp(dot(n, geo_n), 0.0, 1.0)) * bmask;

    let cover = vnoise3(geo_n * 190.0) * 0.6 + vnoise3(geo_n * 620.0) * 0.4;

    var land_a = srgb2lin(land_albedo(elev, s.temp, s.moist, slope, lat, cover));
    var sea_a  = srgb2lin(sea_albedo(depth, s.temp));

    // дрейфующий морской лёд
    let sea_ice = smoothstep(0.80, 0.94, lat) * (1.0 - smoothstep(0.03, 0.18, s.temp));
    sea_a = mix(sea_a, srgb2lin(vec3<f32>(0.86, 0.90, 0.95)), sea_ice);

    // ---- освещение: матовое, без выжигания ----
    let sun = smoothstep(-0.10, 0.22, ndl_g);
    let cshadow = cloud_shadow(geo_n, L) * 0.55 * sun;
    let ndl  = max(dot(n, L), 0.0);
    let diff = (1.0 - exp(-SUN_GAIN * ndl * sun)) * (1.0 - cshadow);
    let amb  = AMBIENT + 0.008 * sun;

    let fres = 0.02 + 0.28 * pow(1.0 - ndv_g, 5.0);

    let H   = normalize(L + V);
    let ndh = max(dot(n, H), 0.0);
    let spec = pow(ndh, 34.0) * 0.35 * smoothstep(0.0, 0.35, ndl_g);

    let lit_land  = land_a * (diff + amb);
    let lit_water = sea_a * (diff * 0.92 + amb)
                  + vec3<f32>(0.10, 0.20, 0.38) * fres * (0.10 + 0.90 * sun)
                  + vec3<f32>(1.00, 0.94, 0.84) * spec;

    var col = mix(lit_land, lit_water, is_water);

    // ---- сумерки: узкая и слабая полоса у терминатора ----
    let q    = (ndl_g + 0.010) / 0.050;
    let tw   = exp(-q * q) * smoothstep(-0.14, -0.02, ndl_g);
    let rim  = pow(1.0 - ndv_g, 2.0);
    col += vec3<f32>(1.00, 0.36, 0.10) * tw * (0.20 + 0.80 * rim) * 0.085 * front;

    // голубой лимб слабый: основной ободок даёт проход атмосферы
    let limb = pow(1.0 - ndv_g, 3.2) * smoothstep(-0.25, 0.40, ndl_g);
    col += vec3<f32>(0.12, 0.30, 0.68) * limb * 0.05;

    return vec4<f32>(col, 1.0);
}