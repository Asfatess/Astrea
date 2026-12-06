// cloud_compute.wgsl

struct CloudParams {
    time:       f32,
    resolution: u32,
    face_id:    u32,
    seed:       u32,
};

@group(0) @binding(0) var<uniform> params: CloudParams;
@group(0) @binding(1) var out_map: texture_storage_2d<rgba8unorm, write>;

// ---------------------------------------------------------------- шум
fn hash_u32(x_in: u32) -> u32 {
    var h = x_in;
    h = (h ^ 61u) ^ (h >> 16u);
    h = h * 9u;
    h = h ^ (h >> 4u);
    h = h * 0x27d4eb2du;
    h = h ^ (h >> 15u);
    return h;
}

fn rand(k: u32) -> f32 {
    return f32(hash_u32(k) & 0xFFFFFFu) / 16777215.0;
}

fn grad3(ix: i32, iy: i32, iz: i32, fx: f32, fy: f32, fz: f32, seed: u32) -> f32 {
    var h = seed;
    h = h ^ (bitcast<u32>(ix) * 73856093u);
    h = h ^ (bitcast<u32>(iy) * 19349663u);
    h = h ^ (bitcast<u32>(iz) * 83492791u);
    h = hash_u32(h);
    let gi = h % 12u;
    var g = vec3<f32>(0.0, -1.0, -1.0);
    switch gi {
        case 0u:  { g = vec3<f32>( 1.0,  1.0,  0.0); }
        case 1u:  { g = vec3<f32>(-1.0,  1.0,  0.0); }
        case 2u:  { g = vec3<f32>( 1.0, -1.0,  0.0); }
        case 3u:  { g = vec3<f32>(-1.0, -1.0,  0.0); }
        case 4u:  { g = vec3<f32>( 1.0,  0.0,  1.0); }
        case 5u:  { g = vec3<f32>(-1.0,  0.0,  1.0); }
        case 6u:  { g = vec3<f32>( 1.0,  0.0, -1.0); }
        case 7u:  { g = vec3<f32>(-1.0,  0.0, -1.0); }
        case 8u:  { g = vec3<f32>( 0.0,  1.0,  1.0); }
        case 9u:  { g = vec3<f32>( 0.0, -1.0,  1.0); }
        case 10u: { g = vec3<f32>( 0.0,  1.0, -1.0); }
        default:  { g = vec3<f32>( 0.0, -1.0, -1.0); }
    }
    return g.x * fx + g.y * fy + g.z * fz;
}

fn fade(t: f32) -> f32 { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

fn perlin3(p: vec3<f32>, seed: u32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = vec3<f32>(fade(f.x), fade(f.y), fade(f.z));
    let n000 = grad3(i.x,   i.y,   i.z,   f.x,       f.y,       f.z,       seed);
    let n100 = grad3(i.x+1, i.y,   i.z,   f.x - 1.0, f.y,       f.z,       seed);
    let n010 = grad3(i.x,   i.y+1, i.z,   f.x,       f.y - 1.0, f.z,       seed);
    let n110 = grad3(i.x+1, i.y+1, i.z,   f.x - 1.0, f.y - 1.0, f.z,       seed);
    let n001 = grad3(i.x,   i.y,   i.z+1, f.x,       f.y,       f.z - 1.0, seed);
    let n101 = grad3(i.x+1, i.y,   i.z+1, f.x - 1.0, f.y,       f.z - 1.0, seed);
    let n011 = grad3(i.x,   i.y+1, i.z+1, f.x,       f.y - 1.0, f.z - 1.0, seed);
    let n111 = grad3(i.x+1, i.y+1, i.z+1, f.x - 1.0, f.y - 1.0, f.z - 1.0, seed);
    let x00 = mix(n000, n100, u.x);
    let x10 = mix(n010, n110, u.x);
    let x01 = mix(n001, n101, u.x);
    let x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn fbm(p_in: vec3<f32>, octaves: i32, lac: f32, gain: f32, seed: u32) -> f32 {
    var p = p_in;
    var amp = 1.0;
    var sum = 0.0;
    var norm = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        sum  = sum  + amp * perlin3(p, seed + u32(i) * 131u);
        norm = norm + amp;
        p    = p * lac;
        amp  = amp * gain;
    }
    return sum / max(norm, 1e-6);
}

fn fbm3(p: vec3<f32>, octaves: i32, seed: u32) -> vec3<f32> {
    return vec3<f32>(
        fbm(p,                   octaves, 2.0, 0.5, seed ^ 0x111u),
        fbm(p + vec3<f32>(31.7,  5.3, 17.9), octaves, 2.0, 0.5, seed ^ 0x222u),
        fbm(p + vec3<f32>(11.1, 47.3,  2.9), octaves, 2.0, 0.5, seed ^ 0x333u));
}

fn uv_to_sphere(uv: vec2<f32>, face_id: u32) -> vec3<f32> {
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

// ---------------------------------------------------------------- циклоны
/// Центр шторма i: широты 0.45..1.0 рад (умеренные/субполярные), медленный дрейф по долготе.
fn vortex_center(i: i32, t: f32) -> vec3<f32> {
    let k = u32(i) * 977u + 0x5100u;
    let lat = (0.45 + 0.55 * rand(k + 1u)) * select(-1.0, 1.0, rand(k + 2u) > 0.5);
    let lon = 6.2831853 * rand(k + 3u) + 0.004 * t;
    return vec3<f32>(cos(lat) * cos(lon), sin(lat), cos(lat) * sin(lon));
}

/// Закрутка домена вокруг центра: угол убывает по Гауссу, получается спираль.
fn vortex(d: vec3<f32>, c: vec3<f32>, strength: f32, radius: f32) -> vec3<f32> {
    let k   = cross(c, d);
    let sl  = length(k);
    let ang = atan2(sl, clamp(dot(c, d), -1.0, 1.0));
    if (ang > radius * 2.6 || sl < 1e-4) { return d; }
    let r    = ang / radius;
    let th   = strength * exp(-r * r);
    let axis = k / sl;
    return normalize(d * cos(th) + axis * sin(th));
}

/// Широтный пояс покрытия: ITCZ, сухие субтропики, штормовые широты, полярный стратус.
fn belt(al: f32) -> f32 {
    let itcz  = 1.0 - smoothstep(0.06, 0.20, al);
    let dry   = smoothstep(0.16, 0.30, al) * (1.0 - smoothstep(0.38, 0.52, al));
    let storm = smoothstep(0.45, 0.70, al);
    return clamp(0.52 + 0.20 * itcz - 0.24 * dry + 0.22 * storm, 0.0, 1.0);
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.resolution || id.y >= params.resolution) { return; }

    let u = (f32(id.x) + 0.5) / f32(params.resolution);
    let v = (f32(id.y) + 0.5) / f32(params.resolution);
    let p = uv_to_sphere(vec2<f32>(u, v), params.face_id);
    let t = params.time;
    let s = params.seed;

    // --- зональный ветер: перенос домена вокруг оси планеты
    let lat   = asin(clamp(p.y, -1.0, 1.0));
    let speed = 0.020 * cos(lat) * (0.35 + 0.65 * cos(lat * 3.0));
    let a  = speed * t;
    let ca = cos(a);
    let sa = sin(a);
    var q  = vec3<f32>(ca * p.x + sa * p.z, p.y, -sa * p.x + ca * p.z);

    // --- циклоны умеренных широт: спирали и фронтальные изгибы
    for (var i = 0; i < 12; i = i + 1) {
        let k  = u32(i) * 977u + 0x5100u;
        let c  = vortex_center(i, t);
        let am = (1.7 + 1.3 * rand(k + 4u)) * (0.75 + 0.25 * sin(t * 0.25 + rand(k + 5u) * 6.2831853));
        q = vortex(q, c, am * select(-1.0, 1.0, c.y > 0.0), 0.105);
    }

    // --- турбулентность: крупный и мезо-варп с медленной эволюцией
    let w1 = fbm3(q * 2.3 + vec3<f32>(t * 0.045, 0.0, t * 0.030), 3, s);
    var d  = normalize(q + w1 * 0.22);
    let w2 = fbm3(d * 9.0 - vec3<f32>(0.0, t * 0.038, 0.0), 2, s ^ 0x700u);
    d = normalize(d + w2 * 0.035);

    // --- широта и тропическое растяжение вдоль пассатов («облачные улицы»)
    let al   = abs(asin(clamp(d.y, -1.0, 1.0)));
    let trop = 1.0 - smoothstep(0.18, 0.42, al);
    let polar = smoothstep(1.02, 1.30, al);
    let de   = vec3<f32>(d.x, d.y * mix(1.0, 2.6, trop), d.z);

    // --- слой 1: синоптические системы
    let sys = fbm(d * 3.0, 4, 2.0, 0.55, s ^ 0xC10u);
    // --- слой 2: кучевые поля ~280 км (частота 23 на радиус планеты)
    let puff = clamp(abs(perlin3(de * 23.0 + sys * 2.0, s ^ 0xC20u)) * 2.2, 0.0, 1.0);
    // --- слой 3: зернистость
    let grain = fbm(de * 80.0, 2, 2.0, 0.5, s ^ 0xC30u);
    // --- слой 4: перистые волокна, вытянутые по долготе
    let cirr = fbm(vec3<f32>(d.x, d.y * 3.5, d.z) * 14.0, 3, 2.0, 0.5, s ^ 0xC40u);

    // мезо-структура сильнее в тропиках и субтропиках
    let meso = mix(0.55, 1.0, 1.0 - smoothstep(0.55, 1.05, al));

    var raw = sys * 2.2
            + (puff - 0.42) * 0.85 * meso
            + grain * 0.55 * (1.0 - polar * 0.8)
            + cirr * 0.35
            + (belt(al) - 0.55) * 1.3;

    // полярный стратус: ровные полотна вместо конвективных полей
    raw = mix(raw, sys * 2.2 + 0.12 + cirr * 0.5, polar * 0.7);

    let dens = smoothstep(0.05, 0.72, raw);

    textureStore(out_map, vec2<i32>(id.xy), vec4<f32>(clamp(dens, 0.0, 1.0), 0.0, 0.0, 1.0));
}
