// terrain_compute.wgsl

struct Params {
    seed:       u32,
    resolution: u32,
    face_id:    u32,
    debug:      u32,
};

struct Plate {
    center: vec4<f32>,   // xyz — центр, w — угловой радиус
    vel:    vec4<f32>,   // xyz — единичная скорость, w — океаничность
    props:  vec4<f32>,   // x — базовая высота коры
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var height_map: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<storage, read> plates: array<Plate>;

// ---------------------------------------------------------------- калибровка
const SEA_LEVEL: f32 = 0.500;
const LAND_AMP:  f32 = 0.440;
const OCEAN_AMP: f32 = 0.440;
const LAND_THR:  f32 = 0.000;

// ---------------------------------------------------------------- хеш и шум
fn hash_u32(x_in: u32) -> u32 {
    var h = x_in;
    h = (h ^ 61u) ^ (h >> 16u);
    h = h * 9u;
    h = h ^ (h >> 4u);
    h = h * 0x27d4eb2du;
    h = h ^ (h >> 15u);
    return h;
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

fn ridged(p_in: vec3<f32>, octaves: i32, seed: u32) -> f32 {
    var p = p_in;
    var amp = 1.0;
    var sum = 0.0;
    var norm = 0.0;
    var prev = 1.0;
    for (var i = 0; i < octaves; i = i + 1) {
        var n = 1.0 - abs(perlin3(p, seed + u32(i) * 197u) * 2.0);
        n = n * n;
        sum  = sum  + n * amp * prev;
        norm = norm + amp;
        prev = n;
        p    = p * 2.07;
        amp  = amp * 0.5;
    }
    return sum / max(norm, 1e-6);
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

// ---------------------------------------------------------------- тектоника
struct PlateField {
    cont:   f32,   // базовая высота коры
    orogen: f32,   // амплитуда горного пояса (мягко ограничена 0..1)
    trench: f32,   // глубина желоба
    rift:   f32,   // спрединговый хребет (может быть < 0)
};

fn plate_field(p: vec3<f32>) -> PlateField {
    var d1 = 1e9;
    var d2 = 1e9;
    var i1 = 0u;
    var i2 = 0u;

    let n = arrayLength(&plates);
    for (var i = 0u; i < n; i = i + 1u) {
        let c   = plates[i].center;
        let ca  = clamp(dot(p, c.xyz), -1.0, 1.0);
        let ang = sqrt(2.0 * max(1.0 - ca, 0.0));   // угловое расстояние, без acos
        let d   = ang - c.w;
        if (d < d1) {
            d2 = d1; i2 = i1;
            d1 = d;  i1 = i;
        } else if (d < d2) {
            d2 = d; i2 = i;
        }
    }

    let A = plates[i1];
    let B = plates[i2];

    let db = max(d2 - d1, 0.0) * 0.5;   // половина расстояния до границы

    // чья сторона (плавно, без разрыва производной)
    let side = smoothstep(-0.05, 0.05, dot(p, B.center.xyz) - dot(p, A.center.xyz));

    // кора через границу
    let cont = mix(A.props.x, B.props.x, side);

    // скорость сближения вдоль нормали к границе
    let dirAB = normalize(B.center.xyz - A.center.xyz + vec3<f32>(1e-6, 0.0, 0.0));
    let conv  = clamp((dot(A.vel.xyz, dirAB) - dot(B.vel.xyz, dirAB)) * 1.1, -1.0, 1.0);

    let oA = A.vel.w;
    let oB = B.vel.w;

    let coll   = (1.0 - oA) * (1.0 - oB) * max(conv, 0.0);   // континент × континент
    let subA   = oA * (1.0 - oB) * max(conv, 0.0);           // океан слева
    let subB   = (1.0 - oA) * oB * max(conv, 0.0);           // океан справа
    let spread = oA * oB * max(-conv, 0.0);                  // спрединг
    let riftz  = (1.0 - oA) * (1.0 - oB) * max(-conv, 0.0);  // континентальный рифт

    // профили поперёк границы
    let qb = db / 0.028; let belt  = exp(-qb * qb);          // узкий пояс (~180 км)
    let qp = db / 0.100; let plat  = exp(-qp * qp);           // плато вокруг пояса
    let qt = db / 0.018; let beltT = exp(-qt * qt);           // желоб
    let qa = (db - 0.050) / 0.028; let arc = exp(-qa * qa);   // дуга в глубине
    let qr = db / 0.090; let ridgeP = exp(-qr * qr);          // срединный хребет

    // --- орогенез: мягкое насыщение вместо суммы гауссиан ---
    let arcMask = subA * side + subB * (1.0 - side);
    let o_raw = coll * (belt * 1.00 + plat * 0.30)
              + arcMask * arc * 0.55
              + spread * belt * 0.20;
    let orogen = 1.0 - exp(-o_raw * 1.40);

    // --- желоб на океанической стороне ---
    let trench = (subA * (1.0 - side) + subB * side) * beltT;

    // --- спрединг поднимает дно, континентальный рифт опускает ---
    let rift = spread * ridgeP * 0.90 - riftz * ridgeP * 0.40;

    // --- утолщение коры в зоне коллизии ---
    let cont2 = cont + coll * 0.16 * belt;

    var f: PlateField;
    f.cont   = cont2;
    f.orogen = orogen;
    f.trench = trench;
    f.rift   = rift;
    return f;
}

// ---------------------------------------------------------------- климат
/// Широтная составляющая влажности.
/// Экватор сухой (по заданию), влажные тропики, умеренный пояс, полярная пустыня.
fn latitude_moisture(lat: f32) -> f32 {
    let eq_dry = 1.0 - smoothstep(0.02, 0.22, lat);
    let trop   = smoothstep(0.16, 0.38, lat) * (1.0 - smoothstep(0.46, 0.62, lat));
    let temper = smoothstep(0.46, 0.66, lat) * (1.0 - smoothstep(0.84, 0.97, lat));
    let polar  = smoothstep(0.88, 1.00, lat);
    return clamp(0.20 + 0.80 * trop + 0.55 * temper - 0.16 * eq_dry - 0.28 * polar,
                 0.0, 1.0);
}

// ---------------------------------------------------------------- точка рельефа
struct Site {
    p:      vec3<f32>,
    h:      f32,
    land:   f32,
    elev:   f32,
    depth:  f32,
    cont:   f32,
    orogen: f32,
    temp:   f32,
    moist:  f32,
};

fn sample_site(p: vec3<f32>) -> Site {
    var s: Site;

    // --- домен-варп: малая амплитуда, 2 октавы ---
    let wv = vec3<f32>(
        fbm(p * 2.8 + vec3<f32>( 3.1,  7.7, 13.3), 2, 2.0, 0.5, params.seed ^ 0x011u),
        fbm(p * 2.8 + vec3<f32>(17.3, 31.1,  5.7), 2, 2.0, 0.5, params.seed ^ 0x022u),
        fbm(p * 2.8 + vec3<f32>(29.3, 11.9, 41.7), 2, 2.0, 0.5, params.seed ^ 0x033u)
    );
    let wp = normalize(p + wv * 0.16);
    s.p = wp;

    let pf = plate_field(wp);

    // --- континентальность: кора + крупный шум + изрезанность берега ---
    var cont = pf.cont + 1.55 * fbm(wp * 2.6, 6, 2.03, 0.50, params.seed ^ 0x100u);

    let l0    = smoothstep(-0.10, 0.10, cont);
    let coast = 4.0 * l0 * (1.0 - l0);          // пик ровно на линии берега
    cont = cont + coast * fbm(wp * 13.0, 3, 2.0, 0.5, params.seed ^ 0x700u) * 0.55;

    let e_field = cont - LAND_THR;
    let land    = smoothstep(-0.022, 0.022, e_field);

    s.land   = land;
    s.cont   = e_field;
    s.orogen = pf.orogen;

    // --- высота суши: кратон + плато + пояса + деталь ---
    let craton  = 0.10 + 0.30 * smoothstep(0.0, 0.45, e_field);
    let plateau = 0.14 * fbm(wp * 4.0, 3, 2.0, 0.5, params.seed ^ 0xA10u);
    let r_big   = ridged(wp * 5.5, 5, params.seed ^ 0xB10u);
    let r_mid   = ridged(wp * 17.0, 3, params.seed ^ 0xB20u);
    let r_fine  = fbm(wp * 95.0, 2, 2.0, 0.5, params.seed ^ 0xC10u);

    var e_raw = craton + plateau
              + pf.orogen * (0.50 + 0.95 * r_big)
              + pf.orogen * r_mid * 0.35
              + land * r_fine * 0.045;
    e_raw = max(e_raw, 0.0);

    // мягкое насыщение: пики не прилипают к 1.0, клинья на стыках исчезают
    let elev = 1.0 - exp(-e_raw * 1.30);

    // --- глубина океана ---
    var d_raw = clamp(-e_field, 0.0, 1.5) * 0.55
              + pf.trench * 0.45
              - pf.rift * 0.30
              + (1.0 - land) * 0.10 * (0.5 + 0.5 * fbm(wp * 11.0, 3, 2.0, 0.5, params.seed ^ 0x800u));
    d_raw = max(d_raw, 0.0);
    let depth = 1.0 - exp(-d_raw * 1.05);

    s.elev  = elev;
    s.depth = depth;
    s.h = clamp(SEA_LEVEL + land * elev * LAND_AMP
                         - (1.0 - land) * depth * OCEAN_AMP, 0.0, 1.0);

    // --- температура ---
    let lat = abs(wp.y);
    let temp = 1.0 - 1.05 * pow(lat, 1.22) - elev * 0.62
             + 0.05 * perlin3(wp * 3.0, params.seed ^ 0x400u);
    s.temp = clamp(temp, 0.0, 1.0);

    // --- влажность: широта + шум + близость моря − континентальность − высота ---
    var moist = latitude_moisture(lat)
              + 0.22 * fbm(wp * 3.2, 4, 2.0, 0.5, params.seed ^ 0x500u)
              + 0.30 * (1.0 - smoothstep(0.01, 0.22, max(e_field, 0.0)))  // острова и берега
              - 0.26 * smoothstep(0.30, 0.95, e_field)                    // внутренность материка
              - 0.22 * smoothstep(0.45, 0.95, elev);                      // сухость высот
    s.moist = clamp(moist, 0.0, 1.0);

    return s;
}

// ---------------------------------------------------------------- упаковка
fn pack_h(h: f32) -> vec2<f32> {
    let v  = floor(clamp(h, 0.0, 1.0) * 65535.0 + 0.5);
    let hi = floor(v / 256.0);
    let lo = v - hi * 256.0;
    return vec2<f32>(lo, hi) / 255.0;
}

// ---------------------------------------------------------------- main
@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.resolution || id.y >= params.resolution) { return; }

    let u = (f32(id.x) + 0.5) / f32(params.resolution);
    let v = (f32(id.y) + 0.5) / f32(params.resolution);
    let p = uv_to_sphere(vec2<f32>(u, v), params.face_id);

    let s = sample_site(p);
    let packed = pack_h(s.h);

    var dbg = s.temp;
    switch params.debug {
        case 1u: { dbg = s.h; }
        case 2u: { dbg = s.land; }
        case 3u: { dbg = clamp(0.5 + 1.2 * s.cont, 0.0, 1.0); }
        case 4u: { dbg = clamp(s.orogen * 1.2, 0.0, 1.0); }
        case 5u: { dbg = s.temp; }
        case 6u: { dbg = s.moist; }
        default: {}
    }

    textureStore(height_map, vec2<i32>(id.xy),
        vec4<f32>(packed.x, packed.y, dbg, s.moist));
}