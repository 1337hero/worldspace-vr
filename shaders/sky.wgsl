const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const NOISE_SEED: u32 = 305u;

struct Params {
    frame: vec4<f32>,
    curve: vec4<f32>,
    rays: vec4<f32>,
    low: vec4<f32>,
    high: vec4<f32>,
}

@group(0) @binding(0) var sky_map: texture_cube<f32>;
@group(0) @binding(1) var sky_sampler: sampler;
@group(0) @binding(2) var<uniform> params: Params;

// lowbias32 (Chris Wellons' hash-prospector, public domain).
fn mix_bits(x: u32) -> u32 {
    var v = x;
    v ^= v >> 16u;
    v *= 0x7feb352du;
    v ^= v >> 15u;
    v *= 0x846ca68bu;
    v ^= v >> 16u;
    return v;
}

fn hash(cell: vec2<i32>, base: u32) -> f32 {
    let bits = bitcast<u32>(cell.x) ^ mix_bits(bitcast<u32>(cell.y) ^ base);
    return f32(mix_bits(bits) >> 8u) / 16777216.0;
}

fn noise(p: vec2<f32>) -> f32 {
    let base = mix_bits(NOISE_SEED);
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let top = mix(hash(i, base), hash(i + vec2<i32>(1, 0), base), s.x);
    let bottom = mix(
        hash(i + vec2<i32>(0, 1), base),
        hash(i + vec2<i32>(1, 1), base),
        s.x,
    );
    return mix(top, bottom, s.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var v = 0.5 * noise(p);
    var q = p * 2.03;
    v += 0.25 * noise(q);
    q *= 2.03;
    v += 0.125 * noise(q);
    q *= 2.03;
    v += 0.0625 * noise(q);
    q *= 2.03;
    v += 0.03125 * noise(q);
    return v;
}

struct Raster {
    @builtin(position) position: vec4<f32>,
}

// The whole sky as a function of a view direction, so the equirect preview and
// the VR entry points share one source of truth.
fn sky_color(dir: vec3<f32>, lon: f32, lat: f32, time: f32) -> vec3<f32> {
    let around = vec2<f32>(cos(lon), sin(lon));
    var color = textureSample(sky_map, sky_sampler, dir).rgb;

    let band = params.curve.x + 0.08 * sin(lon * 2.0 + 0.7 + time * 0.07)
        + 0.08 * (fbm(around * 1.5 + vec2<f32>(3.0 + time * 0.03, 3.0)) - 0.5);
    let above = lat - band;
    let curtain = exp(-max(-above, 0.0) * params.curve.y) * exp(-max(above, 0.0) * params.curve.z);
    let coarse = pow(noise(around * params.rays.y + vec2<f32>(time * 0.05, 0.0)), 2.0);
    var striations = coarse;
    if (params.rays.w > 0.0) {
        let fine = pow(noise(around * params.rays.z + vec2<f32>(time * 0.11, 0.0)), 2.0);
        striations = mix(coarse, fine, params.rays.w);
    }
    let shaft = 0.45 + 0.55 * striations;
    let strength = smoothstep(0.38, 0.72, fbm(around * 1.2 + vec2<f32>(11.0 + time * 0.02, 11.0)));
    let glow = curtain * shaft * strength
        * (0.6 + 0.4 * fbm(around * 4.0 + vec2<f32>(5.0, 5.0 + time * 0.05)));
    let hue = mix(params.low.xyz, params.high.xyz, smoothstep(0.0, params.rays.x, above));
    color += hue * glow * params.curve.w * smoothstep(0.0, 0.12, lat);
    return color;
}

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> Raster {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return Raster(vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0));
}

@fragment
fn fragment(in: Raster) -> @location(0) vec4<f32> {
    let size = params.frame.xy;
    let time = params.frame.z;
    let lon = (in.position.x / size.x - 0.5) * TAU;
    let lat = (0.5 - in.position.y / size.y) * PI;
    let dir = vec3<f32>(cos(lat) * sin(lon), sin(lat), -cos(lat) * cos(lon));
    return vec4<f32>(sky_color(dir, lon, lat, time), 1.0);
}