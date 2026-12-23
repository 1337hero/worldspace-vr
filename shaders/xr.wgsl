struct Eye {
    right: vec4<f32>,
    up: vec4<f32>,
    back: vec4<f32>,
    tan: vec4<f32>,
    origin: vec4<f32>,
    resolution: vec2<f32>,
}

@group(1) @binding(0) var<uniform> eye: Eye;

const ICE_SCALE: f32 = 0.5;
const ICE_STEP: f32 = 0.06;
const ICE_WAVE: f32 = 0.35;
const ICE_LIGHT: f32 = 8.0;
const ICE_BARE: f32 = 4.0;
const ICE_SNOW: f32 = 0.25;

fn sky_at(dir: vec3<f32>, time: f32) -> vec3<f32> {
    return sky_color(dir, atan2(dir.x, -dir.z), asin(clamp(dir.y, -1.0, 1.0)), time);
}

fn grain(p: vec2<f32>) -> f32 {
    return 0.5 * noise(p) + 0.25 * noise(p * 2.03) + 0.125 * noise(p * 4.12);
}

fn ice_height(at: vec2<f32>, time: f32) -> f32 {
    let drift = vec2<f32>(time * 0.015, -time * 0.01);
    let p = at * ICE_SCALE + drift;
    return noise(p) + 0.5 * noise(p * 2.3);
}

fn ice_normal(at: vec2<f32>, time: f32, fade: f32) -> vec3<f32> {
    let h = ice_height(at, time);
    let dx = (ice_height(at + vec2<f32>(ICE_STEP, 0.0), time) - h) / ICE_STEP;
    let dz = (ice_height(at + vec2<f32>(0.0, ICE_STEP), time) - h) / ICE_STEP;
    return normalize(vec3<f32>(-dx * ICE_WAVE * fade, 1.0, -dz * ICE_WAVE * fade));
}

fn lake(dir: vec3<f32>, origin: vec3<f32>, time: f32) -> vec3<f32> {
    let t = origin.y / -dir.y;
    let blend = smoothstep(12.0, 70.0, t);
    var n = vec3<f32>(0.0, 1.0, 0.0);
    var ice = params.ground.xyz;
    if (blend < 1.0) {
        let hit = origin + dir * t;
        n = ice_normal(hit.xz, time, (1.0 - blend) / (1.0 + 0.08 * t));
        let drift = vec2<f32>(time * 0.005, 7.0);
        let frost = smoothstep(0.30, 0.62, grain(hit.xz * 0.18 + drift));
        let ridge = abs(grain(hit.xz * 0.6 + drift) - 0.4375);
        let crack = 1.0 - smoothstep(0.0, 0.04, ridge);
        let cover = clamp(frost * 0.7 + crack, 0.0, 1.0)
            * (ICE_SNOW + (1.0 - ICE_SNOW) * params.ground.w);
        let albedo = mix(params.ground.xyz * ICE_BARE, params.snow.xyz, cover);
        ice = mix(albedo * params.ambient.xyz * ICE_LIGHT, params.ground.xyz, blend);
    }
    let f0 = params.surface.x;
    let reflectance = f0 + (1.0 - f0) * pow(1.0 - max(-dot(dir, n), 0.0), 5.0);
    let mirrored = params.surface.y * sky_at(reflect(dir, n), time);
    let depression = asin(clamp(-dir.y, 0.0, 1.0));
    let mist = params.horizon.xyz * params.surface.z * exp(-depression / params.surface.w) * blend;
    return mix(ice, mirrored, reflectance) + mist;
}

@vertex
fn xr_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn xr_fragment(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let ndc = vec2<f32>(
        2.0 * pixel.x / eye.resolution.x - 1.0,
        1.0 - 2.0 * pixel.y / eye.resolution.y,
    );
    let across = mix(eye.tan.x, eye.tan.y, 0.5 * ndc.x + 0.5);
    let along = mix(eye.tan.z, eye.tan.w, 0.5 * ndc.y + 0.5);
    let dir = normalize(eye.right.xyz * across + eye.up.xyz * along - eye.back.xyz);
    let time = params.frame.z;
    if (dir.y < 0.0 && eye.origin.y > 0.0) {
        return vec4<f32>(lake(dir, eye.origin.xyz, time), 1.0);
    }
    return vec4<f32>(sky_at(dir, time), 1.0);
}
