// Per-eye entry points, compiled together with sky.wgsl so the VR path and the
// offline path render the same sky from one source. The eye's uniform carries
// where that eye looks and how wide its frustum is; the sky sits at infinity,
// so nothing else about the head pose reaches the shader.

struct Eye {
    // The eye's axes in world space. It looks down -back.
    right: vec4<f32>,
    up: vec4<f32>,
    back: vec4<f32>,
    // Frustum tangents: left, right, down, up.
    tan: vec4<f32>,
    resolution: vec2<f32>,
}

@group(1) @binding(0) var<uniform> eye: Eye;

@vertex
fn xr_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn xr_fragment(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    // pixel is in the target's texels with y pointing down; ndc has y up.
    let ndc = vec2<f32>(
        2.0 * pixel.x / eye.resolution.x - 1.0,
        1.0 - 2.0 * pixel.y / eye.resolution.y,
    );
    let across = mix(eye.tan.x, eye.tan.y, 0.5 * ndc.x + 0.5);
    let along = mix(eye.tan.z, eye.tan.w, 0.5 * ndc.y + 0.5);
    let dir = normalize(eye.right.xyz * across + eye.up.xyz * along - eye.back.xyz);
    let lon = atan2(dir.x, -dir.z);
    let lat = asin(clamp(dir.y, -1.0, 1.0));
    return vec4<f32>(sky_color(dir, lon, lat, params.frame.z), 1.0);
}
