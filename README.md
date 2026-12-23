# WorldSpace VR

A sandbox for VR featuring a realish sky. Built entirely using local AI and Qwen4-35B-A3B

```sh
cargo run --release                       
cargo run --release -- --size 384 --look alpine --out out/try
cargo run --release -- --look alpine --set aurora_intensity=0.4 --set far_height=0.4
cargo run --release -- --gpu --time 3.0   
cargo run --release -- --xr
cargo run --release -- --eye --pitch -25
cargo test --release
```

`--look` picks `original` (the shader's own numbers, the default), `vivid`
or `alpine`. `--set name=value` turns any one number after
that; colours take `r,g,b`. `--help` lists every setting. `--gpu` draws the
sky on the GPU (wgpu): it loads `sky.bin`, the cubemap with the aurora off and
its mip levels, and redraws the aurora per frame from `--time`, to `out/gpu.png`.
`--xr` stands you on the lake in the Valve Index through SteamVR's OpenXR
runtime (found by `XR_RUNTIME_JSON`, the system's active runtime, or SteamVR's
default), a headset view per eye, until the runtime ends the session. There is
ice under your feet, in real metres, and the lake reflects the live aurora.
`--eye` draws one eye's view from standing height to `out/eye.png`, with
`--pitch` to aim it, so the floor can be looked at without the headset. Bake
first — `--gpu`, `--eye` and `--xr` all read `out/sky.bin`.
