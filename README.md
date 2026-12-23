# WorldSpace VR

A sandbox for VR featuring a realish sky. Built entirely using local AI and Qwen4-35B-A3B

```sh
cargo run --release                       
cargo run --release -- --size 384 --look alpine --out out/try
cargo run --release -- --look alpine --set aurora_intensity=0.4 --set far_height=0.4
cargo run --release -- --gpu --time 3.0   
cargo test --release
```

`--look` picks `original` (the shader's own numbers, the default), `vivid`
or `alpine`. `--set name=value` turns any one number after
that; colours take `r,g,b`. `--help` lists every setting. `--gpu` draws the
sky on the GPU (wgpu): it loads `sky.bin`, the cubemap with the aurora off and
its mip levels, and redraws the aurora per frame from `--time`, to `out/gpu.png`.
Bake first — `--gpu` reads `out/sky.bin`.
