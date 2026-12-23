#![expect(
	clippy::print_stdout,
	clippy::print_stderr,
	reason = "the rendered files and the lines naming them are the program's output"
)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use image::ExtendedColorType;

use glam::{Quat, Vec3};

use worldspace::cube;
use worldspace::gpu;
use worldspace::looks;
use worldspace::mips;
use worldspace::render;
use worldspace::sky::Look;
use worldspace::xr;

const DEFAULT_SIZE: u32 = 1280;
const EYE_HEIGHT: f32 = 1.7;
const EYE_TAN: f32 = 1.05;

struct Options {
	size: u32,
	out: PathBuf,
	look: Look,
	gpu: Option<f32>,
	eye: bool,
	pitch: f32,
	xr: bool,
	seconds: Option<f32>,
}

fn main() -> ExitCode {
	let options = match options() {
		Ok(Some(options)) => options,
		Ok(None) => {
			println!("{}", usage());
			return ExitCode::SUCCESS;
		}
		Err(message) => {
			eprintln!("{message}");
			return ExitCode::FAILURE;
		}
	};
	if let Err(error) = std::fs::create_dir_all(&options.out) {
		eprintln!("{}: {error}", options.out.display());
		return ExitCode::FAILURE;
	}
	if options.eye {
		return eye_frame(&options);
	}
	if options.xr {
		return xr_frame(&options);
	}
	if let Some(time) = options.gpu {
		return gpu_frame(&options, time);
	}
	bake(&options)
}

fn bake(options: &Options) -> ExitCode {
	let (size, out, look) = (options.size, &options.out, &options.look);
	let faces: [Vec<u8>; cube::FACES] =
		std::array::from_fn(|face| render::face_pixels(look, face, size));
	for (index, pixels) in faces.iter().enumerate() {
		let path = out.join(format!("face{index}.png"));
		if let Err(error) = save(pixels, size, size, ExtendedColorType::Rgb8, &path) {
			eprintln!("{}: {error}", path.display());
			return ExitCode::FAILURE;
		}
	}
	let preview = out.join("equirect.png");
	if let Err(error) =
		save(&render::equirect(&faces, size), size * 2, size, ExtendedColorType::Rgb8, &preview)
	{
		eprintln!("{}: {error}", preview.display());
		return ExitCode::FAILURE;
	}
	let base = Look { aurora_intensity: 0.0, ..*look };
	let base_faces: [Vec<u8>; cube::FACES] =
		std::array::from_fn(|face| render::face_pixels(&base, face, size));
	let cubemap = out.join("sky.bin");
	if let Err(error) = std::fs::write(&cubemap, mips::cubemap(&base_faces, size)) {
		eprintln!("{}: {error}", cubemap.display());
		return ExitCode::FAILURE;
	}
	println!(
		"{}  {} faces at {size}x{size}, the preview, and sky.bin's {} levels",
		out.display(),
		cube::FACES,
		size.ilog2() + 1,
	);
	ExitCode::SUCCESS
}

fn read_cubemap(options: &Options) -> Result<mips::Cubemap, String> {
	let asset = options.out.join("sky.bin");
	std::fs::read(&asset)
		.map_err(|error| format!("{}: {error} (bake it first)", asset.display()))
		.and_then(|bytes| {
			mips::read(&bytes).map_err(|error| format!("{}: {error} (bake it again)", asset.display()))
		})
}

fn eye_frame(options: &Options) -> ExitCode {
	let cubemap = match read_cubemap(options) {
		Ok(cubemap) => cubemap,
		Err(message) => {
			eprintln!("{message}");
			return ExitCode::FAILURE;
		}
	};
	let pose = gpu::EyePose {
		origin: Vec3::new(0.0, EYE_HEIGHT, 0.0),
		facing: Quat::from_rotation_x(options.pitch.to_radians()),
		tan: [-EYE_TAN, EYE_TAN, -EYE_TAN, EYE_TAN],
		resolution: [1024, 1136],
	};
	match gpu::eye_frame(&cubemap, &options.look, pose, 0.0) {
		Ok(pixels) => {
			let path = options.out.join("eye.png");
			let [width, height] = pose.resolution;
			if let Err(error) = save(&pixels, width, height, ExtendedColorType::Rgba8, &path) {
				eprintln!("{}: {error}", path.display());
				return ExitCode::FAILURE;
			}
			println!("{}  one eye at {width}x{height}, {:.0} deg", path.display(), options.pitch);
			ExitCode::SUCCESS
		}
		Err(error) => {
			eprintln!("gpu: {error}");
			ExitCode::FAILURE
		}
	}
}

fn xr_frame(options: &Options) -> ExitCode {
	let cubemap = match read_cubemap(options) {
		Ok(cubemap) => cubemap,
		Err(message) => {
			eprintln!("{message}");
			return ExitCode::FAILURE;
		}
	};
	match xr::run(&cubemap, &options.look, options.seconds) {
		Ok(()) => ExitCode::SUCCESS,
		Err(error) => {
			eprintln!("xr: {error}");
			ExitCode::FAILURE
		}
	}
}

fn gpu_frame(options: &Options, time: f32) -> ExitCode {
	let size = options.size;
	let cubemap = match read_cubemap(options) {
		Ok(cubemap) => cubemap,
		Err(message) => {
			eprintln!("{message}");
			return ExitCode::FAILURE;
		}
	};
	let sky = match gpu::Sky::new(&cubemap, &options.look) {
		Ok(sky) => sky,
		Err(error) => {
			eprintln!("gpu: {error}");
			return ExitCode::FAILURE;
		}
	};
	let frame = gpu::Frame { width: size * 2, height: size, time };
	let pixels = match sky.frame(frame) {
		Ok(pixels) => pixels,
		Err(error) => {
			eprintln!("gpu: {error}");
			return ExitCode::FAILURE;
		}
	};
	let path = options.out.join("gpu.png");
	if let Err(error) = save(&pixels, frame.width, frame.height, ExtendedColorType::Rgba8, &path) {
		eprintln!("{}: {error}", path.display());
		return ExitCode::FAILURE;
	}
	println!("{}  a GPU frame at {}x{}, {time} s in", path.display(), frame.width, frame.height,);
	ExitCode::SUCCESS
}

fn usage() -> String {
	let settings = looks::SETTINGS
		.chunks(10)
		.map(|line| line.join(" "))
		.collect::<Vec<_>>()
		.join("\n                    ");
	format!(
		"usage: worldspace [--size N] [--out DIR] [--look NAME] [--set name=value]...
                  [--gpu [--time SECONDS]] [--eye [--pitch DEG]]
                  [--xr [--seconds SECONDS]]

  --size  cube face edge in pixels (default {DEFAULT_SIZE}, the original's kSkySize)
  --out   where the files go, and where --gpu reads sky.bin (default ./out)
  --look  a named look (default original): {}
  --set   one number of the look, repeatable, e.g. aurora_intensity=0.4
          colour settings take three numbers: horizon=0.01,0.02,0.03
          settings: {settings}
  --gpu   draw one equirect frame on the GPU from sky.bin, to gpu.png
  --time  seconds of aurora drift for --gpu (default 0), implies --gpu
  --eye   draw one eye's view from standing height to eye.png (time 0)
  --pitch how far below the horizon --eye looks, in degrees (default -25)
  --xr    stand in the worldspace in the headset, over OpenXR
  --seconds  stop --xr after this many seconds (default: until the runtime ends it)",
		looks::PRESETS.join(", "),
	)
}

fn options() -> Result<Option<Options>, String> {
	let mut options = Options {
		size: DEFAULT_SIZE,
		out: PathBuf::from("out"),
		look: Look::ORIGINAL,
		gpu: None,
		eye: false,
		pitch: -25.0,
		xr: false,
		seconds: None,
	};
	let mut args = std::env::args().skip(1);
	while let Some(arg) = args.next() {
		match arg.as_str() {
			"--size" => {
				let value = args.next().ok_or("--size needs a number")?;
				options.size = value.parse().map_err(|_| format!("--size {value}: not a size"))?;
				if !(2..=8192).contains(&options.size) {
					return Err(format!("--size {}: out of range 2..=8192", options.size));
				}
			}
			"--out" => options.out = args.next().ok_or("--out needs a directory")?.into(),
			"--look" => {
				let name = args.next().ok_or("--look needs a name")?;
				options.look = looks::preset(&name)
					.ok_or_else(|| format!("--look {name}: expected one of {}", looks::PRESETS.join(", ")))?;
			}
			"--set" => {
				let assignment = args.next().ok_or("--set needs name=value")?;
				looks::set(&mut options.look, &assignment)
					.map_err(|error| format!("--set {assignment}: {error}"))?;
			}
			"--gpu" => options.gpu = Some(options.gpu.unwrap_or(0.0)),
			"--time" => {
				let value = args.next().ok_or("--time needs seconds")?;
				let seconds: f32 = value
					.parse()
					.ok()
					.filter(|seconds: &f32| seconds.is_finite())
					.ok_or_else(|| format!("--time {value}: not seconds"))?;
				options.gpu = Some(seconds);
			}
			"--eye" => options.eye = true,
			"--pitch" => {
				let value = args.next().ok_or("--pitch needs degrees")?;
				let degrees: f32 = value
					.parse()
					.ok()
					.filter(|degrees: &f32| degrees.is_finite())
					.ok_or_else(|| format!("--pitch {value}: not degrees"))?;
				options.pitch = degrees;
			}
			"--xr" => options.xr = true,
			"--seconds" => {
				let value = args.next().ok_or("--seconds needs seconds")?;
				options.seconds = Some(
					value
						.parse()
						.ok()
						.filter(|seconds: &f32| seconds.is_finite() && *seconds >= 0.0)
						.ok_or_else(|| format!("--seconds {value}: not seconds"))?,
				);
			}
			"--help" | "-h" => return Ok(None),
			other => return Err(format!("unknown option {other}\n\n{}", usage())),
		}
	}
	Ok(Some(options))
}

fn save(
	pixels: &[u8], width: u32, height: u32, color: ExtendedColorType, path: &Path,
) -> Result<(), String> {
	image::save_buffer(path, pixels, width, height, color).map_err(|error| error.to_string())
}
