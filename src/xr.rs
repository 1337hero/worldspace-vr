//! The Valve Index over OpenXR: stands the player in the worldspace and draws
//! the sky once per eye.

#![expect(
	clippy::as_conversions,
	clippy::cast_precision_loss,
	reason = "swapchain extents and pixel sizes come from the headset as small positive integers; the shader takes them as f32"
)]

use std::fmt::{self, Display, Formatter};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use ash::vk::Handle;
use glam::{Quat, Vec3};
use openxr as xr;

use crate::gpu;
use crate::mips::Cubemap;
use crate::sky::Look;

mod vulkan;

/// SteamVR's OpenXR runtime, under the user's home.
const STEAMVR_RUNTIME: &str = ".local/share/Steam/steamapps/common/SteamVR/steamxr_linux64.json";
/// The runtime never answered with an image in a second: it is gone.
const IMAGE_TIMEOUT_NANOS: i64 = 1_000_000_000;
/// right, up, back, frustum tangents, resolution: 20 floats, padded to 16 bytes.
const EYE_UNIFORM_BYTES: usize = 80;

#[derive(Debug)]
pub enum Error {
	Loader(String),
	OpenXr(String),
	Vulkan(String),
	Gpu(gpu::GpuError),
}

impl Display for Error {
	fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
		match self {
			Error::Loader(message) => write!(f, "no OpenXR loader: {message}"),
			Error::OpenXr(message) => f.write_str(message),
			Error::Vulkan(message) => write!(f, "vulkan: {message}"),
			Error::Gpu(error) => write!(f, "gpu: {error}"),
		}
	}
}

impl std::error::Error for Error {}

impl From<gpu::GpuError> for Error {
	fn from(error: gpu::GpuError) -> Self {
		Error::Gpu(error)
	}
}

fn failed(what: &str, code: xr::sys::Result) -> Error {
	Error::OpenXr(format!("{what}: {code:?}"))
}

/// SteamVR's OpenXR runtime, unless the environment or system already picked one.
fn default_runtime() -> Option<PathBuf> {
	let home = PathBuf::from(std::env::var_os("HOME")?);
	let config =
		std::env::var_os("XDG_CONFIG_HOME").map_or_else(|| home.join(".config"), PathBuf::from);
	let chosen = std::env::var_os("XR_RUNTIME_JSON").is_some()
		|| [config, PathBuf::from("/etc/xdg"), PathBuf::from("/etc")]
			.iter()
			.any(|dir| dir.join("openxr/1/active_runtime.json").exists());
	let steamvr = home.join(STEAMVR_RUNTIME);
	(!chosen && steamvr.exists()).then_some(steamvr)
}

/// The swapchain formats SteamVR may offer, best first. sRGB 8-bit keeps the
/// shader's linear colour landing in the encoding the compositor expects, and
/// is what the offline renderer bakes to.
const FORMATS: [(ash::vk::Format, wgpu::TextureFormat); 6] = [
	(ash::vk::Format::B8G8R8A8_SRGB, wgpu::TextureFormat::Bgra8UnormSrgb),
	(ash::vk::Format::R8G8B8A8_SRGB, wgpu::TextureFormat::Rgba8UnormSrgb),
	(ash::vk::Format::R16G16B16A16_SFLOAT, wgpu::TextureFormat::Rgba16Float),
	(ash::vk::Format::A2B10G10R10_UNORM_PACK32, wgpu::TextureFormat::Rgb10a2Unorm),
	(ash::vk::Format::B8G8R8A8_UNORM, wgpu::TextureFormat::Bgra8Unorm),
	(ash::vk::Format::R8G8B8A8_UNORM, wgpu::TextureFormat::Rgba8Unorm),
];

#[derive(Clone, Copy)]
struct Colour {
	vulkan: u32,
	target: wgpu::TextureFormat,
}

fn choose_format(offered: &[u32]) -> Result<Colour, Error> {
	FORMATS
		.iter()
		.find(|(vulkan, _)| offered.contains(&vulkan.as_raw().cast_unsigned()))
		.map(|&(vulkan, target)| Colour { vulkan: vulkan.as_raw().cast_unsigned(), target })
		.ok_or_else(|| Error::OpenXr(format!("no usable swapchain format in {offered:?}")))
}

/// One eye's swapchain and the uniform that says where it looks.
struct Eye {
	swapchain: xr::Swapchain<xr::Vulkan>,
	images: Vec<wgpu::TextureView>,
	size: [u32; 2],
	facing: Quat,
	uniform: wgpu::Buffer,
	group: wgpu::BindGroup,
}

/// Yields the player's view of the worldspace, one swapchain per eye.
struct Stage {
	// Swapchains die before the session they belong to, and the session before
	// the Vulkan device underneath it.
	eyes: [Eye; 2],
	space: xr::Space,
	session: xr::Session<xr::Vulkan>,
	device: wgpu::Device,
	queue: wgpu::Queue,
	pipeline: wgpu::RenderPipeline,
	cube: wgpu::BindGroup,
	params: wgpu::Buffer,
	look: Look,
}

/// Stands the player in the worldspace until the runtime ends the session, or
/// for `seconds` if given.
pub fn run(cubemap: &Cubemap, look: &Look, seconds: Option<f32>) -> Result<(), Error> {
	if let Some(runtime) = default_runtime() {
		// SAFETY: nothing else runs in this process yet.
		unsafe { std::env::set_var("XR_RUNTIME_JSON", runtime) };
	}
	// SAFETY: the loader is a shared library the OpenXR specification describes;
	// nothing else in this process loads Vulkan or OpenXR before it.
	let entry = unsafe { xr::Entry::load() }.map_err(|error| Error::Loader(error.to_string()))?;
	let mut wanted = xr::ExtensionSet::default();
	wanted.khr_vulkan_enable = true;
	let app = xr::ApplicationInfo {
		application_name: "worldspace",
		application_version: 1,
		engine_name: "worldspace",
		engine_version: 1,
		api_version: xr::Version::new(1, 0, 0),
	};
	let instance =
		entry.create_instance(&app, &wanted, &[]).map_err(|code| failed("no OpenXR runtime", code))?;
	let system = instance
		.system(xr::FormFactor::HEAD_MOUNTED_DISPLAY)
		.map_err(|code| failed("no headset", code))?;
	let properties = instance
		.system_properties(system)
		.map_err(|code| failed("the headset would not say what it is", code))?;
	let eye_views = instance
		.enumerate_view_configuration_views(system, xr::ViewConfigurationType::PRIMARY_STEREO)
		.map_err(|code| failed("no stereo views", code))?;
	let [left, right] = eye_views.as_slice() else {
		return Err(Error::OpenXr(format!(
			"{} has {} views, not two",
			properties.system_name,
			eye_views.len()
		)));
	};
	let opened = vulkan::open(&instance, system)?;
	// SAFETY: the instance carries khr_vulkan_enable, and `opened.session` holds
	// the Vulkan handles of the device wgpu renders on.
	let (session, mut waiter, mut stream) =
		unsafe { instance.create_session::<xr::Vulkan>(system, &opened.session) }
			.map_err(|code| failed("the runtime would not open a session", code))?;
	let space = session
		.create_reference_space(xr::ReferenceSpaceType::STAGE, xr::Posef::IDENTITY)
		.or_else(|_| session.create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY))
		.map_err(|code| failed("no reference space", code))?;
	let offered =
		session.enumerate_swapchain_formats().map_err(|code| failed("no swapchain formats", code))?;
	let colour = choose_format(&offered)?;
	let mut stage = Stage::new(&opened, cubemap, look, session, space, [left, right], colour)?;

	let start = Instant::now();
	let mut buffer = xr::EventDataBuffer::new();
	let mut begun = false;
	loop {
		loop {
			let event = instance.poll_event(&mut buffer).map_err(|code| failed("no events", code))?;
			let Some(event) = event else { break };
			let xr::Event::SessionStateChanged(changed) = event else { continue };
			match changed.state() {
				xr::SessionState::READY => {
					stage
						.session
						.begin(xr::ViewConfigurationType::PRIMARY_STEREO)
						.map_err(|code| failed("the session would not begin", code))?;
					begun = true;
				}
				xr::SessionState::STOPPING => {
					stage.session.end().map_err(|code| failed("the session would not end", code))?;
					begun = false;
				}
				xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => return Ok(()),
				_ => {}
			}
		}
		if !begun {
			std::thread::sleep(Duration::from_millis(2));
			continue;
		}
		stage.frame(&mut waiter, &mut stream, start.elapsed().as_secs_f32())?;
		if seconds.is_some_and(|limit| start.elapsed().as_secs_f32() > limit) {
			return Ok(());
		}
	}
}

impl Stage {
	fn new(
		opened: &vulkan::Opened, cubemap: &Cubemap, look: &Look, session: xr::Session<xr::Vulkan>,
		space: xr::Space, views: [&xr::ViewConfigurationView; 2], colour: Colour,
	) -> Result<Stage, Error> {
		let (device, queue) = (&opened.device, &opened.queue);
		let cube = gpu::upload_cubemap(device, queue, cubemap);
		let cube_view = gpu::view(&cube, wgpu::TextureViewDimension::Cube, "sky cube");
		let sampler = gpu::sampler(device);
		let layout = gpu::cube_layout(device);
		let params = gpu::params_buffer(device);
		let cube_group = gpu::cube_group(device, &layout, &cube_view, &sampler, &params);
		let lens_layout = lens_layout(device);
		let pipeline = pipeline(device, &layout, &lens_layout, colour.target);
		let [left, right] = views;
		let eyes = [
			eye(device, &session, left, colour, &lens_layout)?,
			eye(device, &session, right, colour, &lens_layout)?,
		];
		Ok(Stage {
			eyes,
			space,
			session,
			device: device.clone(),
			queue: queue.clone(),
			pipeline,
			cube: cube_group,
			params,
			look: *look,
		})
	}

	fn frame(
		&mut self, waiter: &mut xr::FrameWaiter, stream: &mut xr::FrameStream<xr::Vulkan>, time: f32,
	) -> Result<(), Error> {
		let state = waiter.wait().map_err(|code| failed("wait_frame", code))?;
		stream.begin().map_err(|code| failed("begin_frame", code))?;
		if !state.should_render {
			return stream
				.end(state.predicted_display_time, xr::EnvironmentBlendMode::OPAQUE, &[])
				.map_err(|code| failed("end_frame", code));
		}
		let (flags, located) = self
			.session
			.locate_views(
				xr::ViewConfigurationType::PRIMARY_STEREO,
				state.predicted_display_time,
				&self.space,
			)
			.map_err(|code| failed("locate_views", code))?;
		let [left, right] = located.as_slice() else {
			return Err(Error::OpenXr(format!("{} views located, not two", located.len())));
		};
		let located = [left, right];
		for (eye, view) in self.eyes.iter_mut().zip(located) {
			if flags.contains(xr::ViewStateFlags::ORIENTATION_VALID) {
				eye.facing = Quat::from_xyzw(
					view.pose.orientation.x,
					view.pose.orientation.y,
					view.pose.orientation.z,
					view.pose.orientation.w,
				);
			}
			self.queue.write_buffer(&eye.uniform, 0, &eye_uniform(eye.facing, view.fov, eye.size));
		}

		let mut images = [0_u32; 2];
		for (eye, index) in self.eyes.iter_mut().zip(&mut images) {
			*index = eye.swapchain.acquire_image().map_err(|code| failed("acquire_image", code))?;
			eye
				.swapchain
				.wait_image(xr::Duration::from_nanos(IMAGE_TIMEOUT_NANOS))
				.map_err(|code| failed("wait_image", code))?;
		}

		let [width, height] = self.eyes[0].size;
		self.queue.write_buffer(
			&self.params,
			0,
			&gpu::params_bytes(&self.look, gpu::Frame { width, height, time }),
		);
		let mut encoder =
			self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sky xr") });
		for (eye, &index) in self.eyes.iter().zip(&images) {
			let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
				label: Some("sky xr"),
				color_attachments: &[Some(wgpu::RenderPassColorAttachment {
					view: &eye.images[index as usize],
					depth_slice: None,
					resolve_target: None,
					ops: wgpu::Operations {
						load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
						store: wgpu::StoreOp::Store,
					},
				})],
				depth_stencil_attachment: None,
				timestamp_writes: None,
				occlusion_query_set: None,
				multiview_mask: None,
			});
			pass.set_pipeline(&self.pipeline);
			pass.set_bind_group(0, &self.cube, &[]);
			pass.set_bind_group(1, &eye.group, &[]);
			pass.draw(0..3, 0..1);
		}
		self.queue.submit(Some(encoder.finish()));
		self
			.device
			.poll(wgpu::PollType::wait_indefinitely())
			.map_err(|error| gpu::GpuError::Poll(error.to_string()))?;
		for (eye, _) in self.eyes.iter_mut().zip(&images) {
			eye.swapchain.release_image().map_err(|code| failed("release_image", code))?;
		}

		let layer_views: Vec<xr::CompositionLayerProjectionView<'_, xr::Vulkan>> = self
			.eyes
			.iter()
			.zip(located)
			.map(|(eye, view)| {
				let sub_image = xr::SwapchainSubImage::new()
					.swapchain(&eye.swapchain)
					.image_rect(xr::Rect2Di {
						offset: xr::Offset2Di { x: 0, y: 0 },
						extent: xr::Extent2Di { width: eye.size[0] as i32, height: eye.size[1] as i32 },
					})
					.image_array_index(0);
				xr::CompositionLayerProjectionView::new().pose(view.pose).fov(view.fov).sub_image(sub_image)
			})
			.collect();
		let layer = xr::CompositionLayerProjection::new().space(&self.space).views(&layer_views);
		stream
			.end(state.predicted_display_time, xr::EnvironmentBlendMode::OPAQUE, &[&layer])
			.map_err(|code| failed("end_frame", code))
	}
}

fn eye(
	device: &wgpu::Device, session: &xr::Session<xr::Vulkan>, view: &xr::ViewConfigurationView,
	colour: Colour, lens_layout: &wgpu::BindGroupLayout,
) -> Result<Eye, Error> {
	let size = [view.recommended_image_rect_width, view.recommended_image_rect_height];
	let info = xr::SwapchainCreateInfo {
		create_flags: xr::SwapchainCreateFlags::EMPTY,
		usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT,
		format: colour.vulkan,
		sample_count: 1,
		width: size[0],
		height: size[1],
		face_count: 1,
		array_size: 1,
		mip_count: 1,
	};
	let swapchain = session.create_swapchain(&info).map_err(|code| failed("no swapchain", code))?;
	let handles = swapchain.enumerate_images().map_err(|code| failed("no swapchain images", code))?;
	let textures: Vec<wgpu::Texture> =
		handles.into_iter().map(|handle| swapchain_texture(device, handle, colour, size)).collect();
	let images = textures
		.iter()
		.map(|texture| gpu::view(texture, wgpu::TextureViewDimension::D2, "xr eye"))
		.collect();
	let uniform = device.create_buffer(&wgpu::BufferDescriptor {
		label: Some("xr eye"),
		size: EYE_UNIFORM_BYTES as u64,
		usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
		mapped_at_creation: false,
	});
	let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
		label: Some("xr eye"),
		layout: lens_layout,
		entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }],
	});
	Ok(Eye { swapchain, images, size, facing: Quat::IDENTITY, uniform, group })
}

/// Wraps one of the runtime's VkImages as a wgpu texture. wgpu is told not to
/// destroy it: the swapchain owns it.
fn swapchain_texture(
	device: &wgpu::Device, handle: u64, colour: Colour, size: [u32; 2],
) -> wgpu::Texture {
	let [width, height] = size;
	let extent = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
	// SAFETY: the device is the Vulkan one `vulkan::open` built, so it has a hal
	// handle; the runtime keeps the image alive until the swapchain is dropped.
	let hal_texture = unsafe {
		let hal = device.as_hal::<wgpu_hal::api::Vulkan>().expect("the XR device is always Vulkan");
		hal.texture_from_raw(
			ash::vk::Image::from_raw(handle),
			&wgpu_hal::TextureDescriptor {
				label: Some("xr eye"),
				size: extent,
				mip_level_count: 1,
				sample_count: 1,
				dimension: wgpu::TextureDimension::D2,
				format: colour.target,
				usage: wgpu::TextureUses::COLOR_TARGET,
				memory_flags: wgpu_hal::MemoryFlags::empty(),
				view_formats: Vec::new(),
			},
			Some(Box::new(|| {})),
			wgpu_hal::vulkan::TextureMemory::External,
		)
	};
	// SAFETY: the hal texture wraps that same image with a matching description.
	unsafe {
		device.create_texture_from_hal::<wgpu_hal::api::Vulkan>(
			hal_texture,
			&wgpu::TextureDescriptor {
				label: Some("xr eye"),
				size: extent,
				mip_level_count: 1,
				sample_count: 1,
				dimension: wgpu::TextureDimension::D2,
				format: colour.target,
				usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
				view_formats: &[],
			},
		)
	}
}

fn lens_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
	device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
		label: Some("xr eye"),
		entries: &[wgpu::BindGroupLayoutEntry {
			binding: 0,
			visibility: wgpu::ShaderStages::FRAGMENT,
			ty: wgpu::BindingType::Buffer {
				ty: wgpu::BufferBindingType::Uniform,
				has_dynamic_offset: false,
				min_binding_size: None,
			},
			count: None,
		}],
	})
}

fn pipeline(
	device: &wgpu::Device, cube: &wgpu::BindGroupLayout, lens: &wgpu::BindGroupLayout,
	target: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
	let module = gpu::module(device);
	let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
		label: Some("sky xr"),
		bind_group_layouts: &[Some(cube), Some(lens)],
		immediate_size: 0,
	});
	device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
		label: Some("sky xr"),
		layout: Some(&layout),
		vertex: wgpu::VertexState {
			module: &module,
			entry_point: Some("xr_vertex"),
			compilation_options: wgpu::PipelineCompilationOptions::default(),
			buffers: &[],
		},
		primitive: wgpu::PrimitiveState::default(),
		depth_stencil: None,
		multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
		fragment: Some(wgpu::FragmentState {
			module: &module,
			entry_point: Some("xr_fragment"),
			compilation_options: wgpu::PipelineCompilationOptions::default(),
			targets: &[Some(wgpu::ColorTargetState {
				format: target,
				blend: None,
				write_mask: wgpu::ColorWrites::ALL,
			})],
		}),
		multiview_mask: None,
		cache: None,
	})
}

/// The uniform a single eye's fragment shader reads.
fn eye_uniform(facing: Quat, fov: xr::Fovf, size: [u32; 2]) -> [u8; EYE_UNIFORM_BYTES] {
	let axes = facing * Vec3::X;
	let up = facing * Vec3::Y;
	let back = facing * Vec3::Z;
	let values: [f32; 20] = [
		axes.x,
		axes.y,
		axes.z,
		0.0,
		up.x,
		up.y,
		up.z,
		0.0,
		back.x,
		back.y,
		back.z,
		0.0,
		fov.angle_left.tan(),
		fov.angle_right.tan(),
		fov.angle_down.tan(),
		fov.angle_up.tan(),
		size[0] as f32,
		size[1] as f32,
		0.0,
		0.0,
	];
	let mut bytes = [0_u8; EYE_UNIFORM_BYTES];
	for (at, value) in bytes.chunks_exact_mut(4).zip(values) {
		at.copy_from_slice(&value.to_le_bytes());
	}
	bytes
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_first_format_on_the_runtime_s_list_wins() {
		let srgb = ash::vk::Format::B8G8R8A8_SRGB.as_raw().cast_unsigned();
		let float = ash::vk::Format::R16G16B16A16_SFLOAT.as_raw().cast_unsigned();
		let unknown = 999;
		let colour = choose_format(&[unknown, float, srgb]).expect("a format");
		assert_eq!(colour.target, wgpu::TextureFormat::Bgra8UnormSrgb);
		assert_eq!(colour.vulkan, srgb);
	}

	#[test]
	fn a_runtime_offering_only_formats_we_cannot_draw_is_an_error() {
		assert!(choose_format(&[999]).is_err());
	}

	#[test]
	fn a_forward_facing_eye_has_world_axes() {
		let fov = xr::Fovf { angle_left: -0.1, angle_right: 0.1, angle_up: 0.1, angle_down: -0.1 };
		let bytes = eye_uniform(Quat::IDENTITY, fov, [100, 50]);
		let read = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
		assert_eq!([read(0), read(4), read(8)], [1.0, 0.0, 0.0], "+x is right");
		assert_eq!([read(16), read(20), read(24)], [0.0, 1.0, 0.0], "+y is up");
		assert_eq!([read(32), read(36), read(40)], [0.0, 0.0, 1.0], "+z is back");
		assert!((read(52) - 0.1_f32.tan()).abs() < 1e-6, "right tangent");
		assert!((read(56) - (-0.1_f32).tan()).abs() < 1e-6, "down tangent");
		assert_eq!([read(64), read(68)], [100.0, 50.0], "resolution");
	}

	#[test]
	fn a_quarter_turned_eye_faces_its_left() {
		let fov = xr::Fovf { angle_left: -0.1, angle_right: 0.1, angle_up: 0.1, angle_down: -0.1 };
		let bytes = eye_uniform(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2), fov, [1, 1]);
		let read = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
		assert!((read(0) - 0.0).abs() < 1e-6, "right x");
		assert!((read(8) - (-1.0)).abs() < 1e-6, "back x: the eye looks down -x");
	}
}
