#![expect(
	clippy::as_conversions,
	clippy::cast_possible_truncation,
	clippy::cast_precision_loss,
	reason = "face layers, mip levels and pixel coordinates are small non-negative integers, cast to f32 for the shader"
)]

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use glam::{Quat, Vec3};

use crate::cube::FACES;
use crate::mips::Cubemap;
use crate::sky::Look;

const SHADER: &str = include_str!("../shaders/sky.wgsl");
const XR_SHADER: &str = include_str!("../shaders/xr.wgsl");

pub(crate) const PARAMS_BYTES: usize = 10 * 16;
const EYE_BYTES: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
	pub width: u32,
	pub height: u32,
	pub time: f32,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum GpuError {
	NoAdapter,
	Device(wgpu::RequestDeviceError),
	Readback(String),
	Poll(String),
}

impl Display for GpuError {
	fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
		match self {
			GpuError::NoAdapter => f.write_str("no graphics adapter"),
			GpuError::Device(error) => write!(f, "device would not start: {error}"),
			GpuError::Readback(message) => write!(f, "readback failed: {message}"),
			GpuError::Poll(message) => write!(f, "waiting for the device failed: {message}"),
		}
	}
}

impl Error for GpuError {
	fn source(&self) -> Option<&(dyn Error + 'static)> {
		match self {
			GpuError::Device(error) => Some(error),
			_ => None,
		}
	}
}

#[derive(Debug)]
pub struct Sky {
	device: wgpu::Device,
	queue: wgpu::Queue,
	pipeline: wgpu::RenderPipeline,
	bind_group: wgpu::BindGroup,
	params: wgpu::Buffer,
	look: Look,
}

impl Sky {
	pub fn new(cubemap: &Cubemap, look: &Look) -> Result<Sky, GpuError> {
		let (device, queue) = open()?;
		let texture = upload_cubemap(&device, &queue, cubemap);
		let cube = view(&texture, wgpu::TextureViewDimension::Cube, "sky cube");
		let sampler = sampler(&device);
		let layout = cube_layout(&device);
		let params = params_buffer(&device);
		let bind_group = cube_group(&device, &layout, &cube, &sampler, &params);
		let pipeline = pipeline(&device, &layout);
		Ok(Sky { device, queue, pipeline, bind_group, params, look: *look })
	}

	pub fn frame(&self, frame: Frame) -> Result<Vec<u8>, GpuError> {
		let (width, height) = (frame.width.max(1), frame.height.max(1));
		self.queue.write_buffer(&self.params, 0, &params_bytes(&self.look, frame));
		render_to_pixels(&self.device, &self.queue, width, height, |encoder, target| {
			self.draw(encoder, target);
		})
	}

	fn draw(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
		let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
			label: Some("sky"),
			color_attachments: &[Some(wgpu::RenderPassColorAttachment {
				view,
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
		pass.set_bind_group(0, &self.bind_group, &[]);
		pass.draw(0..3, 0..1);
	}
}

#[derive(Clone, Copy, Debug)]
pub struct EyePose {
	pub origin: Vec3,
	pub facing: Quat,
	pub tan: [f32; 4],
	pub resolution: [u32; 2],
}

#[derive(Debug)]
pub struct EyeSky {
	queue: wgpu::Queue,
	pipeline: wgpu::RenderPipeline,
	cube: wgpu::BindGroup,
	params: wgpu::Buffer,
	look: Look,
	uniforms: [wgpu::Buffer; 2],
	groups: [wgpu::BindGroup; 2],
}

impl EyeSky {
	pub fn new(
		device: &wgpu::Device, queue: &wgpu::Queue, cubemap: &Cubemap, look: &Look,
		target: wgpu::TextureFormat,
	) -> EyeSky {
		let texture = upload_cubemap(device, queue, cubemap);
		let cube_view = view(&texture, wgpu::TextureViewDimension::Cube, "sky cube");
		let sampler = sampler(device);
		let layout = cube_layout(device);
		let params = params_buffer(device);
		let cube = cube_group(device, &layout, &cube_view, &sampler, &params);
		let lens = lens_layout(device);
		let pipeline = eye_pipeline(device, &layout, &lens, target);
		let uniforms: [wgpu::Buffer; 2] = std::array::from_fn(|_| {
			device.create_buffer(&wgpu::BufferDescriptor {
				label: Some("xr eye"),
				size: EYE_BYTES as u64,
				usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
				mapped_at_creation: false,
			})
		});
		let groups: [wgpu::BindGroup; 2] = std::array::from_fn(|slot| {
			device.create_bind_group(&wgpu::BindGroupDescriptor {
				label: Some("xr eye"),
				layout: &lens,
				entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniforms[slot].as_entire_binding() }],
			})
		});
		EyeSky { queue: queue.clone(), pipeline, cube, params, look: *look, uniforms, groups }
	}

	pub fn draw(
		&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, slot: usize,
		pose: EyePose, time: f32,
	) {
		let frame = Frame { width: pose.resolution[0], height: pose.resolution[1], time };
		self.queue.write_buffer(&self.params, 0, &params_bytes(&self.look, frame));
		self.queue.write_buffer(&self.uniforms[slot], 0, &eye_bytes(pose));
		let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
			label: Some("sky xr"),
			color_attachments: &[Some(wgpu::RenderPassColorAttachment {
				view: target,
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
		pass.set_bind_group(1, &self.groups[slot], &[]);
		pass.draw(0..3, 0..1);
	}
}

pub fn eye_frame(
	cubemap: &Cubemap, look: &Look, pose: EyePose, time: f32,
) -> Result<Vec<u8>, GpuError> {
	let (device, queue) = open()?;
	let sky = EyeSky::new(&device, &queue, cubemap, look, wgpu::TextureFormat::Rgba8UnormSrgb);
	render_to_pixels(&device, &queue, pose.resolution[0], pose.resolution[1], |encoder, target| {
		sky.draw(encoder, target, 0, pose, time);
	})
}

pub(crate) fn module(device: &wgpu::Device) -> wgpu::ShaderModule {
	device.create_shader_module(wgpu::ShaderModuleDescriptor {
		label: Some("sky.wgsl"),
		source: wgpu::ShaderSource::Wgsl(format!("{SHADER}\n{XR_SHADER}").into()),
	})
}

pub(crate) fn cube_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
	device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
		label: Some("sky bindings"),
		entries: &[
			wgpu::BindGroupLayoutEntry {
				binding: 0,
				visibility: wgpu::ShaderStages::FRAGMENT,
				ty: wgpu::BindingType::Texture {
					sample_type: wgpu::TextureSampleType::Float { filterable: true },
					view_dimension: wgpu::TextureViewDimension::Cube,
					multisampled: false,
				},
				count: None,
			},
			wgpu::BindGroupLayoutEntry {
				binding: 1,
				visibility: wgpu::ShaderStages::FRAGMENT,
				ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
				count: None,
			},
			wgpu::BindGroupLayoutEntry {
				binding: 2,
				visibility: wgpu::ShaderStages::FRAGMENT,
				ty: wgpu::BindingType::Buffer {
					ty: wgpu::BufferBindingType::Uniform,
					has_dynamic_offset: false,
					min_binding_size: None,
				},
				count: None,
			},
		],
	})
}

pub(crate) fn cube_group(
	device: &wgpu::Device, layout: &wgpu::BindGroupLayout, cube: &wgpu::TextureView,
	sampler: &wgpu::Sampler, params: &wgpu::Buffer,
) -> wgpu::BindGroup {
	device.create_bind_group(&wgpu::BindGroupDescriptor {
		label: Some("sky bindings"),
		layout,
		entries: &[
			wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(cube) },
			wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
			wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
		],
	})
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

pub(crate) fn sampler(device: &wgpu::Device) -> wgpu::Sampler {
	device.create_sampler(&wgpu::SamplerDescriptor {
		label: Some("sky sampler"),
		address_mode_u: wgpu::AddressMode::ClampToEdge,
		address_mode_v: wgpu::AddressMode::ClampToEdge,
		address_mode_w: wgpu::AddressMode::ClampToEdge,
		mag_filter: wgpu::FilterMode::Linear,
		min_filter: wgpu::FilterMode::Linear,
		mipmap_filter: wgpu::MipmapFilterMode::Linear,
		..Default::default()
	})
}

pub(crate) fn params_buffer(device: &wgpu::Device) -> wgpu::Buffer {
	device.create_buffer(&wgpu::BufferDescriptor {
		label: Some("sky params"),
		size: PARAMS_BYTES as u64,
		usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
		mapped_at_creation: false,
	})
}

fn open() -> Result<(wgpu::Device, wgpu::Queue), GpuError> {
	let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
	let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
		.map_err(|_| GpuError::NoAdapter)?;
	let limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
	block_on(adapter.request_device(&wgpu::DeviceDescriptor {
		label: Some("worldspace"),
		required_limits: limits,
		..Default::default()
	}))
	.map_err(GpuError::Device)
}

pub(crate) fn upload_cubemap(
	device: &wgpu::Device, queue: &wgpu::Queue, cubemap: &Cubemap,
) -> wgpu::Texture {
	let size = cubemap.size;
	let texture = device.create_texture(&wgpu::TextureDescriptor {
		label: Some("sky cubemap"),
		size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: FACES as u32 },
		mip_level_count: size.ilog2() + 1,
		sample_count: 1,
		dimension: wgpu::TextureDimension::D2,
		format: wgpu::TextureFormat::Rgba8UnormSrgb,
		usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
		view_formats: &[],
	});
	for (layer, levels) in cubemap.faces.iter().enumerate() {
		for (level, pixels) in levels.iter().enumerate() {
			let edge = (size >> level).max(1);
			queue.write_texture(
				wgpu::TexelCopyTextureInfo {
					texture: &texture,
					mip_level: level as u32,
					origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 },
					aspect: wgpu::TextureAspect::All,
				},
				&expand(pixels),
				wgpu::TexelCopyBufferLayout {
					offset: 0,
					bytes_per_row: Some(edge * 4),
					rows_per_image: Some(edge),
				},
				wgpu::Extent3d { width: edge, height: edge, depth_or_array_layers: 1 },
			);
		}
	}
	texture
}

pub(crate) fn view(
	texture: &wgpu::Texture, dimension: wgpu::TextureViewDimension, label: &str,
) -> wgpu::TextureView {
	texture.create_view(&wgpu::TextureViewDescriptor {
		label: Some(label),
		format: None,
		dimension: Some(dimension),
		usage: None,
		aspect: wgpu::TextureAspect::All,
		base_mip_level: 0,
		mip_level_count: None,
		base_array_layer: 0,
		array_layer_count: None,
	})
}

fn target_view(texture: &wgpu::Texture) -> wgpu::TextureView {
	view(texture, wgpu::TextureViewDimension::D2, "sky frame")
}

fn pipeline(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> wgpu::RenderPipeline {
	let module = module(device);
	let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
		label: Some("sky"),
		bind_group_layouts: &[Some(layout)],
		immediate_size: 0,
	});
	device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
		label: Some("sky"),
		layout: Some(&pipeline_layout),
		vertex: wgpu::VertexState {
			module: &module,
			entry_point: Some("vertex"),
			compilation_options: wgpu::PipelineCompilationOptions::default(),
			buffers: &[],
		},
		primitive: wgpu::PrimitiveState::default(),
		depth_stencil: None,
		multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
		fragment: Some(wgpu::FragmentState {
			module: &module,
			entry_point: Some("fragment"),
			compilation_options: wgpu::PipelineCompilationOptions::default(),
			targets: &[Some(wgpu::ColorTargetState {
				format: wgpu::TextureFormat::Rgba8UnormSrgb,
				blend: None,
				write_mask: wgpu::ColorWrites::ALL,
			})],
		}),
		multiview_mask: None,
		cache: None,
	})
}

fn eye_pipeline(
	device: &wgpu::Device, cube: &wgpu::BindGroupLayout, lens: &wgpu::BindGroupLayout,
	target: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
	let module = module(device);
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

fn render_to_pixels(
	device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32,
	draw: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::TextureView),
) -> Result<Vec<u8>, GpuError> {
	let target = device.create_texture(&wgpu::TextureDescriptor {
		label: Some("sky frame"),
		size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
		mip_level_count: 1,
		sample_count: 1,
		dimension: wgpu::TextureDimension::D2,
		format: wgpu::TextureFormat::Rgba8UnormSrgb,
		usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
		view_formats: &[],
	});
	let padded = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
	let readback = device.create_buffer(&wgpu::BufferDescriptor {
		label: Some("sky readback"),
		size: u64::from(padded) * u64::from(height),
		usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
		mapped_at_creation: false,
	});
	let mut encoder =
		device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sky") });
	draw(&mut encoder, &target_view(&target));
	encoder.copy_texture_to_buffer(
		wgpu::TexelCopyTextureInfo {
			texture: &target,
			mip_level: 0,
			origin: wgpu::Origin3d::ZERO,
			aspect: wgpu::TextureAspect::All,
		},
		wgpu::TexelCopyBufferInfo {
			buffer: &readback,
			layout: wgpu::TexelCopyBufferLayout {
				offset: 0,
				bytes_per_row: Some(padded),
				rows_per_image: None,
			},
		},
		wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
	);
	queue.submit(Some(encoder.finish()));
	read_back(device, &readback, padded, width, height)
}

fn eye_bytes(pose: EyePose) -> [u8; EYE_BYTES] {
	let right = pose.facing * Vec3::X;
	let up = pose.facing * Vec3::Y;
	let back = pose.facing * Vec3::Z;
	let values: [f32; 24] = [
		right.x,
		right.y,
		right.z,
		0.0,
		up.x,
		up.y,
		up.z,
		0.0,
		back.x,
		back.y,
		back.z,
		0.0,
		pose.tan[0],
		pose.tan[1],
		pose.tan[2],
		pose.tan[3],
		pose.origin.x,
		pose.origin.y,
		pose.origin.z,
		1.0,
		pose.resolution[0] as f32,
		pose.resolution[1] as f32,
		0.0,
		0.0,
	];
	let mut bytes = [0_u8; EYE_BYTES];
	for (at, value) in bytes.chunks_exact_mut(4).zip(values) {
		at.copy_from_slice(&value.to_le_bytes());
	}
	bytes
}

fn read_back(
	device: &wgpu::Device, buffer: &wgpu::Buffer, padded: u32, width: u32, height: u32,
) -> Result<Vec<u8>, GpuError> {
	let (sender, receiver) = std::sync::mpsc::channel();
	buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
		let _ = sender.send(result);
	});
	device
		.poll(wgpu::PollType::wait_indefinitely())
		.map_err(|error| GpuError::Readback(error.to_string()))?;
	receiver
		.recv()
		.map_err(|error| GpuError::Readback(error.to_string()))?
		.map_err(|error| GpuError::Readback(error.to_string()))?;
	let mapped = buffer.slice(..).get_mapped_range();
	let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
	for row in mapped.chunks_exact(padded as usize) {
		pixels.extend_from_slice(&row[..width as usize * 4]);
	}
	drop(mapped);
	buffer.unmap();
	Ok(pixels)
}

fn expand(rgb: &[u8]) -> Vec<u8> {
	let mut rgba = Vec::with_capacity(rgb.len() / 3 * 4);
	for pixel in rgb.chunks_exact(3) {
		rgba.extend_from_slice(pixel);
		rgba.push(255);
	}
	rgba
}

pub(crate) fn params_bytes(look: &Look, frame: Frame) -> [u8; PARAMS_BYTES] {
	let light = crate::sky::ambient(look);
	let params: [[f32; 4]; 10] = [
		[frame.width as f32, frame.height as f32, frame.time, 0.0],
		[look.aurora_band, look.aurora_rise, look.aurora_fall, look.aurora_intensity],
		[look.aurora_hue_span, look.ray_cells, look.ray_fine, look.ray_fine_gain],
		[look.aurora_low.x, look.aurora_low.y, look.aurora_low.z, 0.0],
		[look.aurora_high.x, look.aurora_high.y, look.aurora_high.z, 0.0],
		[look.lake_f0, look.lake_mirror, look.mist, look.mist_fall],
		[look.lake.x, look.lake.y, look.lake.z, look.snow],
		[look.snow_colour.x, look.snow_colour.y, look.snow_colour.z, 0.0],
		[look.horizon.x, look.horizon.y, look.horizon.z, 0.0],
		[light.x, light.y, light.z, 0.0],
	];
	let mut bytes = [0_u8; PARAMS_BYTES];
	for (chunk, values) in bytes.chunks_exact_mut(16).zip(params) {
		for (at, value) in chunk.chunks_exact_mut(4).zip(values) {
			at.copy_from_slice(&value.to_le_bytes());
		}
	}
	bytes
}

fn block_on<F: Future>(future: F) -> F::Output {
	struct Unpark(std::thread::Thread);

	impl Wake for Unpark {
		fn wake(self: Arc<Self>) {
			self.0.unpark();
		}
	}

	let mut future = std::pin::pin!(future);
	let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
	let mut context = Context::from_waker(&waker);
	loop {
		match future.as_mut().poll(&mut context) {
			Poll::Ready(value) => return value,
			Poll::Pending => std::thread::park(),
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_forward_facing_eye_has_world_axes() {
		let pose = EyePose {
			origin: Vec3::new(0.0, 1.7, 0.0),
			facing: Quat::IDENTITY,
			tan: [-0.1_f32.tan(), 0.1_f32.tan(), (-0.1_f32).tan(), 0.1_f32.tan()],
			resolution: [100, 50],
		};
		let bytes = eye_bytes(pose);
		let read = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
		assert_eq!([read(0), read(4), read(8)], [1.0, 0.0, 0.0], "+x is right");
		assert_eq!([read(16), read(20), read(24)], [0.0, 1.0, 0.0], "+y is up");
		assert_eq!([read(32), read(36), read(40)], [0.0, 0.0, 1.0], "+z is back");
		assert!((read(52) - 0.1_f32.tan()).abs() < 1e-6, "right tangent");
		assert!((read(56) - (-0.1_f32).tan()).abs() < 1e-6, "down tangent");
		assert_eq!([read(64), read(68), read(72)], [0.0, 1.7, 0.0], "where the eye stands");
		assert_eq!([read(80), read(84)], [100.0, 50.0], "resolution");
	}

	#[test]
	fn a_quarter_turned_eye_faces_its_left() {
		let pose = EyePose {
			origin: Vec3::ZERO,
			facing: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
			tan: [-0.1, 0.1, -0.1, 0.1],
			resolution: [1, 1],
		};
		let bytes = eye_bytes(pose);
		let read = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
		assert!(read(0).abs() < 1e-6, "right x");
		assert!((read(8) - -1.0).abs() < 1e-6, "back x: the eye looks down -x");
	}

	#[test]
	fn standing_a_step_apart_moves_the_ice_and_not_the_sky() {
		let size = 16;
		let faces: [Vec<u8>; FACES] =
			std::array::from_fn(|face| crate::render::face_pixels(&Look::ORIGINAL, face, size));
		let cubemap = crate::mips::read(&crate::mips::cubemap(&faces, size)).expect("round trip");
		let pose = |origin| EyePose {
			origin,
			facing: Quat::IDENTITY,
			tan: [-1.05, 1.05, -1.05, 1.05],
			resolution: [64, 64],
		};
		let look = Look::ORIGINAL;
		let Ok(here) = eye_frame(&cubemap, &look, pose(Vec3::new(0.0, 1.7, 0.0)), 0.0) else {
			return;
		};
		let there = eye_frame(&cubemap, &look, pose(Vec3::new(1.0, 1.7, 0.0)), 0.0).expect("a step");
		let row = 64 * 4;
		assert_eq!(&here[..row * 8], &there[..row * 8], "the sky moved with the head");
		assert_ne!(
			&here[here.len() - row * 16..],
			&there[there.len() - row * 16..],
			"the ice underfoot did not move"
		);
	}

	#[test]
	fn a_flat_cubemap_comes_back_flat() {
		let size = 8;
		let faces: [Vec<u8>; FACES] = std::array::from_fn(|_| vec![40_u8; (size * size * 3) as usize]);
		let cubemap = crate::mips::read(&crate::mips::cubemap(&faces, size)).expect("round trip");
		let look = Look { aurora_intensity: 0.0, ..Look::ORIGINAL };
		let Ok(sky) = Sky::new(&cubemap, &look) else {
			return;
		};
		let frame = Frame { width: 16, height: 8, time: 0.0 };
		let pixels = sky.frame(frame).expect("readback");
		assert_eq!(pixels.len(), 16 * 8 * 4, "one RGBA quad per pixel");
		for pixel in pixels.chunks_exact(4) {
			assert!(pixel[..3].iter().all(|&byte| byte.abs_diff(40) <= 1), "{pixel:?}");
			assert_eq!(pixel[3], 255, "alpha");
		}
	}
}
