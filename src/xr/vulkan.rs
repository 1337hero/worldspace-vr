//! A wgpu device on Vulkan that carries the extensions SteamVR's OpenXR runtime
//! asks for. wgpu's own instance does not enable them and offers no way to add
//! them, so the Vulkan instance and device are opened here and handed to wgpu.

use std::ffi::{CStr, CString, c_char, c_void};

use ash::vk::Handle;
use openxr as xr;
use wgpu::MemoryBudgetThresholds;
use wgpu_hal::api::Vulkan as Vk;

use super::Error;

/// The socket wgpu was built for: index 0 is the only queue family wgpu opens,
/// and its first queue is the one it submits on.
const QUEUE_FAMILY: u32 = 0;
const QUEUE: u32 = 0;

/// The Vulkan version to ask for when the runtime's ceiling allows it.
const WANTED: xr::Version = xr::Version::new(1, 2, 0);

pub(super) struct Opened {
	pub device: wgpu::Device,
	pub queue: wgpu::Queue,
	pub session: xr::vulkan::SessionCreateInfo,
}

pub(super) fn open(instance: &xr::Instance, system: xr::SystemId) -> Result<Opened, Error> {
	let requirements = instance
		.graphics_requirements::<xr::Vulkan>(system)
		.map_err(|code| super::failed("no Vulkan requirements", code))?;
	let version = WANTED.min(requirements.max_api_version_supported);
	if version < requirements.min_api_version_supported {
		return Err(Error::Vulkan(format!(
			"the runtime wants Vulkan {version} or newer, its ceiling is {}",
			requirements.max_api_version_supported
		)));
	}
	let vk_version =
		ash::vk::make_api_version(0, version.major().into(), version.minor().into(), version.patch());

	// SAFETY: the Vulkan loader is a system library with no per-process state
	// this call could race.
	let entry = unsafe { ash::Entry::load() }
		.map_err(|error| Error::Vulkan(format!("no Vulkan loader: {error}")))?;
	let flags = wgpu::InstanceFlags::default().with_env();
	let mut instance_names = wgpu_hal::vulkan::Instance::desired_extensions(&entry, vk_version, flags)
		.map_err(|error| Error::Vulkan(format!("instance extensions: {error:?}")))?;
	let asked = instance
		.vulkan_legacy_instance_extensions(system)
		.map_err(|code| super::failed("no Vulkan instance extensions", code))?;
	for name in asked.split_whitespace() {
		instance_names.push(leak(name)?);
	}
	instance_names.sort_unstable();
	instance_names.dedup();

	let vk_instance = create_instance(&entry, &instance_names, vk_version)?;
	let raw_instance = vk_instance.handle().as_raw() as *const c_void;
	// SAFETY: `raw_instance` is the instance just created; the runtime only
	// chose its own instance in the `khr_vulkan_enable2` case.
	let chosen = unsafe { instance.vulkan_graphics_device(system, raw_instance) }
		.map_err(|code| super::failed("no Vulkan device for the runtime", code))?;
	let physical = ash::vk::PhysicalDevice::from_raw(chosen as u64);

	let hal_instance = unsafe {
		wgpu_hal::vulkan::Instance::from_raw(
			entry.clone(),
			vk_instance.clone(),
			vk_version,
			0,
			None,
			instance_names,
			flags,
			MemoryBudgetThresholds::default(),
			has_nv_optimus(&entry),
			None,
		)
	}
	.map_err(|error| Error::Vulkan(format!("wgpu will not take the instance: {error:?}")))?;
	let exposed = hal_instance.expose_adapter(physical).ok_or_else(|| {
		Error::Vulkan(String::from("the runtime's Vulkan device is not one wgpu can open"))
	})?;

	let features = wgpu::Features::empty();
	let mut device_names = exposed.adapter.required_device_extensions(features);
	let asked = instance
		.vulkan_legacy_device_extensions(system)
		.map_err(|code| super::failed("no Vulkan device extensions", code))?;
	for name in asked.split_whitespace() {
		device_names.push(leak(name)?);
	}
	device_names.sort_unstable();
	device_names.dedup();

	let vk_device = create_device(&vk_instance, physical, &exposed.adapter, &device_names, features)?;
	let session = xr::vulkan::SessionCreateInfo {
		instance: raw_instance,
		physical_device: chosen,
		device: vk_device.handle().as_raw() as *const c_void,
		queue_family_index: QUEUE_FAMILY,
		queue_index: QUEUE,
	};
	let open_device = unsafe {
		exposed.adapter.device_from_raw(
			vk_device,
			None,
			&device_names,
			features,
			&wgpu::Limits::defaults(),
			&wgpu::MemoryHints::Performance,
			QUEUE_FAMILY,
			QUEUE,
		)
	}
	.map_err(|error| Error::Vulkan(format!("wgpu will not take the device: {error:?}")))?;

	// SAFETY: the instance and the adapter came from each other above.
	let wgpu_instance = unsafe { wgpu::Instance::from_hal::<Vk>(hal_instance) };
	let adapter = unsafe { wgpu_instance.create_adapter_from_hal(exposed) };
	let limits = adapter.limits();
	// SAFETY: the device was opened on this adapter with the same features.
	let (device, queue) = unsafe {
		adapter.create_device_from_hal(
			open_device,
			&wgpu::DeviceDescriptor {
				label: Some("worldspace xr"),
				required_features: features,
				required_limits: limits,
				..Default::default()
			},
		)
	}
	.map_err(|error| Error::Vulkan(format!("wgpu device: {error}")))?;
	Ok(Opened { device, queue, session })
}

fn create_instance(
	entry: &ash::Entry, names: &[&CStr], version: u32,
) -> Result<ash::Instance, Error> {
	let name_ptrs: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
	let app_name = c"worldspace";
	let app = ash::vk::ApplicationInfo::default()
		.application_name(app_name)
		.application_version(1)
		.engine_name(app_name)
		.engine_version(1)
		.api_version(version);
	let info =
		ash::vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&name_ptrs);
	// SAFETY: every name in `names` was returned by the loader or wgpu.
	unsafe { entry.create_instance(&info, None) }
		.map_err(|error| Error::Vulkan(format!("no Vulkan instance: {error}")))
}

fn create_device(
	instance: &ash::Instance, physical: ash::vk::PhysicalDevice, adapter: &wgpu_hal::vulkan::Adapter,
	names: &[&'static CStr], features: wgpu::Features,
) -> Result<ash::Device, Error> {
	let mut enabled = adapter.physical_device_features(names, features);
	let families = [ash::vk::DeviceQueueCreateInfo::default()
		.queue_family_index(QUEUE_FAMILY)
		.queue_priorities(&[1.0])];
	let name_ptrs: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
	let info = enabled
		.add_to_device_create(ash::vk::DeviceCreateInfo::default().queue_create_infos(&families))
		.enabled_extension_names(&name_ptrs);
	// SAFETY: the physical device is the runtime's, and `enabled` names features
	// and extensions the adapter said it supports.
	unsafe { instance.create_device(physical, &info, None) }
		.map_err(|error| Error::Vulkan(format!("no Vulkan device: {error}")))
}

fn has_nv_optimus(entry: &ash::Entry) -> bool {
	// SAFETY: no instance is needed to list the loader's layers.
	let layers = unsafe { entry.enumerate_instance_layer_properties() };
	layers.is_ok_and(|layers| {
		layers
			.iter()
			.any(|layer| layer.layer_name_as_c_str().is_ok_and(|name| name == c"VK_LAYER_NV_optimus"))
	})
}

/// The runtime hands over extension names at run time, and wgpu-hal wants them
/// for the life of the process. One small leak each, once per session.
fn leak(name: &str) -> Result<&'static CStr, Error> {
	let name =
		CString::new(name).map_err(|error| Error::Vulkan(format!("extension name {name}: {error}")))?;
	let name: &'static CStr = Box::leak(name.into_boxed_c_str());
	Ok(name)
}
