#![expect(
	clippy::as_conversions,
	clippy::cast_possible_truncation,
	clippy::cast_precision_loss,
	clippy::cast_sign_loss,
	reason = "pixel coordinates are small non-negative integers, cast to f32 for the shader's arithmetic and back"
)]

use std::f32::consts::{PI, TAU};

use glam::Vec2;
use rayon::prelude::*;

use crate::cube;
use crate::sky::{self, Look};
use crate::srgb;

#[must_use]
pub fn face_pixels(look: &Look, face: usize, size: u32) -> Vec<u8> {
	let step = 2.0 / size as f32;
	let edge = size as usize;
	(0..edge * edge)
		.into_par_iter()
		.flat_map_iter(|index| {
			let (x, y) = (index % edge, index / edge);
			let ndc = Vec2::new(
				-1.0 + 2.0 * (x as f32 + 0.5) / size as f32,
				-1.0 + 2.0 * (y as f32 + 0.5) / size as f32,
			);
			let color = sky::face_pixel(look, face, ndc, step);
			[srgb::encode(color.x), srgb::encode(color.y), srgb::encode(color.z)]
		})
		.collect()
}

#[must_use]
pub fn equirect(faces: &[Vec<u8>; cube::FACES], size: u32) -> Vec<u8> {
	let edge = size as usize;
	let expected = edge * edge * 3;
	for (index, pixels) in faces.iter().enumerate() {
		assert_eq!(pixels.len(), expected, "face {index} is not {size}x{size} RGB");
	}
	let last_texel = edge.saturating_sub(1);
	let (width, height) = (edge * 2, edge);
	(0..width * height)
		.into_par_iter()
		.flat_map_iter(|index| {
			let (x, y) = (index % width, index / width);
			let lon = ((x as f32 + 0.5) / width as f32 - 0.5) * TAU;
			let lat = (0.5 - (y as f32 + 0.5) / height as f32) * PI;
			let (face, q) = cube::face_point(sky::direction(lon, lat));
			let texel = |at: f32| ((at * 0.5 + 0.5) * size as f32) as usize;
			let (px, py) = (texel(q.x).min(last_texel), texel(q.y).min(last_texel));
			let at = (py * edge + px) * 3;
			let pixels = &faces[face];
			[pixels[at], pixels[at + 1], pixels[at + 2]]
		})
		.collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	const FACE_BYTES: [u8; cube::FACES] = [0, 40, 80, 120, 160, 200];

	#[test]
	fn face_pixels_are_one_rgb_triple_per_texel() {
		let pixels = face_pixels(&Look::ORIGINAL, 0, 4);
		assert_eq!(pixels.len(), 4 * 4 * 3, "one triple per texel");
		let row = 4 * 3;
		let bottom = &pixels[pixels.len() - row..];
		assert_ne!(&pixels[..row], bottom, "the top and bottom rows match");
	}

	#[test]
	fn equirect_shows_every_face() {
		let size = 16;
		let face_bytes = size as usize * size as usize * 3;
		let faces: [Vec<u8>; cube::FACES] =
			std::array::from_fn(|face| vec![FACE_BYTES[face]; face_bytes]);
		let panorama = equirect(&faces, size);
		assert_eq!(panorama.len(), face_bytes * 2, "2:1 panorama");
		let mut seen: Vec<u8> = panorama.chunks_exact(3).map(|pixel| pixel[0]).collect();
		seen.sort_unstable();
		seen.dedup();
		assert_eq!(seen, FACE_BYTES, "each face should appear in the panorama");
	}
}
