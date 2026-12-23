#![expect(
	clippy::as_conversions,
	clippy::cast_possible_truncation,
	reason = "a face edge and the six faces are small non-negative counts"
)]

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::sync::LazyLock;

use rayon::prelude::*;

use crate::cube::FACES;
use crate::srgb;

pub const MAGIC: &[u8; 8] = b"VFRNSKY1";

static TO_LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
	std::array::from_fn(|byte| srgb::decode(u8::try_from(byte).expect("a byte value is under 256")))
});

/// # Panics
#[must_use]
pub fn chain(face: &[u8], size: u32) -> Vec<Vec<u8>> {
	let mut edge = size as usize;
	assert_eq!(face.len(), edge * edge * 3, "face is not {size}x{size} RGB");
	let mut levels = vec![face.to_vec()];
	while edge > 1 {
		let smaller = halve(&levels[levels.len() - 1], edge);
		levels.push(smaller);
		edge = (edge / 2).max(1);
	}
	levels
}

#[must_use]
pub fn cubemap(faces: &[Vec<u8>; FACES], size: u32) -> Vec<u8> {
	let chains: Vec<Vec<Vec<u8>>> = faces.par_iter().map(|face| chain(face, size)).collect();
	let levels = size.ilog2() + 1;
	let mut bytes = Vec::new();
	bytes.extend_from_slice(MAGIC);
	bytes.extend_from_slice(&size.to_le_bytes());
	bytes.extend_from_slice(&levels.to_le_bytes());
	bytes.extend_from_slice(&(FACES as u32).to_le_bytes());
	for chain in &chains {
		for level in chain {
			bytes.extend_from_slice(level);
		}
	}
	bytes
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cubemap {
	pub size: u32,
	pub faces: [Vec<Vec<u8>>; FACES],
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReadError {
	Magic,
	Header,
	Length { expected: usize, got: usize },
}

impl Display for ReadError {
	fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
		match self {
			ReadError::Magic => f.write_str("not a cubemap file"),
			ReadError::Header => f.write_str("the header is not a cubemap's"),
			ReadError::Length { expected, got } => {
				write!(f, "{got} bytes where the levels need {expected}")
			}
		}
	}
}

impl Error for ReadError {}

pub fn read(bytes: &[u8]) -> Result<Cubemap, ReadError> {
	if bytes.len() < 20 || &bytes[..8] != MAGIC {
		return Err(ReadError::Magic);
	}
	let header = &bytes[..20];
	let field =
		|at: usize| u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]]);
	let (size, levels, faces) = (field(8), field(12), field(16));
	if size == 0 || levels != size.ilog2() + 1 || faces != FACES as u32 {
		return Err(ReadError::Header);
	}
	let mut expected = Some(20_usize);
	for level in 0..levels {
		let edge = (size >> level).max(1) as usize;
		expected = expected.and_then(|total| {
			let level_bytes = edge.checked_mul(edge)?.checked_mul(3 * FACES)?;
			total.checked_add(level_bytes)
		});
	}
	let expected = expected.ok_or(ReadError::Header)?;
	if expected != bytes.len() {
		return Err(ReadError::Length { expected, got: bytes.len() });
	}
	let mut chains: [Vec<Vec<u8>>; FACES] =
		std::array::from_fn(|_| Vec::with_capacity(levels as usize));
	let mut at = 20;
	for chain in &mut chains {
		for level in 0..levels {
			let edge = (size >> level).max(1) as usize;
			let len = edge * edge * 3;
			chain.push(bytes[at..at + len].to_vec());
			at += len;
		}
	}
	Ok(Cubemap { size, faces: chains })
}

fn halve(pixels: &[u8], edge: usize) -> Vec<u8> {
	let to = (edge / 2).max(1);
	(0..to)
		.into_par_iter()
		.flat_map_iter(|y| {
			let mut row = Vec::with_capacity(to * 3);
			for x in 0..to {
				let mut sum = [0.0_f32; 3];
				for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
					let sy = (2 * y + dy).min(edge - 1);
					let sx = (2 * x + dx).min(edge - 1);
					let at = (sy * edge + sx) * 3;
					for (channel, total) in sum.iter_mut().enumerate() {
						*total += TO_LINEAR[usize::from(pixels[at + channel])];
					}
				}
				row.extend(sum.map(|total| srgb::encode(total / 4.0)));
			}
			row
		})
		.collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_chain_runs_down_to_one_texel() {
		for (size, edges) in [
			(1280_u32, vec![1280_u32, 640, 320, 160, 80, 40, 20, 10, 5, 2, 1]),
			(5, vec![5_u32, 2, 1]),
			(3, vec![3_u32, 1]),
			(2, vec![2_u32, 1]),
		] {
			let face = vec![0_u8; size as usize * size as usize * 3];
			let levels = chain(&face, size);
			assert_eq!(levels.len(), size.ilog2() as usize + 1, "level count for {size}");
			assert_eq!(levels.len(), edges.len(), "edges for {size}");
			for (level, edge) in levels.iter().zip(&edges) {
				let expected = edge * edge * 3;
				assert_eq!(level.len(), expected as usize, "size {edge} of {size}");
			}
		}
	}

	#[test]
	fn blocks_average_in_linear_light() {
		let mut face = vec![255_u8; 2 * 2 * 3];
		face[..3].fill(0);
		face[9..12].fill(0);
		let levels = chain(&face, 2);
		assert_eq!(levels[1], [188, 188, 188], "half black, half white");
	}

	#[test]
	fn a_flat_face_stays_flat() {
		let face = vec![200_u8; 8 * 8 * 3];
		for level in chain(&face, 8) {
			assert!(level.iter().all(|&byte| byte == 200), "a level drifted");
		}
	}

	#[test]
	fn a_cubemap_file_reads_back_what_was_written() {
		let size = 4;
		let faces: [Vec<u8>; FACES] = std::array::from_fn(|face| {
			let mut face_bytes = vec![[0_u8, 40, 90, 130, 180, 220][face]; 4 * 4 * 3];
			face_bytes[0] = 255;
			face_bytes
		});
		let cubemap_file = cubemap(&faces, size);
		let cubemap = read(&cubemap_file).expect("the writer's own file");
		assert_eq!(cubemap.size, size, "the face edge");
		for (face, levels) in cubemap.faces.iter().enumerate() {
			assert_eq!(levels, &chain(&faces[face], size), "face {face}");
		}
	}

	#[test]
	fn a_damaged_cubemap_file_is_refused() {
		let faces: [Vec<u8>; FACES] = std::array::from_fn(|_| vec![0_u8; 4 * 4 * 3]);
		let good = cubemap(&faces, 4);
		assert_eq!(read(&good[..12]), Err(ReadError::Magic), "short");
		let mut wrong_magic = good.clone();
		wrong_magic[0] = b'X';
		assert_eq!(read(&wrong_magic), Err(ReadError::Magic), "magic");
		assert_eq!(
			read(&good[..good.len() - 1]),
			Err(ReadError::Length { expected: good.len(), got: good.len() - 1 }),
			"truncated"
		);
		let mut wrong_faces = good;
		wrong_faces[16..20].copy_from_slice(&5_u32.to_le_bytes());
		assert_eq!(read(&wrong_faces), Err(ReadError::Header), "five faces");
	}

	#[test]
	fn the_cubemap_file_has_a_header_and_every_level() {
		let size = 4;
		let faces: [Vec<u8>; FACES] =
			std::array::from_fn(|face| vec![[0_u8, 1, 2, 3, 4, 5][face]; 4 * 4 * 3]);
		let bytes = cubemap(&faces, size);
		assert!(bytes.starts_with(MAGIC), "the magic is missing");
		assert_eq!(bytes[8..12], 4_u32.to_le_bytes(), "the face edge");
		assert_eq!(bytes[12..16], 3_u32.to_le_bytes(), "the level count: 4, 2, 1");
		assert_eq!(bytes[16..20], (FACES as u32).to_le_bytes(), "the face count");
		let texels = 4 * 4 + 2 * 2 + 1;
		assert_eq!(bytes.len(), 20 + FACES * texels * 3, "header plus every level");
	}
}
