use glam::{Vec2, Vec3};

pub const FACES: usize = 6;

#[must_use]
pub fn face_direction(face: usize, p: Vec2) -> Vec3 {
	assert!(face < FACES, "face {face} out of 0..{FACES}");
	match face {
		0 => Vec3::new(1.0, -p.y, -p.x),
		1 => Vec3::new(-1.0, -p.y, p.x),
		2 => Vec3::new(p.x, 1.0, p.y),
		3 => Vec3::new(p.x, -1.0, -p.y),
		4 => Vec3::new(p.x, -p.y, 1.0),
		_ => Vec3::new(-p.x, -p.y, -1.0),
	}
}

#[must_use]
pub fn face_point(dir: Vec3) -> (usize, Vec2) {
	let (ax, ay, az) = (dir.x.abs(), dir.y.abs(), dir.z.abs());
	if ax >= ay && ax >= az {
		let q = if dir.x > 0.0 { -dir.z } else { dir.z };
		(usize::from(dir.x <= 0.0), Vec2::new(q, -dir.y) / ax)
	} else if ay >= az {
		let q = if dir.y > 0.0 { dir.z } else { -dir.z };
		(2 + usize::from(dir.y <= 0.0), Vec2::new(dir.x, q) / ay)
	} else {
		let q = if dir.z > 0.0 { dir.x } else { -dir.x };
		(4 + usize::from(dir.z <= 0.0), Vec2::new(q, -dir.y) / az)
	}
}

#[cfg(test)]
mod tests {
	#![expect(
		clippy::as_conversions,
		clippy::cast_precision_loss,
		reason = "the test's lattice indices are small integers, exact in f32"
	)]

	use std::f32::consts::{FRAC_PI_2, TAU};

	use super::*;
	use crate::sky::direction;

	#[test]
	fn face_point_and_face_direction_are_inverses() {
		for i in 0..96 {
			for j in 0..47 {
				let lon = i as f32 / 96.0 * TAU;
				let lat = (j as f32 / 47.0 - 0.5) * 2.0 * FRAC_PI_2;
				let dir = direction(lon, lat);
				let (face, q) = face_point(dir);
				let back = face_direction(face, q).normalize();
				assert!((back - dir).length() < 1e-4, "{dir:?} came back as {back:?}");
			}
		}
	}

	#[test]
	fn face_points_stay_on_the_face() {
		for i in 0..96 {
			for j in 0..47 {
				let lon = i as f32 / 96.0 * TAU;
				let lat = (j as f32 / 47.0 - 0.5) * 2.0 * FRAC_PI_2;
				let (_, q) = face_point(direction(lon, lat));
				assert!(q.x.abs() <= 1.0 + 1e-5 && q.y.abs() <= 1.0 + 1e-5, "{q:?}");
			}
		}
	}

	#[test]
	#[should_panic(expected = "face 6 out of 0..6")]
	fn a_face_outside_the_cube_is_a_bug() {
		let _ = face_direction(FACES, Vec2::ZERO);
	}
}
