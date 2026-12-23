#[must_use]
#[expect(
	clippy::as_conversions,
	clippy::cast_possible_truncation,
	clippy::cast_sign_loss,
	reason = "the curve maps 0..=1 into 0..=1, so the rounded value is in 0..=255"
)]
pub fn encode(linear: f32) -> u8 {
	let c = linear.clamp(0.0, 1.0);
	let srgb = if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
	(srgb * 255.0).round() as u8
}

#[must_use]
pub fn decode(byte: u8) -> f32 {
	let c = f32::from(byte) / 255.0;
	if c <= 0.040_45 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn encode_matches_the_srgb_transfer_curve() {
		assert_eq!(encode(0.0), 0);
		assert_eq!(encode(1.0), 255);
		assert_eq!(encode(0.5), 188);
		assert_eq!(encode(0.002), 7);
	}

	#[test]
	fn encode_clamps_outside_the_cube_face_range() {
		assert_eq!(encode(-1.0), 0);
		assert_eq!(encode(2.0), 255);
	}

	#[test]
	fn decode_undoes_encode_on_every_byte() {
		for byte in u8::MIN..=u8::MAX {
			assert_eq!(encode(decode(byte)), byte, "byte {byte}");
		}
	}
}
