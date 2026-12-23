#![expect(
	clippy::as_conversions,
	clippy::cast_possible_truncation,
	clippy::cast_precision_loss,
	clippy::cast_sign_loss,
	reason = "the shader's own arithmetic in its own types: f32 lattice indices, wrapping u32 hashes, truncating float-to-int steps"
)]

use std::f32::consts::PI;

use glam::{Vec2, Vec3};

const NOISE_SEED: u32 = 305;
const AMBIENT_LAT: f32 = 0.4;
const AROUND: i32 = 251;
const RIDGE_BASE: f32 = 0.006;
const NEAR_BASE: f32 = 0.003;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
	pub horizon: Vec3,
	pub zenith: Vec3,
	pub star_cells: f32,
	pub star_threshold: f32,
	pub star_span: f32,
	pub star_glow: f32,
	pub star_colour: Vec3,
	pub aurora_band: f32,
	pub aurora_rise: f32,
	pub aurora_fall: f32,
	pub aurora_intensity: f32,
	pub aurora_low: Vec3,
	pub aurora_high: Vec3,
	pub aurora_hue_span: f32,
	pub ray_cells: f32,
	pub ray_fine: f32,
	pub ray_fine_gain: f32,
	pub far_height: f32,
	pub near_height: f32,
	pub haze: f32,
	pub near: Vec3,
	pub snow: f32,
	pub snow_line: f32,
	pub snow_fade: f32,
	pub snow_colour: Vec3,
	pub snow_near: f32,
	pub lake_mirror: f32,
	pub lake_f0: f32,
	pub lake_gain: f32,
	pub lake: Vec3,
	pub mist: f32,
	pub mist_fall: f32,
}

impl Look {
	pub const ORIGINAL: Look = Look {
		horizon: Vec3::new(0.010, 0.018, 0.034),
		zenith: Vec3::new(0.002, 0.004, 0.010),
		star_cells: 220.0,
		star_threshold: 0.986,
		star_span: 0.014,
		star_glow: 0.3,
		star_colour: Vec3::new(0.8, 0.85, 1.0),
		aurora_band: 0.40,
		aurora_rise: 16.0,
		aurora_fall: 3.0,
		aurora_intensity: 0.2,
		aurora_low: Vec3::new(0.10, 0.85, 0.45),
		aurora_high: Vec3::new(0.45, 0.20, 0.75),
		aurora_hue_span: 0.35,
		ray_cells: 45.0,
		ray_fine: 0.0,
		ray_fine_gain: 0.0,
		far_height: 0.10,
		near_height: 0.05,
		haze: 0.55,
		near: Vec3::new(0.0030, 0.0038, 0.0060),
		snow: 0.0,
		snow_line: 0.0,
		snow_fade: 0.05,
		snow_colour: Vec3::new(0.10, 0.12, 0.15),
		snow_near: 0.0,
		lake_mirror: 0.5,
		lake_f0: 0.02,
		lake_gain: 0.98,
		lake: Vec3::new(0.0020, 0.0028, 0.0045),
		mist: 0.12,
		mist_fall: 0.006,
	};

	#[must_use]
	pub fn with_star_threshold(mut self, threshold: f32) -> Self {
		self.star_threshold = threshold;
		self.star_span = 1.0 - threshold;
		self
	}

	#[must_use]
	pub fn with_lake_f0(mut self, f0: f32) -> Self {
		self.lake_f0 = f0;
		self.lake_gain = 1.0 - f0;
		self
	}

	fn highest(&self) -> f32 {
		(RIDGE_BASE + self.far_height).max(NEAR_BASE + self.near_height)
	}
}

fn mix_bits(mut x: u32) -> u32 {
	x ^= x >> 16;
	x = x.wrapping_mul(0x7feb_352d);
	x ^= x >> 15;
	x = x.wrapping_mul(0x846c_a68b);
	x ^= x >> 16;
	x
}

fn hash(p: [i32; 2], seed: u32) -> f32 {
	let bits = (p[0] as u32) ^ mix_bits((p[1] as u32) ^ mix_bits(seed));
	(mix_bits(bits) >> 8) as f32 / 16_777_216.0
}

fn noise_with_period(p: Vec2, period: i32) -> f32 {
	let floor = Vec2::new(p.x.floor(), p.y.floor());
	let frac = p - floor;
	let smooth = frac * frac * (3.0 - 2.0 * frac);
	let mut cell = [floor.x as i32, floor.y as i32];
	let mut right = [cell[0] + 1, cell[1]];
	if period > 0 {
		let cells = period as f32;
		cell[0] -= period * (cell[0] as f32 / cells).floor() as i32;
		right[0] -= period * (right[0] as f32 / cells).floor() as i32;
	}
	let top = hash(cell, NOISE_SEED).mix(hash(right, NOISE_SEED), smooth.x);
	let bottom = hash([cell[0], cell[1] + 1], NOISE_SEED)
		.mix(hash([right[0], right[1] + 1], NOISE_SEED), smooth.x);
	top.mix(bottom, smooth.y)
}

fn noise(p: Vec2) -> f32 {
	noise_with_period(p, 0)
}

fn fbm(mut p: Vec2) -> f32 {
	let (mut value, mut amplitude) = (0.0, 0.5);
	for _ in 0..5 {
		value += amplitude * noise(p);
		p *= 2.03;
		amplitude *= 0.5;
	}
	value
}

fn ridged(mut p: Vec2, sharp: f32) -> f32 {
	let (mut value, mut amplitude, mut total) = (0.0, 0.5, 0.0);
	for _ in 0..6 {
		value += amplitude * (1.0 - (2.0 * noise(p) - 1.0).abs()).powf(sharp);
		total += amplitude;
		p *= 2.03;
		amplitude *= 0.5;
	}
	value / total
}

fn ranges(look: &Look, lon: f32) -> Vec2 {
	let around = Vec2::new(lon.cos(), lon.sin());
	let far = RIDGE_BASE + look.far_height * ridged(around * 2.4 + Vec2::splat(31.0), 3.0).powf(1.3);
	let near = NEAR_BASE + look.near_height * ridged(around * 4.1 + Vec2::splat(57.0), 2.2).powf(2.0);
	Vec2::new(far, near)
}

fn stars(look: &Look, dir: Vec3) -> f32 {
	let (face, q) = crate::cube::face_point(dir);
	let q = Vec2::new(q.x.atan(), q.y.atan()) * (4.0 / PI) * 0.5 + Vec2::splat(0.5);
	let grid = q * look.star_cells;
	let cell = [grid.x.floor() as i32, grid.y.floor() as i32];
	let seed = face as u32 + 1;
	let h = hash(cell, seed);
	if h <= look.star_threshold {
		return 0.0;
	}
	let centre = Vec2::splat(0.5)
		+ 0.5 * (Vec2::new(hash(cell, seed + 6), hash(cell, seed + 12)) - Vec2::splat(0.5));
	let d = (grid - grid.floor() - centre).length();
	if d < 0.24 {
		(-d * d / (0.13 * 0.13)).exp() * (h - look.star_threshold) / look.star_span * look.star_glow
	} else {
		0.0
	}
}

#[must_use]
pub fn direction(lon: f32, lat: f32) -> Vec3 {
	Vec3::new(lat.cos() * lon.sin(), lat.sin(), -lat.cos() * lon.cos())
}

fn sky(look: &Look, lon: f32, lat: f32) -> Vec3 {
	let around = Vec2::new(lon.cos(), lon.sin());
	let mut color = look.horizon.mix(look.zenith, smoothstep(0.0, 1.1, lat));
	let dir = direction(lon, lat);
	color += look.star_colour * stars(look, dir) * smoothstep(0.0, 0.15, lat);
	let band = look.aurora_band
		+ 0.08 * (lon * 2.0 + 0.7).sin()
		+ 0.08 * (fbm(around * 1.5 + Vec2::splat(3.0)) - 0.5);
	let above = lat - band;
	let curtain =
		(-(-above).max(0.0) * look.aurora_rise).exp() * (-above.max(0.0) * look.aurora_fall).exp();
	let rays = rays(look, around);
	let strength = smoothstep(0.38, 0.72, fbm(around * 1.2 + Vec2::splat(11.0)));
	let glow = curtain * rays * strength * (0.6 + 0.4 * fbm(around * 4.0 + Vec2::splat(5.0)));
	let hue = look.aurora_low.mix(look.aurora_high, smoothstep(0.0, look.aurora_hue_span, above));
	color += hue * glow * look.aurora_intensity * smoothstep(0.0, 0.12, lat);
	color
}

fn rays(look: &Look, around: Vec2) -> f32 {
	let coarse = noise(around * look.ray_cells).powf(2.0);
	let striations = if look.ray_fine_gain > 0.0 {
		let fine = noise(around * look.ray_fine).powf(2.0);
		coarse.mix(fine, look.ray_fine_gain)
	} else {
		coarse
	};
	0.45 + 0.55 * striations
}

fn cover(look: &Look, lon: f32, lat: f32, w: f32) -> Vec2 {
	let a = ranges(look, lon - 0.25 * w);
	let b = ranges(look, lon + 0.25 * w);
	let mut sum = Vec2::ZERO;
	for j in 0..2 {
		let at = lat + (j as f32 - 0.5) * 0.5 * w;
		let edge = Vec2::splat(0.5);
		sum += ((a - at) / (0.5 * w) + edge).clamp(Vec2::ZERO, Vec2::ONE);
		sum += ((b - at) / (0.5 * w) + edge).clamp(Vec2::ZERO, Vec2::ONE);
	}
	sum * 0.25
}

fn landscape(look: &Look, lon: f32, lat: f32, w: f32) -> Vec3 {
	let color = sky(look, lon, lat);
	if lat > look.highest() + w {
		return color;
	}
	let c = cover(look, lon, lat, w);
	let (far, near) = if look.snow > 0.0 {
		let snow = smoothstep(look.snow_line, look.snow_line + look.snow_fade, lat) * look.snow;
		(
			look.near.mix(look.horizon, look.haze).mix(look.snow_colour, snow),
			look.near.mix(look.snow_colour, snow * look.snow_near),
		)
	} else {
		(look.near.mix(look.horizon, look.haze), look.near)
	};
	let color = color.mix(far, c.x);
	color.mix(near, c.y)
}

#[must_use]
pub fn ambient(look: &Look) -> Vec3 {
	let mut sum = Vec3::ZERO;
	for at in 0..4 {
		sum += sky(look, at as f32 * std::f32::consts::FRAC_PI_2, AMBIENT_LAT);
	}
	sum / 4.0
}

#[must_use]
pub fn face_pixel(look: &Look, face: usize, ndc: Vec2, ndc_step: f32) -> Vec3 {
	let raw = crate::cube::face_direction(face, ndc);
	let dir = raw.normalize();
	let lon = dir.x.atan2(-dir.z);
	let lat = dir.y.clamp(-1.0, 1.0).asin();
	let w = ndc_step.abs() / raw.length();
	if lat >= 0.0 {
		return landscape(look, lon, lat, w);
	}
	let depth = -lat;
	let ripple =
		(noise_with_period(Vec2::new(lon / (2.0 * PI) * AROUND as f32, depth * 120.0), AROUND) - 0.5)
			* 0.002
			* (depth * 30.0).clamp(0.0, 1.0);
	let reflectance = look.lake_f0 + look.lake_gain * (1.0 - depth.sin()).powf(5.0);
	let mut color =
		look.lake.mix(look.lake_mirror * landscape(look, lon + ripple, depth, w), reflectance);
	color += look.horizon * look.mist * (-depth / look.mist_fall).exp();
	color
}

trait Mix: Sized {
	fn mix(self, other: Self, a: f32) -> Self;
}

impl Mix for Vec3 {
	fn mix(self, other: Self, a: f32) -> Self {
		self * (1.0 - a) + other * a
	}
}

impl Mix for f32 {
	fn mix(self, other: Self, a: f32) -> Self {
		self * (1.0 - a) + other * a
	}
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
	debug_assert!(edge1 > edge0, "smoothstep needs an increasing edge: {edge0} then {edge1}");
	let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
	t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
	use super::*;

	const ORIGINAL: Look = Look::ORIGINAL;

	#[test]
	fn hash_matches_an_independent_transcription_of_the_glsl() {
		for (p, seed, expected) in [
			([0, 0], 0_u32, 0.0_f32),
			([1, 2], 3, 0.675_743),
			([-5, 7], 305, 0.454_643_07),
			([100_000, -3], 1, 0.443_046_87),
			([-1, -1], 4, 0.682_693_3),
		] {
			let got = hash(p, seed);
			assert!((got - expected).abs() < 1e-6, "{p:?} seed {seed}: {got}");
		}
	}

	#[test]
	fn noise_wraps_across_its_period() {
		for (x, y) in [(0.5, 3.25), (-17.25, 91.75), (63.75, -0.5), (12.0, 40.0)] {
			let p = Vec2::new(x, y);
			let wrapped = noise_with_period(p, 64);
			assert_eq!(wrapped, noise_with_period(p + Vec2::new(64.0, 0.0), 64), "{p:?}");
			assert_eq!(wrapped, noise_with_period(p - Vec2::new(64.0, 0.0), 64), "{p:?}");
		}
	}

	#[test]
	fn noise_without_a_period_does_not_wrap() {
		let p = Vec2::new(0.5, 3.25);
		let moved = p + Vec2::new(64.0, 0.0);
		assert!((noise(p) - noise(moved)).abs() > 1e-3);
	}

	#[test]
	fn both_ranges_stay_below_the_highest_point() {
		let taller_near = Look { near_height: 0.5, ..ORIGINAL };
		let looks = crate::looks::PRESETS
			.iter()
			.filter_map(|name| crate::looks::preset(name))
			.chain([ORIGINAL, taller_near]);
		for look in looks {
			for step in 0..4096 {
				let lon = step as f32 / 4096.0 * std::f32::consts::TAU - std::f32::consts::PI;
				let range = ranges(&look, lon);
				let heights = (look.far_height, look.near_height);
				assert!(range.x <= look.highest(), "far top {} at {lon}, heights {heights:?}", range.x);
				assert!(range.y <= look.highest(), "near top {} at {lon}, heights {heights:?}", range.y);
			}
		}
	}

	#[test]
	fn landscape_is_the_bare_sky_above_every_mountain() {
		let w = 0.001_f32;
		let lat = ORIGINAL.highest() + w + 1e-6;
		for step in 0..64 {
			let lon = step as f32 / 64.0 * std::f32::consts::TAU - std::f32::consts::PI;
			assert_eq!(landscape(&ORIGINAL, lon, lat, w), sky(&ORIGINAL, lon, lat), "at {lon}");
		}
	}

	#[test]
	fn landscape_saturates_to_the_near_range_at_the_waterline() {
		let w = 0.001_f32;
		for lon in [-2.5_f32, 0.0, 1.3, 3.0] {
			assert_eq!(landscape(&ORIGINAL, lon, 0.0, w), ORIGINAL.near, "at {lon}");
		}
	}

	#[test]
	fn snow_leaves_the_waterline_alone() {
		let snowy = Look {
			snow: 1.0,
			snow_line: 0.14,
			snow_fade: 0.02,
			snow_colour: Vec3::splat(0.5),
			snow_near: 1.0,
			..ORIGINAL
		};
		for lon in [-2.5_f32, 0.0, 1.3, 3.0] {
			assert_eq!(landscape(&snowy, lon, 0.0, 0.001), ORIGINAL.near, "at {lon}");
		}
	}

	#[test]
	fn snow_only_reaches_above_the_snowline() {
		let snow_line = 0.14;
		let snowy = Look {
			snow: 1.0,
			snow_line,
			snow_fade: 0.02,
			snow_colour: Vec3::splat(0.5),
			snow_near: 1.0,
			far_height: 0.34,
			..ORIGINAL
		};
		let plain = Look { far_height: 0.34, ..ORIGINAL };
		let longitudes =
			(0..256).map(|step| step as f32 / 256.0 * std::f32::consts::TAU - std::f32::consts::PI);
		let below = snow_line - 0.02;
		let above = snow_line + 0.02;
		let mut lit = 0;
		for lon in longitudes {
			assert_eq!(
				landscape(&snowy, lon, below, 0.001),
				landscape(&plain, lon, below, 0.001),
				"snow below the line at {lon}"
			);
			if landscape(&snowy, lon, above, 0.001).max_element()
				> landscape(&plain, lon, above, 0.001).max_element()
			{
				lit += 1;
			}
		}
		assert!(lit > 0, "no peak above the snowline was lit");
	}

	#[test]
	fn aurora_rays_stay_between_their_floor_and_a_full_glow() {
		let fine = Look { ray_fine: 180.0, ray_fine_gain: 0.45, ..ORIGINAL };
		let mut changed = 0;
		for step in 0..2000 {
			let lon = step as f32 / 2000.0 * std::f32::consts::TAU;
			let around = Vec2::new(lon.cos(), lon.sin());
			let coarse = rays(&ORIGINAL, around);
			let both = rays(&fine, around);
			assert!((0.45..=1.0).contains(&coarse), "coarse rays {coarse} at {lon}");
			assert!((0.45..=1.0).contains(&both), "fine rays {both} at {lon}");
			if (coarse - both).abs() > 1e-3 {
				changed += 1;
			}
		}
		assert!(changed > 1000, "the fine octave barely moved: {changed} of 2000");
	}

	#[test]
	fn stars_come_from_a_twentieth_of_the_sky_at_most() {
		let (mut lit, mut total) = (0_u32, 0_u32);
		let (mut brightest, mut dimmest) = (0.0_f32, f32::MAX);
		for i in 0..200 {
			for j in 1..100 {
				let lon = i as f32 / 200.0 * std::f32::consts::TAU;
				let lat = j as f32 / 100.0 * std::f32::consts::FRAC_PI_2;
				let star = stars(&ORIGINAL, direction(lon, lat));
				total += 1;
				if star > 0.0 {
					lit += 1;
				}
				brightest = brightest.max(star);
				dimmest = dimmest.min(star);
			}
		}
		assert!(
			brightest <= ORIGINAL.star_glow,
			"a star glowed {brightest}, above its {} ceiling",
			ORIGINAL.star_glow
		);
		assert!(brightest > 0.0, "no star in {total} directions");
		assert_eq!(dimmest, 0.0);
		assert!(lit * 20 < total, "{lit} of {total} directions lit");
	}
}
