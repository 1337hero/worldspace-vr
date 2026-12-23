use std::error::Error;
use std::fmt::{self, Display, Formatter};

use glam::Vec3;

use crate::sky::Look;

pub const PRESETS: [&str; 3] = ["original", "vivid", "alpine"];

pub const SETTINGS: [&str; 30] = [
	"horizon",
	"zenith",
	"star_cells",
	"star_threshold",
	"star_glow",
	"star_colour",
	"aurora_band",
	"aurora_rise",
	"aurora_fall",
	"aurora_intensity",
	"aurora_low",
	"aurora_high",
	"aurora_hue_span",
	"ray_cells",
	"ray_fine",
	"ray_fine_gain",
	"far_height",
	"near_height",
	"haze",
	"near",
	"snow",
	"snow_line",
	"snow_fade",
	"snow_colour",
	"snow_near",
	"lake_mirror",
	"lake_f0",
	"lake",
	"mist",
	"mist_fall",
];

#[must_use]
pub fn preset(name: &str) -> Option<Look> {
	let original = Look::ORIGINAL;
	Some(match name {
		"original" => original,
		"vivid" => Look {
			aurora_band: 0.45,
			aurora_rise: 10.0,
			aurora_fall: 2.2,
			aurora_intensity: 0.55,
			aurora_low: Vec3::new(0.10, 0.95, 0.50),
			aurora_high: Vec3::new(0.55, 0.25, 0.85),
			aurora_hue_span: 0.50,
			star_glow: 0.35,
			..original
		},
		"alpine" => Look {
			horizon: Vec3::new(0.008, 0.014, 0.028),
			star_cells: 300.0,
			star_glow: 0.38,
			aurora_band: 0.62,
			aurora_rise: 12.0,
			aurora_intensity: 0.25,
			aurora_hue_span: 0.45,
			ray_fine: 180.0,
			ray_fine_gain: 0.45,
			snow: 0.85,
			snow_line: 0.14,
			snow_fade: 0.02,
			snow_colour: Vec3::new(0.09, 0.105, 0.13),
			snow_near: 0.1,
			far_height: 0.34,
			near_height: 0.16,
			haze: 0.38,
			lake_mirror: 0.6,
			mist: 0.26,
			mist_fall: 0.012,
			..original
		},
		_ => return None,
	})
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SetError {
	NoEquals,
	UnknownSetting(String),
	NotNumber(String),
	NotColour(String),
	NotPositive(String),
}

impl Display for SetError {
	fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
		match self {
			SetError::NoEquals => f.write_str("needs name=value"),
			SetError::UnknownSetting(name) => write!(f, "no such setting: {name}"),
			SetError::NotNumber(value) => write!(f, "not a finite number: {value}"),
			SetError::NotColour(value) => write!(f, "a colour needs three finite numbers: {value}"),
			SetError::NotPositive(setting) => write!(f, "{setting} must be above zero"),
		}
	}
}

impl Error for SetError {}

pub fn set(look: &mut Look, assignment: &str) -> Result<(), SetError> {
	let (name, value) = assignment.split_once('=').ok_or(SetError::NoEquals)?;
	let number = || -> Result<f32, SetError> {
		value
			.parse::<f32>()
			.ok()
			.filter(|parsed| parsed.is_finite())
			.ok_or_else(|| SetError::NotNumber(value.to_owned()))
	};
	let positive = |parsed: f32| -> Result<f32, SetError> {
		if parsed > 0.0 { Ok(parsed) } else { Err(SetError::NotPositive(name.to_owned())) }
	};
	let colour = || -> Result<Vec3, SetError> {
		let parsed: Result<Vec<f32>, _> = value.split(',').map(str::parse).collect();
		let parsed = parsed.map_err(|_| SetError::NotColour(value.to_owned()))?;
		match parsed.as_slice() {
			[r, g, b] if r.is_finite() && g.is_finite() && b.is_finite() => Ok(Vec3::new(*r, *g, *b)),
			_ => Err(SetError::NotColour(value.to_owned())),
		}
	};
	match name {
		"horizon" => look.horizon = colour()?,
		"zenith" => look.zenith = colour()?,
		"star_colour" => look.star_colour = colour()?,
		"aurora_low" => look.aurora_low = colour()?,
		"aurora_high" => look.aurora_high = colour()?,
		"near" => look.near = colour()?,
		"snow" => look.snow = number()?,
		"snow_line" => look.snow_line = number()?,
		"snow_fade" => look.snow_fade = positive(number()?)?,
		"snow_colour" => look.snow_colour = colour()?,
		"snow_near" => look.snow_near = number()?,
		"lake" => look.lake = colour()?,
		"star_cells" => look.star_cells = number()?,
		"star_threshold" => *look = look.with_star_threshold(number()?),
		"star_glow" => look.star_glow = number()?,
		"aurora_band" => look.aurora_band = number()?,
		"aurora_rise" => look.aurora_rise = positive(number()?)?,
		"aurora_fall" => look.aurora_fall = positive(number()?)?,
		"aurora_intensity" => look.aurora_intensity = number()?,
		"aurora_hue_span" => look.aurora_hue_span = positive(number()?)?,
		"ray_cells" => look.ray_cells = number()?,
		"ray_fine" => look.ray_fine = number()?,
		"ray_fine_gain" => look.ray_fine_gain = number()?,
		"far_height" => look.far_height = number()?,
		"near_height" => look.near_height = number()?,
		"haze" => look.haze = number()?,
		"lake_mirror" => look.lake_mirror = number()?,
		"lake_f0" => *look = look.with_lake_f0(number()?),
		"mist" => look.mist = number()?,
		"mist_fall" => look.mist_fall = positive(number()?)?,
		_ => return Err(SetError::UnknownSetting(name.to_owned())),
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	const COLOURS: [&str; 8] =
		["horizon", "zenith", "star_colour", "aurora_low", "aurora_high", "near", "snow_colour", "lake"];

	#[test]
	fn every_preset_resolves() {
		for name in PRESETS {
			assert!(preset(name).is_some(), "{name} is listed but has no look");
		}
	}

	#[test]
	fn every_setting_can_be_set() {
		for name in SETTINGS {
			let mut look = Look::ORIGINAL;
			let value = if COLOURS.contains(&name) { "0.273,0.273,0.273" } else { "0.273" };
			set(&mut look, &format!("{name}={value}"))
				.unwrap_or_else(|error| panic!("{name} was refused: {error}"));
			assert_ne!(look, Look::ORIGINAL, "{name} changed nothing");
		}
	}

	#[test]
	fn every_look_keeps_its_star_span_and_lake_gain_in_step() {
		let looks = std::iter::once(Look::ORIGINAL).chain(PRESETS.iter().filter_map(|n| preset(n)));
		for look in looks {
			assert!(
				(1.0 - look.star_threshold - look.star_span).abs() < 1e-6,
				"star span {} for threshold {}",
				look.star_span,
				look.star_threshold
			);
			assert!(
				(1.0 - look.lake_f0 - look.lake_gain).abs() < 1e-6,
				"lake gain {} for f0 {}",
				look.lake_gain,
				look.lake_f0
			);
		}
	}

	#[test]
	fn values_the_sky_cannot_draw_are_refused() {
		for bad in [
			"aurora_intensity=NaN",
			"near=NaN,0,0",
			"horizon=0.1,0.2",
			"mist=inf",
			"aurora_hue_span=0",
			"snow_fade=0",
			"mist_fall=-0.1",
			"nothing",
		] {
			let mut look = Look::ORIGINAL;
			assert!(set(&mut look, bad).is_err(), "{bad} was accepted");
			assert_eq!(look, Look::ORIGINAL, "{bad} changed the look");
		}
	}

	#[test]
	fn an_unknown_setting_says_so() {
		let mut look = Look::ORIGINAL;
		assert_eq!(
			set(&mut look, "star_span=0.5"),
			Err(SetError::UnknownSetting("star_span".to_owned()))
		);
	}
}
