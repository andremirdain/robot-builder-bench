"""Labware dimensions, protocol tolerances and model parameters for the agar-plate task.

Every number carries a provenance tag in its comment:

* ``[std]``       published standard or manufacturer catalogue dimension (nominal).
* ``[lit]``       textbook / common-protocol value.
* ``[derived]``   computed from other values in this file.
* ``[video]``     taken from the source video transcript.
* ``[assumed]``   a placeholder chosen by the author. NOT measured. Replace it with a
                  measurement from your own lab before trusting absolute numbers.

This module imports nothing but the standard library so it can be used both inside
Isaac Sim and in plain-Python tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

GRAVITY_M_S2 = 9.81
AGAR_DENSITY_KG_M3 = 1000.0  # [lit] dilute agar sol is within 1% of water.
ML = 1.0e-6  # m^3 per millilitre


# ---------------------------------------------------------------------------
# Labware
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PetriDishSpec:
    """A "100 x 15 mm" (EU: 90 mm) polystyrene Petri dish.

    Frames: the base origin is the centre of its bottom outer face, +Z up. The lid origin
    is the centre of the plane through its skirt's lower edge, +Z up (towards its top).
    """

    base_outer_radius_m: float = 0.0435  # [std] ~87 mm OD base of a 100x15 dish.
    base_wall_m: float = 0.0009  # [assumed] typical injection-moulded wall.
    base_floor_m: float = 0.0009  # [assumed]
    base_height_m: float = 0.0142  # [std] base ~14 mm; assembled height ~15 mm.
    lid_outer_radius_m: float = 0.04575  # [std] ~91.5 mm OD lid.
    lid_wall_m: float = 0.0010  # [assumed]
    lid_top_m: float = 0.0009  # [assumed]
    lid_height_m: float = 0.0075  # [assumed] skirt covers about half the base wall.
    density_kg_m3: float = 1050.0  # [lit] general-purpose polystyrene.
    friction: float = 0.35  # [assumed] PS on PS / PS on laminate, dry.

    @property
    def inner_radius_m(self) -> float:
        return self.base_outer_radius_m - self.base_wall_m

    @property
    def inner_area_m2(self) -> float:
        return math.pi * self.inner_radius_m**2

    @property
    def wall_inner_height_m(self) -> float:
        """Height of the base wall above the inner floor."""
        return self.base_height_m - self.base_floor_m

    @property
    def lid_inner_radius_m(self) -> float:
        return self.lid_outer_radius_m - self.lid_wall_m

    @property
    def lid_seat_offset_m(self) -> float:
        """Z of the lid origin in the base frame when the lid rests on the base rim."""
        return self.base_height_m - (self.lid_height_m - self.lid_top_m)

    @property
    def stack_pitch_m(self) -> float:
        """Vertical distance between consecutive lidded dishes in a stack."""
        return self.lid_seat_offset_m + self.lid_height_m

    @property
    def base_mass_kg(self) -> float:
        floor = math.pi * self.base_outer_radius_m**2 * self.base_floor_m
        wall = math.pi * (self.base_outer_radius_m**2 - self.inner_radius_m**2) * self.wall_inner_height_m
        return (floor + wall) * self.density_kg_m3

    @property
    def lid_mass_kg(self) -> float:
        top = math.pi * self.lid_outer_radius_m**2 * self.lid_top_m
        skirt = (
            math.pi
            * (self.lid_outer_radius_m**2 - self.lid_inner_radius_m**2)
            * (self.lid_height_m - self.lid_top_m)
        )
        return (top + skirt) * self.density_kg_m3


@dataclass(frozen=True)
class ErlenmeyerSpec:
    """Narrow-mouth Erlenmeyer flask, idealised as floor + conical frustum + cylindrical neck.

    Outer dimensions follow ISO 1773 / DIN 12380 nominal values. The real flask has a rounded
    heel and shoulder, so its brim capacity is larger than this idealisation. The origin is the
    centre of the bottom outer face, +Z up the neck.
    """

    name: str
    nominal_ml: float
    base_outer_diameter_m: float  # [std]
    neck_outer_diameter_m: float  # [std]
    height_m: float  # [std]
    neck_length_m: float  # [assumed] straight section of the neck.
    wall_m: float  # [assumed]
    floor_m: float  # [assumed]
    glass_density_kg_m3: float = 2230.0  # [lit] borosilicate 3.3.
    friction: float = 0.5  # [assumed] glass against rubber-like fingertip / laminate.

    @property
    def base_inner_radius_m(self) -> float:
        return 0.5 * self.base_outer_diameter_m - self.wall_m

    @property
    def neck_inner_radius_m(self) -> float:
        return 0.5 * self.neck_outer_diameter_m - self.wall_m

    @property
    def shoulder_z_m(self) -> float:
        """Height at which the cone meets the neck."""
        return self.height_m - self.neck_length_m

    def inner_profile(self) -> tuple[tuple[float, float], ...]:
        """Interior profile as ``(z, radius)`` knots from the inner floor to the rim."""
        return (
            (self.floor_m, self.base_inner_radius_m),
            (self.shoulder_z_m, self.neck_inner_radius_m),
            (self.height_m, self.neck_inner_radius_m),
        )

    def outer_profile(self) -> tuple[tuple[float, float], ...]:
        """Exterior profile as ``(z, radius)`` knots from the bench to the rim."""
        return (
            (0.0, 0.5 * self.base_outer_diameter_m),
            (self.shoulder_z_m, 0.5 * self.neck_outer_diameter_m),
            (self.height_m, 0.5 * self.neck_outer_diameter_m),
        )

    @property
    def glass_mass_kg(self) -> float:
        r_base, r_neck = 0.5 * self.base_outer_diameter_m, 0.5 * self.neck_outer_diameter_m
        slant = math.hypot(self.shoulder_z_m, r_base - r_neck)
        cone = math.pi * (r_base + r_neck) * slant * self.wall_m
        neck = 2.0 * math.pi * r_neck * self.neck_length_m * self.wall_m
        floor = math.pi * r_base**2 * self.floor_m
        return (cone + neck + floor) * self.glass_density_kg_m3


ERLENMEYER_50 = ErlenmeyerSpec("erlenmeyer_50", 50.0, 0.051, 0.022, 0.078, 0.018, 0.0012, 0.0015)
ERLENMEYER_250 = ErlenmeyerSpec("erlenmeyer_250", 250.0, 0.085, 0.034, 0.145, 0.032, 0.0016, 0.0022)
ERLENMEYER_500 = ErlenmeyerSpec("erlenmeyer_500", 500.0, 0.105, 0.034, 0.180, 0.036, 0.0018, 0.0026)
ERLENMEYER_1000 = ErlenmeyerSpec("erlenmeyer_1000", 1000.0, 0.131, 0.042, 0.220, 0.042, 0.0020, 0.0030)
ERLENMEYERS = {f.name: f for f in (ERLENMEYER_50, ERLENMEYER_250, ERLENMEYER_500, ERLENMEYER_1000)}


def flask_for_volume(agar_volume_ml: float) -> ErlenmeyerSpec:
    """Smallest media flask that is at most half full, as the protocol requires for boiling."""
    for flask in (ERLENMEYER_250, ERLENMEYER_500, ERLENMEYER_1000):
        if flask.nominal_ml >= 2.0 * agar_volume_ml:
            return flask
    raise ValueError(f"No flask in the library holds {agar_volume_ml} mL at half fill; the largest is 1000 mL.")


# ---------------------------------------------------------------------------
# Material models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgarModelSpec:
    """Thermal, rheological and wetting parameters of molten agar medium (about 2.3% w/v)."""

    ambient_c: float = 22.0  # [assumed] room temperature.
    gel_point_c: float = 38.0  # [lit] bacteriological agar gels at 32-40 C on cooling.
    fully_fluid_above_c: float = 45.0  # [assumed] flow is unimpeded above this temperature.
    flask_cooling_tau_ref_s: float = 2000.0  # [assumed] lumped time constant of 500 mL in a foil-capped flask.
    flask_cooling_ref_volume_ml: float = 500.0  # [assumed]
    dish_cooling_tau_s: float = 400.0  # [assumed] 20 mL film in a lidded polystyrene dish.
    discharge_coefficient: float = 0.62  # [lit] sharp-edged weir / orifice; calibrate against a scale log.
    stream_velocity_coefficient: float = 0.9  # [assumed]
    puddle_thickness_m: float = 0.0036  # [derived] 2*sqrt(gamma/(rho g))*sin(theta_c/2), water on polystyrene at 50 C.
    min_film_thickness_m: float = 0.0010  # [assumed] thinnest film that stays continuous after swirling.
    spread_time_constant_s: float = 1.5  # [assumed] time for a puddle to reach its equilibrium footprint.
    tilt_spread_rate_per_s: float = 40.0  # [assumed] wetting rate per unit sin(tilt) towards the downhill sector;
    # chosen so two slow turns at about 6 degrees cover a 16 mL pour, as a gentle hand swirl does.
    dish_overflow_time_constant_s: float = 0.2  # [assumed] how fast an over-tilted dish sheds its excess.


@dataclass(frozen=True)
class MixingModelSpec:
    """Heuristic for mixing an additive into the flask by swirling. Not derived from fluid mechanics."""

    rate_per_s: float = 0.6  # [assumed] mixing rate at the reference lateral acceleration.
    reference_acceleration_m_s2: float = 1.5  # [assumed] lateral acceleration of a firm hand swirl.
    acceleration_filter_s: float = 0.15  # [assumed] low-pass on the finite-difference acceleration.


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProtocolSpec:
    """What the robot must achieve. Defaults follow the video, scaled from 24 plates to 6."""

    num_plain_plates: int = 3  # [video] half of the plates are poured before the antibiotic goes in.
    num_additive_plates: int = 3  # [video]
    agar_volume_ml: float = 150.0  # [video] 500 mL for 24 plates, about 21 mL each, plus 20% spare.
    additive_volume_ml: float = 5.0  # [assumed] pre-aliquoted antibiotic solution for the second half.

    target_fill_ml: float = 20.0  # [lit] common for a 100 mm plate; the video averages 21 mL.
    fill_window_ml: tuple[float, float] = (15.0, 25.0)  # [assumed] acceptance band; set from your own pours.
    min_coverage: float = 0.97  # [assumed] fraction of the dish floor that must be wetted.
    pour_temperature_window_c: tuple[float, float] = (45.0, 60.0)  # [lit] pour at about 50-55 C.
    additive_max_temperature_c: float = 55.0  # [lit] add heat-labile antibiotics at or below about 55 C.
    additive_min_delivered_fraction: float = 0.8  # [assumed]
    additive_min_mixed_fraction: float = 0.9  # [assumed]
    plain_max_relative_concentration: float = 0.05  # [assumed] carry-over that still counts as antibiotic-free.
    additive_relative_concentration_window: tuple[float, float] = (0.6, 1.6)  # [assumed]
    max_open_exposure_s: float = 15.0  # [assumed] unshielded, fully-open-equivalent seconds per plate.
    max_total_spill_ml: float = 3.0  # [assumed]
    abort_spill_ml: float = 40.0  # [assumed] the episode ends as a failure beyond this.

    initial_temperature_range_c: tuple[float, float] = (50.0, 54.0)  # [assumed] episode starts inside the pour window.
    thermal_time_scale: float = 1.0  # 1.0 is real time. Raise it only for accelerated studies.

    @property
    def num_plates(self) -> int:
        return self.num_plain_plates + self.num_additive_plates

    @property
    def expected_volume_at_addition_ml(self) -> float:
        """Agar expected to remain in the flask when the additive goes in."""
        return self.agar_volume_ml - self.num_plain_plates * self.target_fill_ml

    @property
    def nominal_additive_fraction(self) -> float:
        """Additive volume fraction of a correctly dosed plate."""
        return self.additive_volume_ml / (self.expected_volume_at_addition_ml + self.additive_volume_ml)

    def __post_init__(self):
        assert self.num_plain_plates >= 0 and self.num_additive_plates >= 0 and self.num_plates >= 1
        needed = self.num_plates * self.fill_window_ml[0]
        assert self.agar_volume_ml >= needed, f"{self.agar_volume_ml} mL cannot fill {self.num_plates} plates."
        assert self.expected_volume_at_addition_ml > 0.0


FULL_VIDEO_PROTOCOL = ProtocolSpec(num_plain_plates=12, num_additive_plates=12, agar_volume_ml=500.0, additive_volume_ml=12.0)
"""The video at full scale: 24 plates from 500 mL, half of them with antibiotic."""


@dataclass(frozen=True)
class SterileFieldSpec:
    """The updraft zone around the flame. Exposure is reported inside and outside it."""

    radius_m: float = 0.30  # [assumed]
    shield_height_m: float = 0.12  # [assumed] a lid or dish held within this height above an opening shields it.


@dataclass(frozen=True)
class WetlabSpec:
    """Everything the task needs, in one place."""

    dish: PetriDishSpec = field(default_factory=PetriDishSpec)
    agar: AgarModelSpec = field(default_factory=AgarModelSpec)
    mixing: MixingModelSpec = field(default_factory=MixingModelSpec)
    protocol: ProtocolSpec = field(default_factory=ProtocolSpec)
    sterile_field: SterileFieldSpec = field(default_factory=SterileFieldSpec)
    additive_vessel: ErlenmeyerSpec = ERLENMEYER_50

    @property
    def flask(self) -> ErlenmeyerSpec:
        return flask_for_volume(self.protocol.agar_volume_ml)
