"""The agar-plate pouring task for Isaac Lab-Arena.

Success is defined on outcomes (what is in each dish and how it got there), never on the
motion used. Partial credit comes from Arena's completion criteria: one milestone per
acceptable plate, two for the additive, and a final all-at-once check.
"""

from __future__ import annotations

from dataclasses import MISSING
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import EventTermCfg, TerminationTermCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.configclass import configclass

from isaaclab_arena.assets.register import register_task
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventCfg
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg

from wetlab_arena.spec import ML
from wetlab_arena.tasks.liquid_runtime import LiquidRuntime, LiquidRuntimeCfg

if TYPE_CHECKING:
    from isaaclab_arena.embodiments.common.arm_mode import ArmMode

# ---------------------------------------------------------------------------
# Predicates and terms. Each receives the environment first and evaluates all
# parallel environments at once, as Arena requires.
# ---------------------------------------------------------------------------


def valid_plates_at_least(env, runtime_cfg: LiquidRuntimeCfg, kind: str, count: int) -> torch.Tensor:
    """At least ``count`` acceptable plates of ``kind`` ("plain" or "additive")."""
    plain, with_additive = LiquidRuntime.get(env, runtime_cfg).update().num_valid_plates()
    return (plain if kind == "plain" else with_additive) >= count


def additive_delivered(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    """Enough additive has entered the flask while it was cool enough."""
    sim = LiquidRuntime.get(env, runtime_cfg).update()
    protocol = runtime_cfg.spec.protocol
    effective = sim.additive_delivered - sim.additive_destroyed
    return effective >= protocol.additive_min_delivered_fraction * protocol.additive_volume_ml * ML


def additive_mixed_in(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    """The additive is in the flask and swirled in."""
    return LiquidRuntime.get(env, runtime_cfg).update().additive_ready


def protocol_complete(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    """Every plate acceptable, the right number of each kind, little spilled, flask set down."""
    return LiquidRuntime.get(env, runtime_cfg).update().task_complete()


def agar_is_pouring(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    """Agar is leaving the flask this step."""
    return LiquidRuntime.get(env, runtime_cfg).update().flow_rate > 0.0


def agar_gelled_in_flask(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    """The agar set in the flask before the plates were finished."""
    sim = LiquidRuntime.get(env, runtime_cfg).update()
    return sim.flask_gelled & ~sim.task_complete()


def excessive_spill(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    """More agar has been spilled than the protocol tolerates before aborting."""
    sim = LiquidRuntime.get(env, runtime_cfg).update()
    return sim.total_spill > runtime_cfg.spec.protocol.abort_spill_ml * ML


def labware_dropped(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    """A dish, lid or flask has fallen off the bench."""
    runtime = LiquidRuntime.get(env, runtime_cfg)
    runtime.update()
    return runtime.dropped()


def reset_liquids(env, env_ids: torch.Tensor, runtime_cfg: LiquidRuntimeCfg) -> None:
    """Reset event: refill the flask and empty the dishes of the resetting environments."""
    LiquidRuntime.get(env, runtime_cfg).reset(env_ids)


def record_wetlab_metrics(env, env_id: int, runtime_cfg: LiquidRuntimeCfg) -> dict[str, Any]:
    """Episode recorder term: per-plate and whole-episode outcome measurements."""
    return LiquidRuntime.get(env, runtime_cfg).sim.episode_metrics(env_id)


# -- privileged observations (off by default) ------------------------------------------------


def observe_flask_temperature_c(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    return LiquidRuntime.get(env, runtime_cfg).update().flask_temp.unsqueeze(-1)


def observe_flask_volume_ml(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    return LiquidRuntime.get(env, runtime_cfg).update().flask_volume.unsqueeze(-1) / ML


def observe_plate_volume_ml(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    return LiquidRuntime.get(env, runtime_cfg).update().dish_volume / ML


def observe_plate_coverage(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    return LiquidRuntime.get(env, runtime_cfg).update().coverage


def observe_plate_lidded(env, runtime_cfg: LiquidRuntimeCfg) -> torch.Tensor:
    return LiquidRuntime.get(env, runtime_cfg).update().lid_seated.float()


@configclass
class WetlabEventsCfg:
    """Reset events of the agar-plate task."""

    reset_liquids: EventTermCfg = MISSING

    def __init__(self, runtime_cfg: LiquidRuntimeCfg):
        self.reset_liquids = EventTermCfg(func=reset_liquids, mode="reset", params={"runtime_cfg": runtime_cfg})


@configclass
class WetlabObservationsCfg:
    """Ground-truth liquid state, for scripted policies, reinforcement learning and debugging."""

    wetlab_state: ObsGroup = MISSING

    def __init__(self, runtime_cfg: LiquidRuntimeCfg):
        params = {"runtime_cfg": runtime_cfg}

        @configclass
        class WetlabStateCfg(ObsGroup):
            flask_temperature_c = ObsTerm(func=observe_flask_temperature_c, params=params)
            flask_volume_ml = ObsTerm(func=observe_flask_volume_ml, params=params)
            plate_volume_ml = ObsTerm(func=observe_plate_volume_ml, params=params)
            plate_coverage = ObsTerm(func=observe_plate_coverage, params=params)
            plate_lidded = ObsTerm(func=observe_plate_lidded, params=params)

            def __post_init__(self):
                self.enable_corruption = False
                self.concatenate_terms = False

        self.wetlab_state = WetlabStateCfg()


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------


@register_task
class PourAgarPlatesTask(TaskBase):
    """Pour plain agar plates, add and mix in an antibiotic, pour the antibiotic plates, lid everything."""

    DEFAULT_EPISODE_LENGTH_S = 300.0

    def __init__(
        self,
        runtime_cfg: LiquidRuntimeCfg,
        episode_length_s: float | None = None,
        privileged_observations: bool = False,
        completion_hold_steps: int = 15,
        viewer_lookat: tuple[float, float, float] = (0.45, 0.0, 1.0),
        task_description: str | None = None,
    ):
        """
        Args:
            runtime_cfg: Names of the labware in the scene and the specification to score against.
            episode_length_s: Time limit in simulated seconds.
            privileged_observations: Add the ``wetlab_state`` observation group with ground-truth liquid state.
            completion_hold_steps: Control steps the finished bench must stay finished.
            viewer_lookat: Point the default viewer looks at, in the environment frame.
            task_description: Language instruction. A default describing the protocol is used if omitted.
        """
        protocol = runtime_cfg.spec.protocol
        description = task_description or (
            f"Pour {protocol.num_plain_plates} agar plates without antibiotic. Then pour the antibiotic solution"
            f" into the flask, swirl to mix, and pour {protocol.num_additive_plates} more plates. Fill each plate"
            f" with about {protocol.target_fill_ml:.0f} mL, keep every lid directly over its plate while pouring,"
            " put all lids back on, and set the flask down."
        )
        super().__init__(episode_length_s=episode_length_s, task_description=description)
        self.runtime_cfg = runtime_cfg
        self.privileged_observations = privileged_observations
        self.completion_hold_steps = completion_hold_steps
        self.viewer_lookat = viewer_lookat

    def get_scene_cfg(self):
        return None

    def get_events_cfg(self):
        return WetlabEventsCfg(self.runtime_cfg)

    def get_observation_cfg(self):
        return WetlabObservationsCfg(self.runtime_cfg) if self.privileged_observations else None

    def get_termination_cfg(self) -> TaskTerminationCfg:
        cfg, protocol = self.runtime_cfg, self.runtime_cfg.spec.protocol
        criteria = []
        if protocol.num_plain_plates > 0:
            criteria.append(
                CompletionCriteria(
                    name="plain_plates",
                    predicate_sequence=[
                        partial(valid_plates_at_least, runtime_cfg=cfg, kind="plain", count=k)
                        for k in range(1, protocol.num_plain_plates + 1)
                    ],
                    description="One milestone per acceptable antibiotic-free plate.",
                )
            )
        if protocol.num_additive_plates > 0:
            criteria.append(
                CompletionCriteria(
                    name="additive_mixed_in",
                    predicate_sequence=[
                        partial(additive_delivered, runtime_cfg=cfg),
                        partial(additive_mixed_in, runtime_cfg=cfg),
                    ],
                    description="Antibiotic poured into agar that is cool enough, then swirled in.",
                )
            )
            criteria.append(
                CompletionCriteria(
                    name="additive_plates",
                    predicate_sequence=[
                        partial(valid_plates_at_least, runtime_cfg=cfg, kind="additive", count=k)
                        for k in range(1, protocol.num_additive_plates + 1)
                    ],
                    description="One milestone per acceptable antibiotic plate.",
                )
            )
        criteria.append(
            CompletionCriteria(
                name="bench_finished",
                predicate_sequence=[
                    TrueForConsecutiveStepsCfg(
                        predicate=partial(protocol_complete, runtime_cfg=cfg),
                        required_steps=self.completion_hold_steps,
                    )
                ],
                description="All plates acceptable and lidded at once, spill within tolerance, flask set down.",
            )
        )
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=criteria,
            failures={
                "agar_gelled_in_flask": TerminationTermCfg(func=agar_gelled_in_flask, params={"runtime_cfg": cfg}),
                "excessive_spill": TerminationTermCfg(func=excessive_spill, params={"runtime_cfg": cfg}),
                "labware_dropped": TerminationTermCfg(func=labware_dropped, params={"runtime_cfg": cfg}),
            },
        )

    def get_tracked_events(self) -> list[TrackedEventCfg]:
        """Count pours: each time agar starts leaving the flask."""
        return [TrackedEventCfg(name="pour", predicate_sequence=[partial(agar_is_pouring, runtime_cfg=self.runtime_cfg)])]

    def get_episode_recorder_terms(self) -> dict[str, EpisodeRecorderTermCfg]:
        return {
            "wetlab": EpisodeRecorderTermCfg(func=record_wetlab_metrics, params={"runtime_cfg": self.runtime_cfg}),
        }

    def get_mimic_env_cfg(self, arm_mode: ArmMode):
        raise NotImplementedError("Isaac Lab Mimic subtask annotations are not defined for this task yet.")

    def get_viewer_cfg(self) -> ViewerCfg:
        x, y, z = self.viewer_lookat
        return ViewerCfg(eye=(x + 0.9, y - 0.9, z + 0.7), lookat=self.viewer_lookat)
