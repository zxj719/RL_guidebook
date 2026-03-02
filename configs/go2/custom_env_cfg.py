# Custom Unitree Go2 environments for cool behaviors
#
# 1. Sprint Mode - Go2 learns to run FAST (up to 3 m/s)
# 2. Agile Mode - Go2 learns sharp turns and quick direction changes
# 3. Tough Mode - Go2 on rough terrain with random pushes (push recovery)

import math

from isaaclab.utils import configclass

from .flat_env_cfg import UnitreeGo2FlatEnvCfg, UnitreeGo2FlatEnvCfg_PLAY
from .rough_env_cfg import UnitreeGo2RoughEnvCfg, UnitreeGo2RoughEnvCfg_PLAY

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg


# =============================================================================
# 1. SPRINT MODE - Learn to run fast!
# =============================================================================
@configclass
class UnitreeGo2SprintEnvCfg(UnitreeGo2FlatEnvCfg):
    """Go2 trained to sprint at high speeds (up to 3 m/s)."""

    def __post_init__(self):
        super().__post_init__()

        # Higher velocity commands (default is -1 to 1 m/s)
        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 3.0)  # always forward, up to 3 m/s
        self.commands.base_velocity.ranges.lin_vel_y = (-0.3, 0.3)  # slight side movement
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)  # less turning
        self.commands.base_velocity.rel_standing_envs = 0.0  # never stand still

        # Reward: heavily reward velocity tracking
        self.rewards.track_lin_vel_xy_exp.weight = 3.0  # 2x normal
        self.rewards.track_ang_vel_z_exp.weight = 0.5

        # Reduce penalties that would slow it down
        self.rewards.dof_torques_l2.weight = -0.00005  # allow more torque
        self.rewards.action_rate_l2.weight = -0.005  # allow quicker actions
        self.rewards.lin_vel_z_l2.weight = -1.0  # less bouncing penalty (some is ok for speed)
        self.rewards.feet_air_time.weight = 0.5  # reward longer strides


@configclass
class UnitreeGo2SprintEnvCfg_PLAY(UnitreeGo2SprintEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


# =============================================================================
# 2. AGILE MODE - Sharp turns, quick direction changes
# =============================================================================
@configclass
class UnitreeGo2AgileEnvCfg(UnitreeGo2FlatEnvCfg):
    """Go2 trained for agile movements - fast turns and direction changes."""

    def __post_init__(self):
        super().__post_init__()

        # Wide range of velocities including fast turning
        self.commands.base_velocity.ranges.lin_vel_x = (-1.5, 2.0)  # forward and backward
        self.commands.base_velocity.ranges.lin_vel_y = (-1.5, 1.5)  # lots of side movement
        self.commands.base_velocity.ranges.ang_vel_z = (-3.0, 3.0)  # FAST spinning
        self.commands.base_velocity.resampling_time_range = (3.0, 5.0)  # change commands faster
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.heading_command = False  # direct angular vel control

        # Reward: balance velocity and angular tracking
        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.track_ang_vel_z_exp.weight = 2.0  # heavily reward turning
        self.rewards.feet_air_time.weight = 0.3
        self.rewards.flat_orientation_l2.weight = -1.0  # less strict on body tilt (allow dynamic leaning)
        self.rewards.ang_vel_xy_l2.weight = -0.02  # allow some body roll during sharp turns


@configclass
class UnitreeGo2AgileEnvCfg_PLAY(UnitreeGo2AgileEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


# =============================================================================
# 3. TOUGH MODE - Rough terrain + random pushes (push recovery)
# =============================================================================
@configclass
class UnitreeGo2ToughEnvCfg(UnitreeGo2RoughEnvCfg):
    """Go2 on rough terrain that gets pushed randomly - learns to recover."""

    def __post_init__(self):
        super().__post_init__()

        # RE-ENABLE push events (disabled in default Go2 config)
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 8.0),  # more frequent pushes
            params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},  # stronger pushes
        )

        # Add random external forces
        self.events.base_external_force_torque.params["force_range"] = (-5.0, 5.0)
        self.events.base_external_force_torque.params["torque_range"] = (-2.0, 2.0)

        # Add heavier random mass (simulate carrying payload)
        self.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 5.0)

        # Reward: survive and keep tracking
        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.feet_air_time.weight = 0.05
        self.rewards.dof_torques_l2.weight = -0.0001  # allow stronger corrections


@configclass
class UnitreeGo2ToughEnvCfg_PLAY(UnitreeGo2ToughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.max_init_terrain_level = None
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
