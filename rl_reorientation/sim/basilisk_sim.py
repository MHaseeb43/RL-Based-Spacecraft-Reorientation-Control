"""
Basilisk spacecraft & reaction wheel simulation (WP 3100).

The environment only talks to this class through `reset()` and `step()`, so the dynamics
backend stays exchangeable (e.g. for a fast pure-numpy model for debugging).

Planned Basilisk setup (one SimulationBaseClass per simulator instance):
    - spacecraft.Spacecraft()                       rigid hub, inertia from Perturbation
    - reactionWheelStateEffector + simIncludeRW     N wheels (spin axes, Js, u_max, Omega_max)
    - extForceTorque.ExtForceTorque()               external disturbance torque
    - simpleNav.SimpleNav()                         attitude / rate measurement (optional noise)
    - inertial3D.inertial3D()                       reference attitude sigma_RN
    - attTrackingError.attTrackingError()           sigma_BR, omega_BR_B
    - messaging.ArrayMotorTorqueMsg                 RW motor torque command written by the agent

Each `step()` writes the commanded wheel torques to the motor torque message and advances
the simulation by `dt` with `ExecuteSimulation()` (`ConfigureStopTime` + integration_dt).
"""
from Basilisk.architecture import messaging
from Basilisk.simulation import spacecraft, reactionWheelStateEffector
from Basilisk.fswAlgorithms import rwMotorTorque
from Basilisk.utilities import (
    SimulationBaseClass, macros, simIncludeRW, simHelpers
)
from Basilisk.utilities import RigidBodyKinematics as rbk
from Basilisk.simulation import extForceTorque
from dataclasses import dataclass

import numpy as np


@dataclass
class SimState:
    time: float                # [s]
    sigma_BN: np.ndarray       # (3,) true inertial attitude (MRP)
    omega_BN_B: np.ndarray     # (3,) true body rate [rad/s] #isnt this always the same like omega_BR_B
    sigma_BR: np.ndarray       # (3,) attitude error w.r.t. reference (MRP)
    omega_BR_B: np.ndarray     # (3,) rate error [rad/s]
    wheel_speeds: np.ndarray   # (N,) RW speeds [rad/s]
    wheel_torques: np.ndarray  # (N,) applied RW motor torques [N m]


class BasiliskReorientationSim:
    """Spacecraft with reaction wheels simulated in Basilisk."""

    def __init__(self, sc_cfg, dt, integration_dt):
        self.sc_cfg = sc_cfg
        self.dt = dt #time between actions
        self.integration_dt = integration_dt #time between simulation steps
        rw = sc_cfg["reaction_wheels"]
        self.n_wheels = len(rw["spin_axes_B"])
        self.u_max = float(rw["u_max"]) #maximum reaction wheel motor torque
        self.omega_max = float(rw["omega_max_rpm"]) * 2.0 * np.pi / 60.0 #maximum speed in rad per seconds
        self._sim = None

    def reset(self, sigma_BN, omega_BN_B, sigma_RN, perturbation, wheel_speeds=None):
        """
        Build (or re-initialize) the Basilisk simulation for a new episode.

        Args:
            sigma_BN: (3,) initial attitude (MRP)
            omega_BN_B: (3,) initial body rate [rad/s] #isnt this always 0?
            sigma_RN: (3,) target attitude (MRP)
            perturbation: Perturbation (true inertia, RW axes, disturbances)
            wheel_speeds: (N,) initial RW speeds [rad/s], defaults to config value
        Returns:
            SimState
        """
        #shouldnt the wheel speeds also always be 0?
        self._time = 0.0
        self._sigma_RN = np.asarray(sigma_RN, dtype=float)
        self._perturbation = perturbation

        # 1. Create simulation
        self._sim = SimulationBaseClass.SimBaseClass()
        process = self._sim.CreateNewProcess("simProcess")
        process.addTask(
            self._sim.CreateNewTask(
                "simTask", macros.sec2nano(self.integration_dt)
            )
        )

        # 2. Create spacecraft
        self._satellite = spacecraft.Spacecraft()
        self._satellite.ModelTag = "Bevo2"

        self._satellite.hub.mHub = float(
            self.sc_cfg["hub"]["mass"]
        )
        #self.satellite.hub.r_BcB_B = [[0.0], [0.0], [0.0]]  # center of mass is at the body origin is automatically set

        self._satellite.hub.IHubPntBc_B = (
            simHelpers.np2EigenMatrix3d(perturbation.inertia)
        )
        self._satellite.hub.sigma_BNInit = (
            np.asarray(sigma_BN, dtype=float).reshape(3, 1)
        )
        self._satellite.hub.omega_BN_BInit = (
            np.asarray(omega_BN_B, dtype=float).reshape(3, 1)
        )# should be always 0

        self._sim.AddModelToTask("simTask", self._satellite)

        # 3. Create reaction wheels
        rw_cfg = self.sc_cfg["reaction_wheels"]
        factory = simIncludeRW.rwFactory()

        if wheel_speeds is None:
            initial_rpm = float(rw_cfg["initial_speed_rpm"])
            speeds = np.full(
                self.n_wheels, initial_rpm * 2 * np.pi / 60
            )
        else:
            speeds = np.asarray(wheel_speeds, dtype=float)
        #shouldnt the wheel_speeds always be 0?

        for axis, speed in zip(perturbation.spin_axes_B, speeds):
            factory.create(
                "custom",
                list(map(float, axis)),
                Js=float(rw_cfg["Js"]),
                Omega=float(speed * 60 / (2 * np.pi)), #is always 0
                Omega_max=float(rw_cfg["omega_max_rpm"]),
                u_max=self.u_max,
                RWModel=messaging.BalancedWheels,
            )

        # create RW object container and tie to our satellite
        self._rw_effector = (
            reactionWheelStateEffector.ReactionWheelStateEffector()
        )
        self._rw_effector.ModelTag = "ReactionWheels"

        factory.addToSpacecraft(
            self._rw_effector.ModelTag,
            self._rw_effector,
            self._satellite,
        )# adds the RW container to the satellite
        # add the RWs to the simulation process (otherwise it would not be part of the update cycle and the logs do not work)

        self._sim.AddModelToTask(
            "simTask", self._rw_effector, ModelPriority=2
        )

        # 4. Set up torque allocation
        self._rw_mapper = rwMotorTorque.rwMotorTorque()
        self._rw_mapper.ModelTag = "rwMotorTorque"
        self._rw_mapper.controlAxes_B = [
            1, 0, 0,
            0, 1, 0,
            0, 0, 1,
        ]#not satellite axes

        self._rw_mapper.rwParamsInMsg.subscribeTo(
            factory.getConfigMessage()
        )#wheel config

        self._body_torque_msg = messaging.CmdTorqueBodyMsg()
        self._rw_mapper.vehControlInMsg.subscribeTo(
            self._body_torque_msg
        )#send msg(with body torque) to mapper

        self._rw_effector.rwMotorCmdInMsg.subscribeTo(
            self._rw_mapper.rwMotorTorqueOutMsg
        )#wheels get torque

        self._sim.AddModelToTask(
            "simTask", self._rw_mapper, ModelPriority=3
        )

        # 5. External Disturbance
        self._ext_ft = extForceTorque.ExtForceTorque()
        self._ext_ft.ModelTag = "externalDisturbance"

        self._satellite.addDynamicEffector(self._ext_ft)
        self._sim.AddModelToTask(
            "simTask", self._ext_ft, ModelPriority=4
        )

        self._dist_torque_msg = messaging.CmdTorqueBodyMsg()
        self._ext_ft.cmdTorqueInMsg.subscribeTo(
            self._dist_torque_msg
        )

        # 6. Initialize
        self._body_torque_msg.write(
            messaging.CmdTorqueBodyMsgPayload(
                torqueRequestBody=[0.0, 0.0, 0.0]
            )
        )

        # TODO: Apply perturbation.external_torque(t) during simulation
        self._dist_torque_msg.write(
            messaging.CmdTorqueBodyMsgPayload(
                torqueRequestBody=[0.0, 0.0, 0.0]
            )
        )

        self._sim.InitializeSimulation()

        return self._get_state()

    def _get_state(self):
        # 1. Read spacecraft state
        state = self._satellite.scStateOutMsg.read()

        sigma_BN = np.asarray(state.sigma_BN, dtype=float)  # TODO: needed? sigma_BR may be sufficient for the agent
        omega_BN_B = np.asarray(state.omega_BN_B, dtype=float)  # TODO: redundant with omega_BR_B for Rest2Rest?

        # 2. Calculate attitude error
        sigma_BR = np.asarray(
            rbk.subMRP(sigma_BN, self._sigma_RN),
            dtype=float
        )

        # 3. Read reaction wheel speeds
        wheel_speeds = np.asarray(
            self._rw_effector.rwSpeedOutMsg.read().wheelSpeeds,
            dtype=float
        )[:self.n_wheels]

        # 4. Read commanded wheel motor torques
        wheel_torques = np.asarray(
            self._rw_mapper.rwMotorTorqueOutMsg.read().motorTorque,
            dtype=float
        )[:self.n_wheels]  # TODO: needed in SimState? Used for evaluation or reward?

        # 5. Return simulation state
        return SimState(
            time=self._time,  # TODO: needed in SimState or only internally?
            sigma_BN=rbk.MRPswitch(
                np.asarray(state.sigma_BN, dtype=float), 1.0
            ),
            omega_BN_B=omega_BN_B,
            sigma_BR=rbk.MRPswitch(
                np.asarray(
                    rbk.subMRP(sigma_BN, self._sigma_RN),
                    dtype=float
                ),
                1.0
            ),
            omega_BR_B=omega_BN_B.copy(), #Yeah idk about this.
            wheel_speeds=wheel_speeds,
            wheel_torques=wheel_torques,
        )

    def step(self, body_torque_cmd):

        #   disturbance torque (constant + periodic) in body frame: perturbation.external_torque(t)

        if self._sim is None:
            raise RuntimeError("Call reset() before step().")

        # 1. Validate body torque command
        torque = np.asarray(body_torque_cmd, dtype=float)

        if torque.shape != (3,) or not np.all(np.isfinite(torque)):
            raise ValueError("body_torque_cmd must contain 3 finite values")

        # 2. Write body torque command
        payload = messaging.CmdTorqueBodyMsgPayload()
        payload.torqueRequestBody = torque.tolist()
        self._body_torque_msg.write(payload)

        # 3. Apply external disturbance torque
        disturbance = self._perturbation.external_torque(self._time)#idk what this does yet

        dist_payload = messaging.CmdTorqueBodyMsgPayload()
        dist_payload.torqueRequestBody = disturbance.tolist()
        self._dist_torque_msg.write(dist_payload)

        # 4. Advance simulation
        self._time += self.dt
        self._sim.ConfigureStopTime(macros.sec2nano(self._time))
        self._sim.ExecuteSimulation()

        # 5. Return updated physical state
        return self._get_state()
