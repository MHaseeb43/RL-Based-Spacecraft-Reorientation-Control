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
    time: float            # [s]
    omega_BN_B: np.ndarray      # (3,) true body rate [rad/s]
    sigma_BR: np.ndarray        # (3,) attitude error (MRP)
    wheel_speeds: np.ndarray    # (N,) RW speeds [RPM]


class BasiliskReorientationSim:

    def __init__(self, seed, control_time_step=0.1, simulation_time_step=0.1):
        self.rng = np.random.default_rng(seed)
        self.control_time_step = control_time_step  # time between actions of the agent
        self.simulation_time_step = simulation_time_step
        self.n_physics = int(round(simulation_time_step / control_time_step))  # physics steps per control step
        assert abs(self.n_physics * simulation_time_step - control_time_step) < 1e-9, \
            "controlTimeStep must be a multiple of simTimeStep"
        self._sim = None
        self._cst_dist = 5.0 # TODO: replace with physically sensible value (solar radiation pressure)
        self._prd_dist = 2.0 # TODO: replace with physically sensible value (earth orbit)

        # TODO: move all possible reset() parts to here

    def reset(self, initial_attitude, target_attitude, perturbations):
        """
        Build (or re-initialize) the Basilisk simulation for a new episode.

        Args:
            initial_attitude:   (3,) initial attitude (MRP)
            target_attitude:    (3,) target attitude (MRP)
            perturbations:      (3,) inertia uncertainty and disturbance torque strength
                                [ inertia_uncertainty(10%-30%), constant_torque(0%-100%), periodic_torque(0%-100%) ]
        Returns:
            SimState
        """
        self._time = 0.0
        self._initial_attitude = initial_attitude
        self._target_attitude = target_attitude
        self._perturbations = perturbations


        # -------------------------
        # 0 - Simulation Setup
        # -------------------------
        self._sim = SimulationBaseClass.SimBaseClass()
        process = self._sim.CreateNewProcess("simProcess")
        process.addTask(
            self._sim.CreateNewTask(
                "simTask", macros.sec2nano(self.simulation_time_step)
            )
        )


        # -------------------------
        # 1 - Initialize Satellite
        # -------------------------
        self._satellite = spacecraft.Spacecraft()
        self._satellite.ModelTag = "Bevo2"
        self._satellite.hub.mHub = 4.0
        self._satellite.hub.IHubPntBc_B = (
            simHelpers.np2EigenMatrix3d(
                np.diag(
                    self._sample_moi(
                                    self.rng,
                                    [0.006666666666666667, 0.04186666666666667, 0.04186666666666667],
                                    perturbations[0]
                    )
                )
            )
        )
        self._satellite.hub.sigma_BNInit = initial_attitude
        self._sim.AddModelToTask("simTask", self._satellite, ModelPriority=0)


        # -------------------------
        # 2 - Reaction Wheels
        # -------------------------
        factory = simIncludeRW.rwFactory()

        for axis in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
            factory.create(
                "custom",
                axis,
                maxMomentum=0.01,   # momentum limit
                Omega=0.0,          # start with the wheel not spinning
                Omega_max=6000.0,   # speed limit
                u_max=0.001,        # motor torque limit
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
        )  # adds the RW container to the satellite
        # add the RWs to the simulation process

        self._sim.AddModelToTask(
            "simTask", self._rw_effector, ModelPriority=1
        )


        # -------------------------
        # 3 - Torque Allocation
        # -------------------------
        # maps the control torque to the reaction wheels
        self._rw_mapper = rwMotorTorque.rwMotorTorque()
        self._rw_mapper.ModelTag = "rwMotorTorque"
        self._rw_mapper.controlAxes_B = [
            1, 0, 0,
            0, 1, 0,
            0, 0, 1,
        ]  # not necessarily satellite axes

        self._rw_mapper.rwParamsInMsg.subscribeTo(
            factory.getConfigMessage()
        )  # give wheel config to mapper

        self._body_torque_msg = messaging.CmdTorqueBodyMsg()
        self._rw_mapper.vehControlInMsg.subscribeTo(
            self._body_torque_msg
        )  # send msg(with body torque) to mapper

        self._rw_effector.rwMotorCmdInMsg.subscribeTo(
            self._rw_mapper.rwMotorTorqueOutMsg
        )  # wheels get torque

        self._sim.AddModelToTask(
            "simTask", self._rw_mapper, ModelPriority=2
        )


        # -------------------------
        # 4 - External Disturbance
        # -------------------------
        self._ext_ft = extForceTorque.ExtForceTorque()
        self._ext_ft.ModelTag = "externalDisturbance"

        self._satellite.addDynamicEffector(self._ext_ft)
        self._sim.AddModelToTask(
            "simTask", self._ext_ft, ModelPriority=3
        )

        self._dist_torque_msg = messaging.CmdTorqueBodyMsg()
        self._ext_ft.cmdTorqueInMsg.subscribeTo(
            self._dist_torque_msg
        )


        # -------------------------
        # 5 - Initialize Simulation
        # -------------------------
        self._sim.InitializeSimulation()
        self._sim.ConfigureStopTime(0)
        self._sim.ExecuteSimulation()

        return self._get_state()

    def _get_state(self):
        # 1. Read spacecraft state
        state = self._satellite.scStateOutMsg.read()

        attitude = np.asarray(state.sigma_BN, dtype=float)
        angular_velocity = np.asarray(state.omega_BN_B, dtype=float)

        # 2. Calculate attitude error
        attitude_error = rbk.MRPswitch(
            np.asarray(
                rbk.subMRP(attitude, self._target_attitude),
                dtype=float
            ),
            1.0
        )

        # 3. Read reaction wheel speeds
        wheel_speeds = np.asarray(
            self._rw_effector.rwSpeedOutMsg.read().wheelSpeeds,
            dtype=float
        )[:3]

        # 3.5. Read commanded wheel motor torques
        #wheel_torques = np.asarray(
        #    self._rw_mapper.rwMotorTorqueOutMsg.read().motorTorque,
        #    dtype=float
        #)[:3]

        # 4. Return simulation state
        return SimState(
            time=self._time,
            omega_BN_B=angular_velocity,
            sigma_BR=attitude_error,
            wheel_speeds=wheel_speeds,
        )


    def step(self, body_torque_cmd):
        """
        advance the simulation by one control_time_step (see __init__)

        Args:
            body_torque_cmd: body torque command (3,) (gets clipped to -1,1)

        Returns: the updated satellite state
        """
        if self._sim is None:
            raise RuntimeError("Call reset() before step().")

        # 1. Write body torque command
        payload = messaging.CmdTorqueBodyMsgPayload()
        body_torque_cmd = np.clip(body_torque_cmd, -1, 1)
        body_torque_cmd_scaled = body_torque_cmd * 0.001 # multiply with motor torque limit
        payload.torqueRequestBody = body_torque_cmd_scaled.tolist()
        self._body_torque_msg.write(payload)

        # 2. Apply external disturbance torque
        t = self._time
        period = 5.0 # [s] period of the periodic disturbance
        disturbance = ((self._cst_dist * self._perturbations[1])
                       + (self._prd_dist * self._perturbations[2] * np.sin(2.0 * np.pi * t / period)))

        dist_payload = messaging.CmdTorqueBodyMsgPayload()
        dist_payload.torqueRequestBody = disturbance.tolist()
        self._dist_torque_msg.write(dist_payload)

        # 3. Advance simulation
        self._time += self.control_time_step
        self._sim.ConfigureStopTime(macros.sec2nano(self._time))
        self._sim.ExecuteSimulation()

        # 4. Return updated physical state
        return self._get_state()


    def _sample_moi(self, rng, inertia, moi_uncertainty=0.2, max_tries=1000):
        """Samples disturbed inertia vector that is triangularly valid"""
        for _ in range(max_tries):
            inertia_dist = inertia * rng.uniform(1 - moi_uncertainty, 1 + moi_uncertainty, size=3)
            a, b, c = inertia_dist
            if a + b >= c and a + c >= b and b + c >= a:
                return inertia_dist
        raise RuntimeError("no valid inertia found")