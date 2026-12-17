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
    wheel_speeds: np.ndarray    # (3,) RW speeds [rad/s]


class BasiliskReorientationSim:

    def __init__(self, seed, control_time_step=0.1, simulation_time_step=0.1):
        self.rng = np.random.default_rng(seed)
        self.control_time_step = control_time_step  # time between actions of the agent
        self.simulation_time_step = simulation_time_step
        assert abs(int(round(control_time_step / simulation_time_step)) * simulation_time_step - control_time_step) < 1e-9, \
            "controlTimeStep must be a multiple of simTimeStep"

        self._cst_dist = (0.1560            # total surface area of satellite -> resulting pressure more than in reality
                          * (1361 / 1)      # irradiance of the sun at distance 1 AU
                          / (2.998*(10**8)) # speed of light
                          * (1 + 1)         # surface reflectivity (assume worst case: perfect reflectivity)
                          * 0.07)           # max offset of center of mass in the specsheet of 3U (-> Bevo2) satellite
        self._cst_dist_torque_direction = np.asarray([0, 0, 0])
        self._prd_dist = 5e-6 # rough estimate that captures gravity gradient, aerodynamic drag, magnetic forces
        self._period = 5000 # [s]
        self._prd_dist_torque_direction = np.asarray([0, 0, 0])

        self._time = 0.0
        self._initial_attitude = 0.0
        self._target_attitude = 0.0
        self._perturbations = [0,0,0] # [ inertia_uncertainty(10%-30%), constant_torque(0%-100%), periodic_torque(0%-100%) ]
        self._phase = 0 # phase of the sin function for the periodic disturbance torque (start at random point)

        self._initialized = False


        # -------------------------
        # 0 - Simulation Setup
        # -------------------------
        self._sim = SimulationBaseClass.SimBaseClass()
        self.process = self._sim.CreateNewProcess("simProcess")
        self.process.addTask(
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
        self._sim.AddModelToTask("simTask", self._satellite, ModelPriority=0)


        # -------------------------
        # 2 - Reaction Wheels
        # -------------------------
        self.factory = simIncludeRW.rwFactory()
        self.wheels = []

        for axis in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
            wheel = self.factory.create(
                "custom",
                axis,
                maxMomentum=0.01,   # momentum limit
                Omega=0.0,          # start with the wheel not spinning
                Omega_max=6000.0,   # speed limit
                u_max=0.001,        # motor torque limit
                RWModel=messaging.BalancedWheels,
            )
            self.wheels.append(wheel)

        # create RW object container and tie to our satellite
        self._rw_effector = (
            reactionWheelStateEffector.ReactionWheelStateEffector()
        )
        self._rw_effector.ModelTag = "ReactionWheels"

        self.factory.addToSpacecraft(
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
            self.factory.getConfigMessage()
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


    def reset(self, initial_attitude, target_attitude, perturbations):
        """
        Reset the spacecraft state for a new episode.
        Initialize the Basilisk simulation only on the first reset.
        For subsequent episodes, reuse the existing simulation and
        keep the internal Basilisk clock running.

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
        self._phase = self.rng.uniform(0, 2*np.pi)

        # normalized direction vectors for disturbance torques
        v = self.rng.normal(size=3)
        self._cst_dist_torque_direction =  v / np.linalg.norm(v)
        v = self.rng.normal(size=3)
        self._prd_dist_torque_direction = v / np.linalg.norm(v)

        # Clear control and disturbance commands
        zero_torque = messaging.CmdTorqueBodyMsgPayload()
        zero_torque.torqueRequestBody = [0.0, 0.0, 0.0]

        self._body_torque_msg.write(zero_torque)
        self._dist_torque_msg.write(zero_torque)


        # ---------------------------------
        # 1 - Satellite Inertia & Attitude
        # ---------------------------------
        self._satellite.hub.IHubPntBc_B = (
            simHelpers.np2EigenMatrix3d(
                np.diag(
                    self._sample_moi(
                                    self.rng,
                                    perturbations[0]
                    )
                ).flatten()
            )
        )
        self._satellite.hub.sigma_BNInit = initial_attitude


        # -------------------------
        # 2 - Reaction Wheel Speeds
        # -------------------------
        for wheel in self.wheels:
            wheel.Omega = 0.0


        # -------------------------
        # 5 - Initialize Simulation
        # -------------------------
        if not self._initialized:
            self._sim.InitializeSimulation()
            self._initialized = True

        else:
            # Keep Basilisk simulation time and scheduler running.
            # Only reset the physical states.
            manager = self._satellite.dynManager

            manager.getStateObject("hubSigma").setState(
                np.asarray(initial_attitude, dtype=float).reshape(3, 1)
            )

            manager.getStateObject("hubOmega").setState(
                np.zeros((3, 1))
            )

            manager.getStateObject("reactionWheelOmegas").setState(
                np.zeros((len(self.wheels), 1))
            )


        # -------------------------
        # 6 - Get Satellite State
        # -------------------------
        manager = self._satellite.dynManager

        attitude = np.asarray(
            manager.getStateObject("hubSigma").getState()
        ).flatten()

        omega = np.asarray(
            manager.getStateObject("hubOmega").getState()
        ).flatten()

        wheel_speeds = np.asarray(
            manager.getStateObject("reactionWheelOmegas").getState()
        ).flatten()

        attitude_error = rbk.MRPswitch(
            np.asarray(
                rbk.subMRP(attitude, self._target_attitude),
                dtype=float
            ),
            1.0
        )


        return SimState(
            time=0.0,
            omega_BN_B=omega,
            sigma_BR=attitude_error,
            wheel_speeds=wheel_speeds
        )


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
        if not self._initialized:
            raise RuntimeError("Call reset() before step().")

        # 1. Write body torque command
        payload = messaging.CmdTorqueBodyMsgPayload()
        body_torque_cmd = np.clip(body_torque_cmd, -1, 1)
        body_torque_cmd_scaled = body_torque_cmd * 0.001 # multiply with motor torque limit
        payload.torqueRequestBody = body_torque_cmd_scaled.tolist()
        self._body_torque_msg.write(payload)

        # 2. Apply external disturbance torque
        disturbance_cst = (self._cst_dist * self._perturbations[1]  # max disturbance * strength in %
                           * self._cst_dist_torque_direction)       # direction

        disturbance_prd = (self._prd_dist
                           * self._perturbations[2]
                           * np.sin(2.0 * np.pi * self._time / self._period + self._phase)
                           * self._prd_dist_torque_direction)

        dist_payload = messaging.CmdTorqueBodyMsgPayload()
        dist_payload.torqueRequestBody = (disturbance_cst + disturbance_prd).tolist()
        self._dist_torque_msg.write(dist_payload)

        # Advance Basilisk using its absolute simulation clock
        current_nanos = self._sim.TotalSim.CurrentNanos
        next_stop = current_nanos + macros.sec2nano(
            self.control_time_step
        )

        self._sim.ConfigureStopTime(next_stop)
        self._sim.ExecuteSimulation()

        # Keep RL episode time separate
        self._time += self.control_time_step


        # 4. Return updated physical state
        return self._get_state()


    def _sample_moi(self, rng, moi_uncertainty=0.0, max_tries=1000):
        """Samples disturbed inertia vector that is triangularly valid"""
        inertia = np.array([0.006666666666666667, 0.04186666666666667, 0.04186666666666667])
        for _ in range(max_tries):
            inertia_dist = inertia * rng.uniform(1 - moi_uncertainty, 1 + moi_uncertainty, size=3)
            a, b, c = inertia_dist
            if a + b >= c and a + c >= b and b + c >= a:
                return inertia_dist
        raise RuntimeError("no valid inertia found")