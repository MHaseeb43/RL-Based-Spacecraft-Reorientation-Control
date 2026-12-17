# WP 2000 – RL Framework Definition (State, Action, Reward)

Project: Robust RL-based Spacecraft Reorientation Control
Implementation: `configs/env.yaml`, `rl_reorientation/envs/reorientation_env.py`, `rl_reorientation/envs/reward.py`
Background and references: `docs/WP1200_literature_review.md`

---

## 1. Control problem

| | |
|---|---|
| Maneuver | large-angle **rest-to-rest** reorientation: from an arbitrary attitude at rest to a target attitude at rest |
| Actuators | 3 reaction wheels, one per body axis (spacecraft: Bevo2-Sat from Basilisk `scenarioAttitudeConstraintViolation`, same values as the teammate's `bsk_sim.py`) |
| Requirements | control accuracy (goal 0.25°), fast maneuver (short settling time), low control effort |
| Robustness | principal moments of inertia ±10–30 %, constant and periodic external disturbance torques |
| Comparison | classical controller on identical Monte Carlo scenarios (WP 5000). PD baseline: WP 3400 (teammate) |

The agent replaces the attitude controller. Every control step $\Delta t$ it reads the observation and commands
reaction wheel motor torques. Basilisk integrates the dynamics with a finer step.

---

## 2. MDP formulation

| Element | Definition | Config |
|---|---|---|
| Control step | $\Delta t = 0.5$ s (agent decision rate 2 Hz), same as `bsk_sim.py` | `simulation.dt` |
| Integration step | 0.1 s (Basilisk), same as `bsk_sim.py` | `simulation.integration_dt` |
| Episode length | up to `max_steps` (600 steps = 300 s), set per curriculum phase | `simulation.max_steps` |
| Initial state | random target attitude $\sigma_{RN}$; initial error angle $\varphi_0$ from the phase range about a uniformly random axis; $\omega_0 = 0$, wheels at rest | curriculum phase |
| Dynamics randomization | one perturbation sample per episode (inertia, disturbance torque) | `configs/uncertainty.yaml` |
| Termination | spin-up: $\lVert\omega_{BR}\rVert > \omega_{\text{lim}}$ (penalty, true terminal state); $\omega_{\text{lim}}$ = `max_rate_deg_s: auto` = 0.7 × max. achievable body rate | `termination` |
| Truncation | time limit reached. Reported as `truncated`, so SB3 bootstraps the value and doesn't treat it as terminal | – |
| Discount | $\gamma = 0.998$ (horizon ≈ 250 s, see below) | `configs/algorithms/*.yaml` |

**Time step and discount (decision).** The effective planning horizon is about $\Delta t/(1-\gamma)$. The agent acts
every $\Delta t = 0.5$ s and Basilisk integrates with 0.1 s, the same rates as the team's Basilisk simulation
(`bsk_sim.py`) and the Bevo2-Sat example. With $\gamma = 0.998$ the horizon is ≈ $0.5/(1-0.998)$ = 250 s, far above
the braking time: Bevo2-Sat brakes from its max. achievable rate in $h/L_{\max}$ = 0.01 / 0.001 = 10 s
(`test_planning_horizon_covers_braking`). $\gamma = 0.998$ was chosen when $\Delta t$ was 0.1 s, where 0.99 gave only
10 s against ~24 s of braking. At $\Delta t = 0.5$ s, $\gamma = 0.99$ already gives 50 s, and a shorter horizon usually
learns faster, so 0.99 is an option to compare in WP 4000. For reference, Elkins et al. used about 11 Hz and
Retagne et al. 0.1 Hz.

---

## 3. State space (WP 2100)

One observation frame:

$$
o_t = \Big[\; q_{BR} \;,\; \tfrac{\omega_{BR}^B}{\omega_s} \;,\; \tfrac{\Omega}{\Omega_{\max}} \;,\; a_{t-1} \;\Big]
\in [-2, 2]^{\,4 + 3 + N + n_a}
$$

| Component | Dim | Normalization | Why |
|---|---|---|---|
| Error quaternion $q_{BR}$ (scalar first, $q_0 \ge 0$) | 4 | unit norm | attitude error relative to the target. The supervisor requires quaternions. Fixing $q_0 \ge 0$ removes the $q$/$-q$ ambiguity and always describes the short rotation |
| Rate error $\omega_{BR}^B$ | 3 | ÷ $\omega_s$ (`rate_scale: auto` = max. achievable rate / 2 = 0.75 rad/s) | needed to brake; together with $q$ this is the full rigid-body state |
| Wheel speeds $\Omega$ | N | ÷ $\Omega_{\max}$ | wheels have a speed limit (saturation). Stored wheel momentum also shapes the hub dynamics through the gyroscopic term |
| Previous action $a_{t-1}$ | $n_a$ = 3 | already in [−1, 1] | see "Why the previous action" below |

- With 3 reaction wheels (one per body axis), the frame has **13** inputs (4 + 3 + 3 + 3) for both action types.
- **Why the previous action** (question from the supervisor). With a single frame and no actuator delay, it isn't
  strictly needed for the Markov property. Its main purpose is to work with stacking: to infer the unknown inertia
  from the response, the agent needs both the change in rate and the torque that caused it,
  $\Delta\omega \approx J^{-1} L\,\Delta t$. Past states alone show only the effect. Secondary benefits: it supports
  smooth torque profiles together with the effort penalty, and it covers any delay between command and applied
  torque. Its value will be checked by training with and without it (`include_prev_action`).
- Values are clipped to ±2 to match the declared observation space. **Rate normalization:** the max. achievable
  body rate is $\omega_{\text{reach}} = \max_k h_k / J_{kk}$ with $h_k = J_s\Omega_{\max}\sum_i \lvert\hat g_i\cdot\hat e_k\rvert$,
  1.5 rad/s about x for Bevo2-Sat. Its x inertia is about 6 times smaller than y and z, which reach only 0.24 rad/s.
  `rate_scale: auto` sets $\omega_s = \omega_{\text{reach}}/2$ = 0.75 rad/s, so the whole physically reachable range
  with nominal inertia maps into [−2, 2] and the rate observation is never clipped. In practice the episode
  terminates at 1.05 rad/s (Sec. 5), below the clip at $2\omega_s$ = 1.5 rad/s, which also covers the larger rates
  reachable with −30 % inertia. **Drawback:** y and z rates only use about ±0.32 of the range, so the network sees
  them as small numbers. A per-axis rate scale ($\omega_{\text{reach},k}/2$) would fix this; decide in WP 4000.
  A number in `rate_scale` overrides the computed value.
- **Conversion.** Basilisk provides the MRP error $\sigma_{BR}$ (shadow set, $|\sigma| \le 1$). The quaternion is
  $q_0 = \frac{1-\sigma^2}{1+\sigma^2},\; \mathbf q = \frac{2\sigma}{1+\sigma^2}$ (equivalent to
  `RigidBodyKinematics.MRP2EP`). $q_0 \ge 0$ follows automatically from $|\sigma| \le 1$. The principal error angle
  is $\varphi = 2\arccos q_0$.
- **Markov property.** For a rigid body with reaction wheels, $(q, \omega, \Omega)$ is the complete dynamic state.
  The true inertia and the disturbance torque change each episode but aren't observed, which makes the problem
  partially observable. `stack_frames: k` feeds the last $k$ frames, so the agent can infer them from the
  response (Retagne et al. 2024 used 5). The supervisor considers this "definitely worth trying" and expects it to
  beat the single-frame formulation. Larger $k$ means a bigger network input and more training time, so $k$ is
  chosen by a sweep in WP 4000 (e.g. $k$ = 1, 3, 5, 10), comparing performance against training cost. The default
  is 1 until then.
- **Known limitation.** A unique short-rotation choice jumps at exactly $\varphi = 180°$, where both rotation
  directions are equally short. This holds for the quaternion with $q_0 \ge 0$ as well as for the MRP shadow set.
  It's a single attitude, so this is acceptable. A 6D (two DCM columns) representation would be the continuous
  alternative (Zhou et al. 2019).
- **Alternatives kept in code:** `attitude: "mrp"` (3-D MRP error, as in Retagne et al.) for comparison.

---

## 4. Action space (WP 2200)

| Option | `action.type` | Action | Mapping to wheels |
|---|---|---|---|
| **A (default)** | `body_torque` | $a \in [-1,1]^3$ | $L = a\,L_{\max}$; Basilisk `rwMotorTorque` computes $u$ with $-G_s u = L$ (minimum norm) |
| B | `wheel_torque` | $a \in [-1,1]^N$ | $u = a \, u_{\max}$ |

$G_s = [\hat g_1 \dots \hat g_N]$ holds the **nominal** spin axes. The wheels act on the hub with $-G_s u$. Each
wheel torque is limited to $\pm u_{\max}$ by the reaction wheel model. With `body_torque_max: null`, $L_{\max}$ is
computed from the nominal axes as $L_{\max} = u_{\max} / \max_{c \in \{\pm 1\}^3} \lVert G_s^{+} c \rVert_\infty$,
which gives exactly $u_{\max}$ for the current layout of 3 orthogonal wheels: each wheel serves one body axis, so
every action in $[-1, 1]^3$ is reachable. The allocation is linear, so the worst case of the action box lies at a
corner. The computation matters for skewed or redundant layouts: with the earlier tetrahedral 4-wheel layout it gave
0.82 $u_{\max}$, because action $[1, 1, 1]$ needed 1.22 $u_{\max}$ on one wheel. A number in `body_torque_max`
overrides the computed value.

| | A: body torque + allocation | B: wheel torques |
|---|---|---|
| Size | 3 | N (3) |
| Literature | Retagne 2024 (`rwMotorTorque`), Elkins 2022, example code | – |
| Learning difficulty | smaller, directly physical action | larger action space; agent must also learn the allocation |
| Wheel redundancy | none with 3 orthogonal wheels: the allocation is the exact inverse of $G_s$ | none: $G_s$ has no null space with 3 wheels |
| Basilisk | standard FSW chain: body torque → `rwMotorTorque` → wheels | `ArrayMotorTorqueMsg` directly |
| Baseline comparison | a classical controller outputs the same body torque through the same allocation, so the comparison is like for like | a classical controller needs its own allocation |

**Decision (supervisor).** Option A: the agent outputs the 3-axis control torque, and the existing Basilisk module
`rwMotorTorque` splits it across the wheels. The allocation lives in the simulator (WP 3100). The environment only
scales the action. Interface: `sim.step(L)` with $L$ the desired body torque in N·m. Because Basilisk's
`rwMotorTorque` expects the "required" torque $L_r = -L$, the sign must be verified in the Basilisk implementation
(contract and test in `basilisk_sim.py` / `tests/test_env.py`). Option B remains for comparison.
PD baseline: WP 3400 (teammate).

The normalized range [−1, 1] matches SB3's squashed Gaussian policies (SAC uses tanh). Physical limits are applied
by scaling, so the network never has to learn the torque magnitude scale.

---

## 5. Reward function (WP 2300)

$$
r_t = \underbrace{w_p(\varphi_{t-1} - \varphi_t)}_{\text{progress}}
\;+\; \underbrace{\begin{cases} +b & \text{at rest in goal} \\ -c & \text{otherwise}\end{cases}}_{\text{goal / time}}
\;-\; \underbrace{w_u \textstyle\sum_i |a_i|}_{\text{effort}}
\;-\; \underbrace{w_\omega \lVert\omega_{BR}\rVert}_{\text{rate (opt.)}}
\;-\; \underbrace{P\,[\text{spin-up}]}_{\text{termination}}
$$

"At rest in goal" means $\varphi_t \le 0.25°$ **and** $\lVert\omega_{BR}\rVert \le 0.05$ °/s. This is the same
criterion as the settling metric. All rates in the reward, termination and settling criterion are in °/s.

| Term | Weight | Value | Purpose |
|---|---|---|---|
| Progress ($\varphi$ in deg) | $w_p$ | 1.0 | dense guidance toward the target |
| Goal bonus / time penalty | $b$ / $c$ | 1.0 / 0.01 per step | reach the target quickly and stay there at rest |
| Effort | $w_u$ | 0.01 | low control effort; suppresses jerky commands (Elkins 2022) |
| Rate ($\omega$ in °/s) | $w_\omega$ | 0 (off) | optional extra damping if overshoot appears in training |
| Termination | $P$ | 100 (once) | spacecraft spun up beyond $\omega_{\text{lim}}$ (`max_rate_deg_s: auto` = 0.7 × max. achievable body rate, 60.2 °/s = 1.05 rad/s for Bevo2-Sat) |

**Design rationale.**
- **The progress term can't be exploited by oscillating.** It is close to potential-based shaping with
  $\Phi = -w_p\varphi$ (Ng et al. 1999), but not identical: exact policy invariance needs $\gamma\Phi(s') - \Phi(s)$.
  Our term equals that plus a small extra penalty,
  $w_p(\varphi_{t-1} - \varphi_t) = \big[\gamma\Phi(s_t) - \Phi(s_{t-1})\big] - w_p(1-\gamma)\varphi_t$,
  which only adds a mild push toward small error (0.002 per degree and step at $\gamma = 0.998$). The telescoping
  argument still holds: the undiscounted sum is $w_p(\varphi_0 - \varphi_T)$, independent of the path, and under
  discounting, moving away first and coming back later is a net loss. This addresses the back-and-forth slewing
  that Elkins et al. observed with PPO.
- **Effort in the reward vs. the metric.** The reward's effort term uses $\sum|a_i|$ on the 3 normalized body
  torques, while the evaluation metric uses the applied wheel torques (L1/L2). The difference is intentional.
- **No wheel saturation term.** Basilisk's reaction wheel model already enforces $\Omega_{\max}$: torque that would
  push a wheel past it is not applied. A saturated wheel already costs reward (no torque, no progress, the time
  penalty keeps running), and the agent sees $\Omega$ in its observation, so a separate penalty is redundant.
- **Termination threshold.** `max_rate_deg_s: auto` = 0.7 × $\omega_{\text{reach}}$ = 60.2 °/s (1.05 rad/s). It terminates runaway
  spin-ups and must stay **below** the max. achievable rate: the wheels can't spin the spacecraft faster than
  $\omega_{\text{reach}}$ (1.5 rad/s about x for Bevo2-Sat), so a threshold above it (such as the earlier
  1.5 × $\omega_{\text{reach}}$) never triggers. Only spin-ups about x can reach it, because y and z top out at
  0.24 rad/s.
  - **Not too high.** With +30 % inertia the max. achievable rate drops to $\omega_{\text{reach}}/1.3$ = 1.15 rad/s.
    1.05 rad/s stays below it, so runaway spin-ups still trigger termination. Factors above about 0.77 become
    unreachable at +30 % inertia.
  - **Not too low.** A time-optimal rest-to-rest slew of 180° peaks at $\sqrt{\alpha_k \pi}$ with
    $\alpha_k = L_{\max}/J_{kk}$: 0.69 rad/s about x with nominal inertia, and 0.82 rad/s with −30 % on $J_{xx}$.
    1.05 rad/s leaves a margin of about 28 %, so legitimate maneuvers aren't terminated. About y and z the slew is
    capped by wheel momentum at 0.24 rad/s, far below the threshold.
- **The goal requires rest**, as the rest-to-rest scenario does. Otherwise the agent could pass through the target
  at speed and still collect the bonus.
- **Goal rate 0.05 °/s.** The earlier 0.01 rad/s (0.57 °/s) was too loose to count as at rest. One full-torque
  step about x changes the rate by 4.3 °/s, so 0.05 °/s is already demanding; tighten towards 0.01 °/s later.
- **Magnitudes.** Total progress is at most 180 per episode. The goal bonus pays off as soon as the agent settles:
  every step at rest adds 1.0. The time penalty and effort (≤ 0.03 per step with 3 body-torque actions) are small compared with
  the progress per step during a slew (several tenths of a degree). The termination penalty is larger than any
  achievable progress, so spinning up never pays.
- **Residual torque.** Retagne et al. found that RL agents never output exactly zero torque, so the spacecraft never
  fully comes to rest. The effort penalty and the rate condition in the goal both push the action toward zero at
  the target. Steady-state error is evaluated explicitly in WP 5400.

**Known failure modes to watch in training**

| Symptom | Likely cause | Adjustment |
|---|---|---|
| Overshoot / oscillation about the target | horizon too short (Sec. 2), no damping incentive | raise $\gamma$ or $\Delta t$; set $w_\omega > 0$ |
| Reaches 1–2° but not 0.25° | progress per step too small near the goal compared with noise and effort | lower $w_u$ near the goal; raise $b$ |
| Wheels saturate on long slews | stored momentum not managed | add a wheel saturation penalty back; observation already contains $\Omega$ |
| Frequent spin-up terminations early in training | exploration with full torque | expected at first; curriculum phase 1 uses small slews |

---

## 6. Parameters that depend on other WPs

| Parameter | Current | Depends on | Action |
|---|---|---|---|
| $u_{\max}$, $\Omega_{\max}$, $J$, wheel layout | Bevo2-Sat: $u_{\max}$ = 1e-3 N·m, 6000 rpm, $J$ = diag(0.0067, 0.0419, 0.0419) kg·m², 3 wheels on x, y, z | WP 3100 (same as `bsk_sim.py`) | confirm with the supervisor |
| $\omega_s$ (rate normalization), $\omega_{\text{lim}}$ | auto: 0.75 rad/s, 60.2 °/s (1.05 rad/s) | max. achievable rate with Bevo2-Sat wheels | both follow the wheels automatically ($\omega_{\text{reach}} = \max_k h_k/J_{kk}$; $\omega_s = \omega_{\text{reach}}/2$, $\omega_{\text{lim}} = 0.7\,\omega_{\text{reach}}$) |
| Disturbance magnitudes | 1e-5 N·m | $u_{\max}$ of Bevo2-Sat | 1 % of $u_{\max}$ = 1e-3 N·m |
| $\Delta t$, $\gamma$ | 0.5 s, 0.998 | braking time (Sec. 2), `bsk_sim.py` time steps | compare $\gamma$ = 0.99 in WP 4000 |
| Reward weights | Sec. 5 | training results | tune in WP 4000 |

---

## 7. Verification

Unit tests (`pytest`, 35 tests, no Basilisk needed; a numpy rigid-body model stands in for the simulator):

- Gymnasium API compliance for both action types and with frame stacking
- Quaternion observation: unit norm, $q_0 \ge 0$, $2\arccos q_0$ equals the error angle
- Default action is the body torque (13 inputs with 3 wheels); allocation delivers exactly the commanded hub torque with minimum norm (reference for `rwMotorTorque`); a positive body torque command increases the rate about that axis (sign contract for the Basilisk sim)
- With the computed $L_{\max}$, every action in $[-1, 1]^3$ maps to wheel torques within $\pm u_{\max}$
- Monte Carlo runner returns one row of metrics per seeded episode (stand-in zero-torque controller; PD baseline: WP 3400, teammate)
- Goal bonus only at rest; progress term telescopes to zero for a back-and-forth slew; termination on spin-up
- Goal and rate penalty use the rate in °/s
- `max_rate_deg_s: auto` resolves to a value strictly below the max. achievable body rate, also with +30 % inertia, and full torque about z triggers termination; `rate_scale: auto` keeps the rate observation inside ±2 up to wheel saturation; numeric values override both
- The stand-in simulator enforces the wheel speed limit as Basilisk does (no reward term needed for it)
- Inertia samples stay within ±10/20/30 % and are physically valid; periodic disturbance averages to the constant part

