# GSP equations as implemented (GSP-N, DDQN actor, stateless DDPG head, `cert/base_gate.yml`)

Index convention. `t` is the observation index: `o_t` is what ARGoS returns after `t` actions (`t = 0` is the episode start). The actor picks `a_t` from `o_t`. ARGoS steps to `o_{t+1}`. In `Main.py` the loop counter `time_steps = t + 1` at the act site. N = 4 robots, indices mod N. Trace rows: `env_step = t`, act row `step = t + 1`, store row `store_step = t + 1`.

Symbols. `θ_t` is the object heading in degrees (`obj_stats[5]`, Euler Z, argos/collectiveRlTransport.cpp:918). `p̄_{i,t}` is robot i's filtered proximity scalar. `Φ` is the GSP head (MLP, tanh output). `ŷ_{i,t} = Φ(x_{i,t})` is the clean head output. `ε ~ N(0, 0.1)` is head exploration noise. `ỹ_{i,t} = clamp(ŷ_{i,t} + ε, −1, 1)` in training and `ỹ = ŷ` in eval. `y_t` is the label.

All tests named below are in `tests/integration/cert/` and run on the production path (real ARGoS plus `rl_code/Main.py` with `INSTRUMENT_TRACE`).

## 1. Label

`y_t = clip(100 · (π/180) · wrap(θ_{t+1} − θ_t), −1, 1)`. Here `wrap` maps to [−180°, 180°) after both angles are put in [0°, 360°). The label is the same for every robot.

- Code: rl_code/src/env.py:38-44 (`calculate_gsp_reward`). It is called at Main.py:1432. `θ_t` is carried forward at Main.py:1075 and Main.py:1530.
- Test: `test_equations.py::test_eq1_label_from_object_heading`. It recomputes `y_t` from the traced `θ` and checks every h5 `gsp_target` row and every stored replay label.
- MISMATCH (C-7, fixed): the comment said "multiply by 10", but the code multiplies by 100. The false comment is deleted. The existing guard is `tests/test_env/test_gsp_reward.py::test_perfect_prediction_nonzero_change`.
- C-8 (measured): seed 2000, 1 episode, 1500 steps. Max |Δθ| = 0.0094 rad/step and the saturated share is 0.0%. The claim "0.09 rad/step" was not observed here. The label saturates for |Δθ| ≥ 0.01 rad. Ruling: the ×100 scale stays as it is for now. Task 12 re-checks saturation on trained policies.
- Wrap edge: the interval is [−π, π), not (−π, π]. This differs only at exactly ±π.

## 2. Head input (GSP-N)

`x_{i,t} = [p̄_{i,t}, ỹ_{i,t−1}, p̄_{i−1,t}, ỹ_{i−1,t−1}, p̄_{i+1,t}, ỹ_{i+1,t−1}]`, with `ỹ_{·,−1} = 0`.
`p̄_{i,t} = Σ_{k∉F_{i,t}} prox_{i,t,k} / |F_{i,t}|`. `F_{i,t}` is the set of the 24 sensors within ±60° (`PROX_FILTER_ANGLE_DEG`) of robot i's bearing to the object.

- Code: neighbours are set at rl_code/src/agent.py:534-541 as `[i−1, (i+1) mod N]`. The vector is built at agent.py:807-885 (`make_gsp_states`). `p̄` is computed at Main.py:1106-1116 and Main.py:1547-1555, with the sensor filter at agent.py:920-950. The input uses `p̄_t` and the previous `ỹ` (Main.py:1533-1534, 1687). The head is called at agent.py:1052-1125.
- Test: `test_eq2_head_input_is_ring_neighbour_messages`. It checks every traced `gsp_head_input` against `x_{i,t}` rebuilt from the traced `p̄` and `gsp_used`. It recomputes `p̄` from the raw prox and bearing. It also checks that the index ring is the physical ring: the angular order of the robots around the object is a rotation of 0..3 at every step (C-4). Measured: 100% of 1501 steps.
- MISMATCH, KEPT (ruling): `p̄` divides the sum of the non-object sensors by the number of object-facing sensors. Measured: |F| = 8 at every step, so `p̄` is exactly 2 × the mean of the other 16 sensors. It is kept for comparability with earlier runs. The test asserts this formula.
- MISMATCH, KEPT (ruling), train/eval shift #2 (C-15/C-49): the fed-back previous prediction is the noisy `ỹ`, not `ŷ`. This applies to the robot's own value and to the neighbour messages. In eval it is `ŷ`. So the head's input distribution shifts between train and eval, on top of the actor-input shift in eq. 4.
- Note: `GSP_INPUT_SIZE: 4` in the base gate is inert for GSP-N. agent.py:132 sets the input size to 6.
- BANNED (C-24, ruling): `make_gsp_states` appends to the history ring at every call. That is once at predict time and twice at store time (Main.py:1835, 1842). With `GSP_INPUT_TEMPORAL_STACK_K > 1` or R-GSP-N, the stacks are therefore out of order. The six enrichment flags (`GSP_INPUT_INCLUDE_GOAL`, `_CYL_REL`, `_CYL_BEARING_DELTA`, `_PAYLOAD_STATE`, `_SELF_DYNAMICS`, `GSP_INPUT_FULL_PROX`) build the stored `x_t` from `o_{t+1}`. All of these now raise at startup (rl_code/src/gsp_bans.py, called at Main.py:100) until the ring is fixed. Test: `test_banned_gsp_config_fails_at_startup` (one case per lever), plus tests/test_diagnostics/test_gsp_bans.py.

## 3. Prediction timing

`ŷ_{i,t} = Φ(x_{i,t})` and `ỹ_{i,t}` is spliced into the actor input for `a_t`, as `degrees(ỹ/10)` at agent.py:577. It is not lagged.

- Code: Main.py:1791-1803 (predict), then Main.py:2166 and Main.py:1177 (`make_agent_state`), then the act site.
- Test (Task 1/3): `test_trace.py::test_trace_written_with_expected_keys`. It checks that the actor slot equals `degrees((gsp_pred+pred_noise)/10)` on the same act row. The ordering of `x` against `p̄_t` is covered by the eq. 2 test.

## 4. Train noise

`ε ~ N(0, NOISE = 0.1)`. It is added and clamped to ±`min_max_action` (the actor's value, 1.0) in GSP-RL actor.py:746-750, and only when `test` is false. In eval `ε = 0`.

- Test (Task 1/5): `test_trace.py::test_trace_written_with_expected_keys` (noise std ≈ 0.1, nonzero in train) and `test_eval_mode.py::test_eval_mode_is_eval` (noise = 0 in eval).

## 5. Stored pair and store filter

At loop step `t + 1`, robot i stores `(x_{i,t}, y_t)` into the head replay if `p̄_{i,t} > 0` and `stats_{i,t+1}[0] > GSP_STORE_FORCE_THRESHOLD`. Only 0 or unset is allowed.

- Code: Main.py:1835 (stored `x_t` is rebuilt from `p̄_t` and `ỹ_{t−1}`), Main.py:2035-2042 (filter and store), Main.py:1812-1813 (threshold).
- Test: `test_eq5_stored_pair_alignment_and_filter`. Every replay write (traced from the replay slot itself) matches `(x_{i,t}, y_t)` at the right step and passes the filter as written above. It also checks that the base gate threshold is 0.0. Alignment holds (C-16). Measured after the fix: 308 of 6000 robot-steps stored.
- MISMATCH-FIXED (new, ruling: own prox): the filter used to read entry i of `make_gsp_states`' flat prox list `[p̄_0, p̄_3, p̄_1, p̄_1, …]`. So robots 1, 2 and 3 were filtered on `p̄_3`, `p̄_1` and `p̄_1`. Before the fix this disagreed with the own-value filter on 540 of 6000 robot-steps, and 446 pairs were stored. The test was red before the fix.
- BANNED (C-18/C-19, ruling): `stats[i][0] = |pos_i − (r/2)(ω_L+ω_R)·heading_i|` (cpp:1319-1325). That is a distance from the world origin, not a force. The test asserts this formula to 1e-3. Measured min = 7.03, so threshold 0 selects every step. `GSP_STORE_FORCE_THRESHOLD ≠ 0` now raises at startup with a message naming C-18/C-19 (gsp_bans.py).
- The filter reads `stats` at `t+1`, not at `t`. This is inert at threshold 0.

## 6. Offset schedule

The head attempts one update when `actor learn_step_counter % GSP_LEARNING_FREQUENCY == 0` (checked before the actor update). That gives `ceil(U/N)` attempts. The head is frozen between updates.

- Code: GSP-RL actor.py:977. Test (Task 9): `test_offset.py::test_gsp_updates_every_n_actor_updates`, `::test_head_frozen_between_updates`.

## 7. Self-reference (measurement, C-6)

`y_t` depends on `a_t`, which depends on `ỹ_t = Φ(x_t)`. So the label distribution is a function of Φ.

- Test: `test_eq7_self_reference_label_shift_after_one_head_update`. Seed 2000, gate gap 4, 2 training episodes of 1500 steps, offset 1000. The head had exactly 1 update after episode 0 and 2 after episode 1, checked by digest. The actor is frozen at Episode_0 in test mode (greedy, ε = 0). There were two 1500-step test episodes per arm, with the same seeds.
- Result, after the store-filter fix: label histogram (40 bins on [−1, 1]). KL(after‖before) = 0.0687 nats. The repeat-run floor KL(before_repeat‖before) = 0.0000, because the rollouts were bit-identical. Mean moved −0.0517 → 0.0228 and std moved 0.405 → 0.385 (n = 3000 labels per arm). Before the fix the same setup gave KL = 0.0387, a floor of 0, and mean 0.025 → 0.045.
- Scope: this is one seed and one checkpoint pair early in training. A full version needs several seeds, head-update pairs taken at several training stages, and per-step paired divergence. It should also report the head's error against both label distributions, to show whether the coupled map contracts (C-52).

## Logged correlation (C-40, MISMATCH-FIXED)

The h5 `gsp_heading` row r holds `ỹ_r`, the fresh prediction for `y_r`. Row r of `gsp_target` holds `y_{r−1}`. The corr attrs paired them on the same row, which put them one step out of alignment. `HDF5Logger(pred_target_shift=1)` now pairs row r with row r+1 (hdf5_logger.py:878-884). Main.py:149 passes 1, or 0 under `GSP_ACTION_CONDITIONED`, whose column holds the consumed prediction. Test: `test_logged_pred_target_corr_is_aligned`. It fails at shift 0. Measured on seed 2000: aligned corr 0.0086, old misaligned corr 0.0036.
