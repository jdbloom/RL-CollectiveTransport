"""HDF5-based episode data logger — drop-in replacement for pkl data_logger.

Main.py creates one HDF5Logger per experiment. Each episode is written
as a group in the experiment's HDF5 file. No pkl files created.

Usage:
    logger = HDF5Logger("/path/to/experiment.h5")

    # Per timestep (same API as data_logger.writerow)
    logger.writerow(rewards, epsilon, termination, loss, ...)

    # End of episode
    logger.write_episode(episode_num)

    # Notify ingestion worker
    logger.notify(experiment_name)
"""

import os
import time
from typing import Optional

import h5py
import numpy as np

try:
    from src import episode_counter          # package import when run as a module
except Exception:                            # pragma: no cover - path-robust fallback
    try:
        import episode_counter               # when src/ is on sys.path
    except Exception:
        episode_counter = None

# Notification handled by ingestion worker (optional, external)

_SWMR_RETRY_COUNT = 8
_SWMR_RETRY_DELAY = 0.5  # seconds


def _open_h5_writer(path: str, mode: str = "a"):
    """Open an HDF5 file for writing, resilient to concurrent readers.

    Each run writes its OWN unique h5 — there is never a second writer to the
    same file — so HDF5's file lock protects nothing here and only causes harm:
    a passive reader (the daemon stale-check every tick, push_metrics every 3
    min, an analysis script) holds a shared lock and the writer's exclusive-lock
    acquisition fails with ``BlockingIOError: [Errno 11] unable to lock file``,
    crashing the whole training run mid-episode. Observed 2026-07-08 killing the
    ep~270 headline stop-grad cells (2410/2411) before they could reach ep500.

    Fix: open with file locking DISABLED so the writer never contends for a lock,
    regardless of any reader. libver='latest' keeps SWMR-read compatibility for
    external readers. Older h5py (< 3.5, no ``locking`` kwarg) falls back to a
    hardened retry-on-BlockingIOError loop (8 attempts × 0.5 s ≈ 4 s) so a run
    that has trained for hours is never killed by a transient lock.

    Returns an open h5py.File handle; caller is responsible for closing it.
    """
    try:
        return h5py.File(path, mode, libver="latest", locking=False)
    except TypeError:
        pass  # h5py < 3.5: no `locking` kwarg — fall through to the retry loop
    last_exc: Optional[Exception] = None
    for attempt in range(_SWMR_RETRY_COUNT):
        try:
            return h5py.File(path, mode, libver="latest")
        except BlockingIOError as exc:
            last_exc = exc
            if attempt < _SWMR_RETRY_COUNT - 1:
                time.sleep(_SWMR_RETRY_DELAY)
    raise last_exc  # type: ignore[misc]


class HDF5Logger:
    """Accumulates timestep data and writes to HDF5 at episode boundaries."""

    def __init__(
        self,
        hdf5_path: str,
        stelaris_sha: Optional[str] = None,
        rl_ct_sha: Optional[str] = None,
        gsp_rl_sha: Optional[str] = None,
        stelaris_branch: Optional[str] = None,
        rl_ct_branch: Optional[str] = None,
        gsp_rl_branch: Optional[str] = None,
        count_episodes: bool = True,
        pred_target_shift: Optional[int] = 0,
    ):
        """
        Args:
            hdf5_path: File to write to.
            stelaris_sha: Outer Stelaris repo commit sha at cell launch.
                Written as the ``stelaris_sha`` root attr. Enables post-hoc
                partitioning by code version. None is allowed (legacy paths).
            rl_ct_sha: RL-CollectiveTransport submodule commit sha at launch.
                Written as ``rl_ct_sha`` root attr.
            gsp_rl_sha: GSP-RL submodule commit sha at launch. Written as
                ``gsp_rl_sha`` root attr. Third repo in the three-sha provenance
                trio — see BLOCKED B-001 in repo root.
            stelaris_branch: Branch name for outer repo — written as
                ``stelaris_branch`` root attr for human readability.
            rl_ct_branch: Branch name for submodule — written as
                ``rl_ct_branch`` root attr.
            gsp_rl_branch: Branch name for GSP-RL — written as
                ``gsp_rl_branch`` root attr.
            count_episodes: When True (default), each executed episode is
                recorded in the durable per-node episode-counter ledger via
                the write_episode() hook. Set False for test/eval rollouts so
                the public counter reflects TRAINING episodes only. Default
                True preserves backward compatibility for existing callers.
            pred_target_shift: Rows by which the logged prediction leads the
                label it predicts. Main.py logs the fresh prediction for
                Δθ(t→t+1) on the same row as the label Δθ(t-1→t), so it
                passes 1; the corr attrs pair prediction row r with label
                row r + shift. None omits the corr attrs (alignment unverified).
        """
        if pred_target_shift is not None and (
                isinstance(pred_target_shift, bool) or not isinstance(pred_target_shift, int)
                or pred_target_shift < 0):
            raise ValueError(
                f"pred_target_shift must be None or a non-negative int, got {pred_target_shift!r}")
        self._pred_target_shift = pred_target_shift
        self.hdf5_path = hdf5_path
        self._count_episodes = bool(count_episodes)
        os.makedirs(os.path.dirname(hdf5_path), exist_ok=True)
        # Write provenance attrs once, at file creation. Subsequent episodes
        # append without touching root attrs.
        # libver='latest' is required for SWMR; swmr_mode=True is set here so
        # external probes can open with swmr=True immediately after __init__.
        with _open_h5_writer(self.hdf5_path) as h5f:
            if stelaris_sha:
                h5f.attrs["stelaris_sha"] = str(stelaris_sha)
            if rl_ct_sha:
                h5f.attrs["rl_ct_sha"] = str(rl_ct_sha)
            if gsp_rl_sha:
                h5f.attrs["gsp_rl_sha"] = str(gsp_rl_sha)
            if stelaris_branch:
                h5f.attrs["stelaris_branch"] = str(stelaris_branch)
            if rl_ct_branch:
                h5f.attrs["rl_ct_branch"] = str(rl_ct_branch)
            if gsp_rl_branch:
                h5f.attrs["gsp_rl_branch"] = str(gsp_rl_branch)
            h5f.swmr_mode = True
        self._reset()

    def _reset(self):
        """Clear buffers for a new episode."""
        self.reward = []
        self.reward_env_raw = []
        self.epsilon = []
        self.termination = []
        self.loss = []
        self.force_magnitude = []
        self.force_angle = []
        self.average_force_vector = []
        self.cyl_x_pos = []
        self.cyl_y_pos = []
        self.cyl_angle = []
        self.gate_stats = []
        self.obstacle_stats = []
        self.gsp_reward = []
        self.gsp_heading = []
        self.run_time = []
        self.robots_x_pos = []
        self.robots_y_pos = []
        self.robot_angle = []
        self.robot_failures = []
        self.com_X_pos = []
        self.com_Y_pos = []
        # GSP information-collapse diagnostics: predicted delta-theta target and squared error
        # per step, plus GSP-specific training loss per learning step.
        self.gsp_target = []
        self.gsp_squared_error = []
        self.gsp_loss = []
        # H-14 / first-principles diagnostic: the GSP head's actual input vector per
        # timestep per robot. Shape: (timesteps, num_robots, gsp_input_size).
        # When provided, enables offline supervised diagnostic training of a fresh
        # head on the same (input, label) pairs the live training saw — answering
        # "can the head learn at all when RL coupling and exploration are removed?"
        self.gsp_obs = []
        # Per-episode diagnostic scalars (FAU / weight norms / effective rank / Q-gap
        # / pred diversity). Namespaced keys prefixed with diag_*. Populated by
        # record_episode_diagnostics() once per diagnostic episode; written as HDF5
        # attrs on the episode group. See
        # docs/specs/2026-04-17-diagnostics-instrumentation.md for the full key list.
        self.episode_diagnostics: dict = {}
        # Fixed eval-batch states used for diagnostic computations. Stored as a
        # dataset on whichever episode first records them so reanalysis can
        # reconstruct exactly what was measured.
        self.eval_batch_states = None
        # E2E learning diagnostics: per-learn-step metrics from learn_DDQN_e2e.
        self.e2e_ddqn_loss = []
        self.e2e_gsp_mse_loss = []
        self.e2e_total_loss = []
        self.e2e_gsp_grad_norm = []
        self.e2e_gsp_grad_norm_pre_clip = []
        self.e2e_ddqn_grad_norm = []
        self.e2e_gsp_input_grad = []
        self.e2e_gsp_pred_mean = []
        self.e2e_gsp_pred_std = []
        self.e2e_gsp_label_mean = []
        self.e2e_gsp_label_std = []
        # Actor GSP-feature reliance diagnostic (causal-usage investigation): does
        # the actor's first-layer weight lean on the spliced GSP prediction over
        # training? actor_gsp_weight_ratio is the headline metric (~0 = ignored,
        # growing = used). Plus the pre/post standardization feature std to confirm
        # GSP_E2E_NORMALIZE_FEATURE actually rescales the spliced feature.
        self.e2e_actor_gsp_feature_weight_norm = []
        self.e2e_actor_obs_weight_norm_mean = []
        self.e2e_actor_gsp_weight_ratio = []
        self.e2e_gsp_feature_std_prenorm = []
        self.e2e_gsp_feature_std_postnorm = []
        # Sample-quality diagnostics (schema v4+) — (label, input) pairs captured at
        # each store_gsp_transition call site. Needed because the replay buffer lives
        # in the external gsp_rl library and we have no hook to query its composition.
        # Aggregated into attrs on write_episode; not stored as full datasets.
        self.stored_gsp_labels: list = []
        self.stored_gsp_inputs: list = []
        self.stored_gsp_actions: list = []
        # [ACTCOND] per-step per-robot (N, K) action-conditioned forecast
        # matrices, recorded at the Main.py PREDICT site (basis t — the same
        # basis as gsp_obs). Additive dataset, absent on non-actcond runs
        # (byte-identical off-path). See record_actcond_pred_matrix.
        self.actcond_pred_matrix: list = []
        # Phase 4 loss-step correlation diagnostic. One float per GSP learn step:
        # the Pearson correlation between the fresh forward-pass predictions used
        # in the MSE loss and the replay-buffer labels for that same batch.
        # Populated by record_gsp_loss_step_corr(); aggregated into
        # gsp_loss_step_corr_{mean,std,min,max} attrs on write_episode().
        # Empty list → no attrs written (non-GSP runs unaffected).
        self.gsp_loss_step_corr_samples: list = []
        # JEPA latent-space diagnostic scalars. Populated when GSP_JEPA_ENABLED=True.
        # jepa_pred_mse:    per-learn-step MSE between predictor output and target latent.
        # jepa_latent_var:  mean per-dim variance of the online encoder output z_t.
        # jepa_latent_rank: approximate effective rank of z_t (SVD-based threshold count).
        # Empty lists → no attrs written (non-JEPA runs unaffected).
        self.jepa_pred_mse: list = []
        self.jepa_latent_var: list = []
        self.jepa_latent_rank: list = []
        # M4 candidate-target logging (GSP_LOG_CANDIDATE_TARGETS). Per-step buffers
        # for all four candidate GSP targets, computed in Main.py every step
        # regardless of the active GSP_OUTPUT_KIND when the flag is on. Empty →
        # no datasets written (flag off → bit-identical behavior). See
        # docs/research/2026-07-04-gsp-actor-usage-instrumentation-prereg.md (M4).
        self.cand_target_delta_theta: list = []
        self.cand_target_future_prox: list = []
        self.cand_target_cyl_kin: list = []       # each entry is a length-3 vector
        self.cand_target_centroid_goal: list = []
        # OBSTACLE-CONTACT rule per-episode state (record_contact_state).
        # None → no attrs written (rule off → byte-identical h5). Main.py
        # records it once per episode, before write_episode, ONLY when the
        # rule is engaged — so every episode of an engaged run carries the
        # attrs (including no-contact episodes, the analysis denominators).
        self.contact_state: dict | None = None
        # GOAL-ENTRY bonus rule per-episode state (record_goal_state). Same
        # contract as contact_state above: None → no attrs written (rule off
        # → byte-identical h5); Main.py records it once per episode, before
        # write_episode, ONLY when the rule is engaged.
        self.goal_state: dict | None = None

    def writerow(
        self, rewards, epsilons, terminations, losses,
        force_magnitudes, force_angles, average_force_vectors,
        cyl_x_poses, cyl_y_poses, cyl_angles,
        gate_stats, obstacle_stats,
        gsp_rewards, gsp_headings,
        run_times, robots_x_poses, robots_y_poses, robot_angles,
        robot_failure, com_X_poses=0, com_Y_poses=0,
        gsp_target=None, gsp_squared_error=None, gsp_obs=None,
        env_rewards_raw=None,
    ):
        """Accumulate one timestep of data. Same signature as data_logger.writerow.

        ``rewards`` is the per-robot reward the learner received (ARM-DEPENDENT: it
        includes GSP_REWARD_COEF * gsp_reward shaping and any contact/goal rule terms).
        ``env_rewards_raw`` is the per-robot environment reward + proximity penalty
        only, identical for IC and GSP arms; see write_episode ``reward_env_raw``.
        """
        self.reward.append(rewards)
        if env_rewards_raw is not None:
            self.reward_env_raw.append(env_rewards_raw)
        self.epsilon.append(epsilons)
        self.termination.append(terminations)
        self.loss.append(losses)
        self.force_magnitude.append(force_magnitudes)
        self.force_angle.append(force_angles)
        self.average_force_vector.append(average_force_vectors)
        self.cyl_x_pos.append(cyl_x_poses)
        self.cyl_y_pos.append(cyl_y_poses)
        self.cyl_angle.append(cyl_angles)
        self.gate_stats.append(gate_stats)
        self.obstacle_stats.append(obstacle_stats)
        self.gsp_reward.append(gsp_rewards)
        if isinstance(gsp_headings, np.ndarray):
            gsp_headings = gsp_headings.tolist()
        self.gsp_heading.append(gsp_headings)
        self.run_time.append(run_times)
        self.robots_x_pos.append(robots_x_poses)
        self.robots_y_pos.append(robots_y_poses)
        self.robot_angle.append(robot_angles)
        self.robot_failures.append(robot_failure)
        self.com_X_pos.append(com_X_poses)
        self.com_Y_pos.append(com_Y_poses)
        if gsp_target is not None:
            self.gsp_target.append(gsp_target)
        if gsp_squared_error is not None:
            self.gsp_squared_error.append(gsp_squared_error)
        if gsp_obs is not None:
            # gsp_obs is a per-robot list of input vectors; convert array elements to lists for
            # consistent serialization (mirrors gsp_heading handling above).
            if isinstance(gsp_obs, np.ndarray):
                gsp_obs = gsp_obs.tolist()
            self.gsp_obs.append(gsp_obs)

    def record_e2e_diagnostics(self, diag: dict) -> None:
        """Record one e2e learning step's diagnostics."""
        self.e2e_ddqn_loss.append(float(diag.get('ddqn_loss', 0)))
        self.e2e_gsp_mse_loss.append(float(diag.get('gsp_mse_loss', 0)))
        self.e2e_total_loss.append(float(diag.get('total_loss', 0)))
        self.e2e_gsp_grad_norm.append(float(diag.get('gsp_grad_norm', 0)))
        self.e2e_gsp_grad_norm_pre_clip.append(float(diag.get('gsp_grad_norm_pre_clip', 0)))
        self.e2e_ddqn_grad_norm.append(float(diag.get('ddqn_grad_norm', 0)))
        self.e2e_gsp_input_grad.append(float(diag.get('gsp_input_grad') or 0))
        self.e2e_gsp_pred_mean.append(float(diag.get('gsp_pred_mean', 0)))
        self.e2e_gsp_pred_std.append(float(diag.get('gsp_pred_std', 0)))
        self.e2e_gsp_label_mean.append(float(diag.get('gsp_label_mean', 0)))
        self.e2e_gsp_label_std.append(float(diag.get('gsp_label_std', 0)))
        self.e2e_actor_gsp_feature_weight_norm.append(
            float(diag.get('actor_gsp_feature_weight_norm', 0))
        )
        self.e2e_actor_obs_weight_norm_mean.append(
            float(diag.get('actor_obs_weight_norm_mean', 0))
        )
        self.e2e_actor_gsp_weight_ratio.append(
            float(diag.get('actor_gsp_weight_ratio', 0))
        )
        self.e2e_gsp_feature_std_prenorm.append(
            float(diag.get('gsp_feature_std_prenorm', 0))
        )
        self.e2e_gsp_feature_std_postnorm.append(
            float(diag.get('gsp_feature_std_postnorm', 0))
        )

    def record_gsp_loss(self, loss_value: float) -> None:
        """Record one GSP prediction network training loss sample.

        Called per GSP learning step (cadence differs from per-timestep writerow).
        """
        self.gsp_loss.append(float(loss_value))

    def record_gsp_loss_step_corr(self, corr_value: float) -> None:
        """Record one per-batch Pearson correlation from the GSP MSE loss step.

        ``corr_value`` is the Pearson r between the fresh forward-pass predictions
        used to compute the MSE loss and the replay-buffer labels for that same
        batch.  Called once per GSP learn step (same cadence as record_gsp_loss).
        NaN values are silently dropped — they represent batches where one of the
        inputs had zero variance (undefined correlation); aggregation over finite
        samples is still meaningful.

        This is intentionally separate from the episode-level gsp_pred_target_corr
        attr (which measures the actor-input-path predictions over a full episode
        — a different code path with a 1-timestep lag).  Comparing the two metrics
        reveals whether the head IS learning but the actor-input measurement is
        broken, or whether the head genuinely fails to learn.
        """
        if not np.isnan(corr_value):
            self.gsp_loss_step_corr_samples.append(float(corr_value))

    def record_jepa_pred_mse(self, v: float) -> None:
        """Record one per-learn-step JEPA prediction MSE (z_pred vs z_target)."""
        self.jepa_pred_mse.append(float(v))

    def record_jepa_latent_var(self, v: float) -> None:
        """Record one per-learn-step mean per-dim variance of the online encoder z_t."""
        self.jepa_latent_var.append(float(v))

    def record_jepa_latent_rank(self, v: float) -> None:
        """Record one per-learn-step approximate effective rank of the online encoder z_t."""
        self.jepa_latent_rank.append(float(v))

    def record_candidate_targets(
        self, delta_theta, future_prox, cyl_kin, centroid_goal
    ) -> None:
        """Record one timestep's four candidate GSP targets (M4).

        Called once per timestep from Main.py when GSP_LOG_CANDIDATE_TARGETS=1,
        regardless of the active GSP_OUTPUT_KIND. All four candidates are computed
        every step so the offline M4 analysis can rank which target is most
        task-relevant without re-running the sim per target.

        ``delta_theta``, ``future_prox``, ``centroid_goal`` are scalars;
        ``cyl_kin`` is a length-3 (Δx, Δy, Δθ) vector.
        """
        self.cand_target_delta_theta.append(float(delta_theta))
        self.cand_target_future_prox.append(float(future_prox))
        self.cand_target_cyl_kin.append(
            np.asarray(cyl_kin, dtype=np.float32).ravel().tolist()
        )
        self.cand_target_centroid_goal.append(float(centroid_goal))

    def record_contact_state(self, terminated, contact_step, contact_count,
                             store_dropped=False) -> None:
        """Record the OBSTACLE-CONTACT rule's per-episode outcome.

        Called once per episode from Main.py, before write_episode, ONLY when
        the rule is engaged (terminate or penalty != 0) — the default-off h5
        stays byte-identical. Persisted as episode-group attrs alongside
        ``success`` (same pattern):

          contact_terminated  bool — episode was LOGICALLY terminated by a
              contact. Verdict readouts must treat these episodes as
              failures regardless of the ``success`` attr: ``success`` stays
              the PHYSICAL outcome, and a zombie-phase goal-reach after the
              logical termination is invisible to the learner.
          contact_step        int — timestep of the first contact event
              (-1 = no contact this episode). Under terminate mode this is
              the logical episode length.
          contact_count       int — number of contact steps this episode
              (readout for the contact-rate-per-episode metric; > 1 only in
              penalty-only mode, where the penalty re-applies per step).
          contact_store_dropped  bool — the penalty-bearing done=True contact
              transition was NOT stored in any replay buffer (either the
              legacy time_steps<=2 store guard, or a terminating contact
              within K steps of the physical episode end whose E2E FIFO
              entry never matured before reset_gsp_label_buffer). Both edges
              are also logged at INFO ("OBSTACLE_CONTACT store dropped:").
              The episode counted as terminated but the learner never saw
              the grounded terminal — kill-criteria/verdict denominators
              must subtract these episodes.
        """
        self.contact_state = {
            "contact_terminated": bool(terminated),
            "contact_step": int(contact_step),
            "contact_count": int(contact_count),
            "contact_store_dropped": bool(store_dropped),
        }

    def record_goal_state(self, terminal, goal_step, store_dropped=False) -> None:
        """Record the GOAL-ENTRY bonus rule's per-episode outcome.

        Called once per episode from Main.py, before write_episode, ONLY when
        the rule is engaged (GOAL_BONUS != 0) — the default-off h5 stays
        byte-identical. Persisted as episode-group attrs alongside
        ``success`` (same pattern as the contact attrs):

          goal_terminal   bool — the payload entered GOAL_TERMINAL_DIST and
              the episode was LOGICALLY terminated with the bonus booked.
              ``success`` stays the PHYSICAL outcome (normally True a few
              zombie steps later; a stalled-in-the-annulus timeout shows
              goal_terminal=True, success=False).
          goal_step       int — timestep of the goal-entry event (-1 = no
              entry this episode). Under the rule this is the logical
              episode length.
          goal_store_dropped  bool — the bonus-bearing done=True transition
              was NOT stored in any replay buffer (the legacy time_steps<=2
              store guard, or a goal entry within K steps of the physical
              episode end whose E2E FIFO entry never matured before
              reset_gsp_label_buffer). Both edges are also logged at INFO
              ("GOAL_BONUS store dropped:"). Screen denominators (the
              BONUS-VISIBILITY gate) must subtract these episodes.
        """
        self.goal_state = {
            "goal_terminal": bool(terminal),
            "goal_step": int(goal_step),
            "goal_store_dropped": bool(store_dropped),
        }

    def record_stored_transition(self, label, input_vec, action=None) -> None:
        """Record one (label, input) pair at the moment it's stored in the GSP
        replay buffer. Per Phase 1 sample-quality spec — gives us label/input
        distribution summaries without having to reach into the external gsp_rl
        replay buffer.

        ``label`` is typically a scalar (delta_theta, future_prox, time_to_goal);
        vector labels (e.g. cyl_kinematics_*) are reduced to their mean as a
        proxy — the full vector-label distribution is out of scope for v4.
        ``input_vec`` is the per-robot GSP head input that produced this label.
        """
        try:
            self.stored_gsp_labels.append(float(label))
        except (TypeError, ValueError):
            arr = np.asarray(label, dtype=np.float32).ravel()
            if arr.size > 0:
                self.stored_gsp_labels.append(float(np.mean(arr)))
        try:
            self.stored_gsp_inputs.append(
                np.asarray(input_vec, dtype=np.float32).ravel()
            )
        except (TypeError, ValueError):
            pass
        if action is not None:
            try:
                self.stored_gsp_actions.append(int(action))
            except (TypeError, ValueError):
                pass

    def record_actcond_pred_matrix(self, pred_matrix) -> None:
        """[ACTCOND] Record one timestep's per-robot (N, K) forecast matrix.

        Called from the Main.py PREDICT site (basis t, same basis as gsp_obs)
        with the matrix AS STASHED — post row-ablation, the exact matrix the
        next act site scores. Follows the gsp_stored_actions additive
        pattern: the actcond_pred_matrix dataset (T, R, N, K) is written only
        on episodes where this was called (engaged runs); absent otherwise —
        byte-identical off-path.

        Rationale (review FIX 4): in actcond cells the per-step gsp_pred
        column (gsp_heading, written at the act site) carries the row chosen
        at time t from the basis t-1 matrix — one step offset vs baseline
        cells. Analyses needing basis-t predictions read this dataset.
        """
        self.actcond_pred_matrix.append(
            np.asarray(pred_matrix, dtype=np.float32).copy())

    def record_episode_diagnostics(self, diag: dict) -> None:
        """Record per-episode diagnostic scalars (FAU, weight norms, effective rank,
        Q-gap, pred diversity, etc.).

        Merges into the current episode's diagnostic dict; later calls with the
        same key overwrite earlier values. All keys must be prefixed with ``diag_``
        by convention — they will be persisted as HDF5 attrs on the episode group
        when ``write_episode`` is called. ``_reset`` clears the dict between
        episodes so diagnostics never leak across episodes.

        See docs/specs/2026-04-17-diagnostics-instrumentation.md for the canonical
        key list.
        """
        for k, v in diag.items():
            # Coerce to Python float for h5 attr compatibility; NaNs are allowed.
            self.episode_diagnostics[k] = float(v)

    def record_eval_batch_states(self, states) -> None:
        """Record the fixed eval-batch states used for diagnostic computations.

        Typically called once, on the episode where the eval batch is first frozen
        (e.g. episode 50 per the diagnostics spec). The states are persisted as
        a float32 dataset ``diag_eval_batch_states`` on that episode's group so
        later reanalysis can reconstruct exactly what was measured.
        """
        self.eval_batch_states = np.asarray(states, dtype=np.float32)

    def write_episode(self, episode_num: int) -> dict:
        """Write accumulated data to HDF5 and return summary dict.

        Call this instead of data_logger.write_to_file().
        Optionally notifies the ingestion worker.
        """
        group_name = f"episode_{episode_num:04d}"

        with _open_h5_writer(self.hdf5_path) as h5f:
            h5f.swmr_mode = True
            if group_name in h5f:
                del h5f[group_name]
            grp = h5f.create_group(group_name)

            # Store 2D arrays (timesteps × robots)
            twod_specs = [
                ("reward", self.reward),
                ("gsp_reward", self.gsp_reward),
                ("force_magnitude", self.force_magnitude),
                ("force_angle", self.force_angle),
                ("robot_x_pos", self.robots_x_pos),
                ("robot_y_pos", self.robots_y_pos),
                ("robot_angle", self.robot_angle),
                ("robot_failure", self.robot_failures),
                ("gsp_heading", self.gsp_heading),
            ]
            if self.gsp_target:
                twod_specs.append(("gsp_target", self.gsp_target))
            if self.gsp_squared_error:
                twod_specs.append(("gsp_squared_error", self.gsp_squared_error))
            for key, data in twod_specs:
                arr = np.array(data, dtype=np.float32)
                # Multi-dim GSP output: gsp_heading may be (T, R, K) when K>1.
                # Per plan §4 (out-of-scope for this PR): store only the FIRST dim to
                # keep the h5 dataset shape as (T, R) for backward compatibility.
                # The last-dim extraction for the Pearson metric happens above in
                # write_episode before this block (via _heading_last_dim).
                if key == "gsp_heading" and arr.ndim == 3:
                    arr = arr[:, :, 0]  # keep first dim only: (T, R)
                if arr.size > 0:
                    grp.create_dataset(key, data=arr, compression="gzip", compression_opts=4)

            # Store 3D array (timesteps × robots × gsp_input_size) for the head's
            # actual input vector. Only present when gsp_obs was passed to writerow.
            if self.gsp_obs:
                arr = np.array(self.gsp_obs, dtype=np.float32)
                if arr.size > 0:
                    grp.create_dataset("gsp_obs", data=arr, compression="gzip", compression_opts=4)

            # M4 candidate-target datasets (GSP_LOG_CANDIDATE_TARGETS). Only present
            # when record_candidate_targets was called this episode (flag on).
            # 1D (T,) for the three scalar candidates; 2D (T, 3) for cyl_kin.
            for key, data in [
                ("cand_target_delta_theta", self.cand_target_delta_theta),
                ("cand_target_future_prox", self.cand_target_future_prox),
                ("cand_target_centroid_goal", self.cand_target_centroid_goal),
                ("cand_target_cyl_kin", self.cand_target_cyl_kin),
            ]:
                if data:
                    arr = np.array(data, dtype=np.float32)
                    grp.create_dataset(key, data=arr, compression="gzip",
                                       compression_opts=4)

            # Store 1D arrays (timesteps)
            for key, data in [
                ("epsilon", self.epsilon),
                ("loss", self.loss),
                ("cyl_x_pos", self.cyl_x_pos),
                ("cyl_y_pos", self.cyl_y_pos),
                ("cyl_angle", self.cyl_angle),
                ("run_time", self.run_time),
                ("comX", self.com_X_pos),
                ("comY", self.com_Y_pos),
            ]:
                arr = np.array(data, dtype=np.float32)
                if arr.size > 0:
                    grp.create_dataset(key, data=arr, compression="gzip", compression_opts=4)

            # GSP-specific training loss — 1D but recorded at a different cadence than writerow,
            # so it lives outside the timestep-indexed 1D block above.
            if self.gsp_loss:
                gsp_loss_arr = np.array(self.gsp_loss, dtype=np.float32)
                grp.create_dataset("gsp_loss", data=gsp_loss_arr,
                                   compression="gzip", compression_opts=4)
                # Summary attrs for cheap cross-episode comparison. Finite-mask so a
                # single numerical spike doesn't poison the aggregate.
                finite_loss = gsp_loss_arr[np.isfinite(gsp_loss_arr)]
                if finite_loss.size > 0:
                    grp.attrs["gsp_loss_mean"] = float(np.mean(finite_loss))
                    grp.attrs["gsp_loss_std"] = float(np.std(finite_loss))
                    grp.attrs["gsp_loss_count"] = int(finite_loss.size)

            # E2E per-learn-step diagnostics (schema v3+).
            e2e_fields = [
                ('e2e_ddqn_loss', self.e2e_ddqn_loss),
                ('e2e_gsp_mse_loss', self.e2e_gsp_mse_loss),
                ('e2e_total_loss', self.e2e_total_loss),
                ('e2e_gsp_grad_norm', self.e2e_gsp_grad_norm),
                ('e2e_gsp_grad_norm_pre_clip', self.e2e_gsp_grad_norm_pre_clip),
                ('e2e_ddqn_grad_norm', self.e2e_ddqn_grad_norm),
                ('e2e_gsp_input_grad', self.e2e_gsp_input_grad),
                ('e2e_gsp_pred_mean', self.e2e_gsp_pred_mean),
                ('e2e_gsp_pred_std', self.e2e_gsp_pred_std),
                ('e2e_gsp_label_mean', self.e2e_gsp_label_mean),
                ('e2e_gsp_label_std', self.e2e_gsp_label_std),
                ('e2e_actor_gsp_feature_weight_norm',
                 self.e2e_actor_gsp_feature_weight_norm),
                ('e2e_actor_obs_weight_norm_mean',
                 self.e2e_actor_obs_weight_norm_mean),
                ('e2e_actor_gsp_weight_ratio', self.e2e_actor_gsp_weight_ratio),
                ('e2e_gsp_feature_std_prenorm', self.e2e_gsp_feature_std_prenorm),
                ('e2e_gsp_feature_std_postnorm', self.e2e_gsp_feature_std_postnorm),
            ]
            for key, data in e2e_fields:
                if data:
                    arr = np.array(data, dtype=np.float32)
                    grp.create_dataset(key, data=arr, compression="gzip", compression_opts=4)
            if self.e2e_gsp_grad_norm:
                grp.attrs["e2e_gsp_grad_norm_mean"] = float(np.mean(self.e2e_gsp_grad_norm))
                grp.attrs["e2e_gsp_pred_std_mean"] = float(np.mean(self.e2e_gsp_pred_std))

            # Termination as bool
            term_arr = np.array(self.termination, dtype=bool)
            if term_arr.size > 0:
                grp.create_dataset("termination", data=term_arr)

            # Episode-level static layout: obstacle and gate positions are set
            # once at episode init and don't change within the episode. The
            # accumulator stores them per-step but we only need the first row.
            # Restored 2026-05-05 (task #110) — regression from the pkl format.
            # Skip when the stat is a sentinel int 0 (no obstacles / no gate).
            for fld_name, fld in [("obstacle_stats", self.obstacle_stats),
                                  ("gate_stats", self.gate_stats)]:
                if not fld:
                    continue
                first = fld[0]
                if first is None or not hasattr(first, "__len__"):
                    continue  # int sentinel like 0 — env had no obstacles/gate
                arr = np.asarray(first, dtype=np.float32)
                if arr.size > 0:
                    grp.create_dataset(fld_name, data=arr)

            # Compute and store summary attributes
            rewards = np.array(self.reward, dtype=np.float32)
            gsp_rewards = np.array(self.gsp_reward, dtype=np.float32)
            timesteps = len(self.reward)
            success = bool(np.any(term_arr)) if term_arr.size > 0 else False

            # OBSTACLE-CONTACT caveat: on contact_terminated episodes this sums
            # the FULL physical episode INCLUDING the learner-invisible zombie
            # phase — engaged-run analysis must recompute from the per-step
            # reward dataset truncated at the contact_step attr, not read this.
            if rewards.ndim == 2:
                reward_per_robot = np.sum(rewards, axis=0).tolist()
            elif rewards.size > 0:
                reward_per_robot = [float(np.sum(rewards))]
            else:
                reward_per_robot = []

            if gsp_rewards.ndim == 2 and gsp_rewards.size > 0:
                gsp_per_robot = np.sum(gsp_rewards, axis=0).tolist()
            else:
                gsp_per_robot = []

            # Sample-quality attrs: distribution of stored (label, input) pairs this
            # episode. Captured at each store_gsp_transition call site in Main.py.
            # Necessary because the gsp_rl replay buffer is external; we cannot query
            # its composition directly. Phase 1 spec: docs/specs/2026-04-21-phase1-verification.md.
            if self.stored_gsp_labels:
                lbl = np.asarray(self.stored_gsp_labels, dtype=np.float64)
                finite = lbl[np.isfinite(lbl)]
                grp.attrs["gsp_label_count"] = int(finite.size)
                if finite.size > 0:
                    grp.attrs["gsp_label_mean"] = float(np.mean(finite))
                    grp.attrs["gsp_label_std"] = float(np.std(finite))
                    grp.attrs["gsp_label_min"] = float(np.min(finite))
                    grp.attrs["gsp_label_max"] = float(np.max(finite))
            if self.stored_gsp_inputs:
                # Stack only if all captured inputs have the same dim (they should,
                # within a single episode for a single variant). Heterogeneous shapes
                # would indicate a bug worth surfacing, so log and skip rather than coerce.
                shapes = {tuple(x.shape) for x in self.stored_gsp_inputs}
                if len(shapes) == 1:
                    X = np.stack(self.stored_gsp_inputs)  # (n_stored, input_dim)
                    per_dim_std = np.nanstd(X, axis=0)
                    finite_std = per_dim_std[np.isfinite(per_dim_std)]
                    if finite_std.size > 0:
                        grp.attrs["gsp_train_input_std"] = float(np.mean(finite_std))
                        grp.attrs["gsp_train_input_count"] = int(X.shape[0])

            # Raw per-episode GSP training triples (state, scalar label, realized
            # action) — the action-conditioned pre-check reads these to test
            # whether the label depends on a single robot's own action. Additive
            # datasets; absent on runs that never log an action (byte-identical
            # off-path). Guarded by homogeneous input shape like the stats above.
            if self.stored_gsp_inputs:
                _shapes = {tuple(x.shape) for x in self.stored_gsp_inputs}
                if len(_shapes) == 1:
                    grp.create_dataset(
                        "gsp_stored_inputs",
                        data=np.stack(self.stored_gsp_inputs).astype(np.float32),
                        compression="gzip", compression_opts=4)
            if self.stored_gsp_labels:
                grp.create_dataset(
                    "gsp_stored_labels",
                    data=np.asarray(self.stored_gsp_labels, dtype=np.float64),
                    compression="gzip", compression_opts=4)
            if self.stored_gsp_actions:
                grp.create_dataset(
                    "gsp_stored_actions",
                    data=np.asarray(self.stored_gsp_actions, dtype=np.int64),
                    compression="gzip", compression_opts=4)

            # [ACTCOND] additive (T, R, N, K) per-step forecast-matrix dataset
            # (see record_actcond_pred_matrix docstring). Conditional-additive
            # like the gsp_stored_* datasets above — no schema bump.
            if self.actcond_pred_matrix:
                grp.create_dataset(
                    "actcond_pred_matrix",
                    data=np.stack(self.actcond_pred_matrix).astype(np.float32),
                    compression="gzip", compression_opts=4)

            # Logging schema version. Bump on every change that adds/removes a field
            # or changes semantics of an existing field. Analyzer reads this attr
            # to know which metrics are computable for this run vs gaps.
            # v1 — implicit (pre-2026-04-15); treated as default in analyzer
            # v2 — 2026-04-15: explicit log_schema_version attr added
            # v3 — 2026-04-15: e2e diagnostics (11 per-learn-step metrics) added
            # v4 — 2026-04-21: sample-quality attrs (gsp_loss_mean/std/count,
            #                  gsp_label_mean/std/min/max/count, gsp_train_input_std/count)
            grp.attrs["log_schema_version"] = 4
            grp.attrs["episode_num"] = episode_num
            grp.attrs["timesteps"] = timesteps
            grp.attrs["success"] = success
            grp.attrs["reward_per_robot"] = reward_per_robot
            # reward_env_raw: per episode, the sum over steps of the mean over robots of
            # (environment reward + per-robot proximity penalty -sum(prox sensors)).
            # Excludes every learner-side term: GSP_REWARD_COEF * gsp_reward (or its
            # random-noise control), the obstacle-contact penalty and the goal-entry
            # bonus. Same formula for IC and GSP arms. The legacy `reward` dataset and
            # `reward_per_robot` attr are arm-dependent (they include those terms).
            # Written only when every step recorded env_rewards_raw (Main.py always does).
            if self.reward_env_raw:
                if len(self.reward_env_raw) != len(self.reward):
                    raise RuntimeError(
                        f"reward_env_raw recorded for {len(self.reward_env_raw)} of "
                        f"{len(self.reward)} steps")
                grp.attrs["reward_env_raw"] = float(
                    np.sum(np.mean(np.array(self.reward_env_raw, dtype=np.float64), axis=1)))
            grp.attrs["gsp_reward_per_robot"] = gsp_per_robot

            # OBSTACLE-CONTACT rule attrs — present on every episode of an
            # engaged run, absent otherwise (record_contact_state docstring;
            # conditional-additive like the M4 cand_target_* datasets, so no
            # schema bump). NOTE: ``success`` above stays the PHYSICAL
            # outcome; when contact_terminated is True the episode is a
            # failure for every verdict readout.
            if self.contact_state is not None:
                for _ck, _cv in self.contact_state.items():
                    grp.attrs[_ck] = _cv

            # GOAL-ENTRY bonus rule attrs — same conditional-additive
            # pattern as the contact attrs above (present on every episode
            # of an engaged run, absent otherwise; no schema bump).
            if self.goal_state is not None:
                for _gk, _gv in self.goal_state.items():
                    grp.attrs[_gk] = _gv

            # Per-episode diagnostic attrs (FAU / weight norms / effective rank /
            # Q-gap / pred diversity). Only written on episodes where
            # record_episode_diagnostics was called since the last _reset.
            for k, v in self.episode_diagnostics.items():
                grp.attrs[k] = float(v)

            # Fixed eval-batch states (typically only on the episode that first
            # freezes the batch — ep 50 by default per the diagnostics spec).
            if self.eval_batch_states is not None:
                grp.create_dataset(
                    "diag_eval_batch_states",
                    data=self.eval_batch_states,
                    compression="gzip",
                    compression_opts=4,
                )

            # Information-collapse summary attrs. Computed only when both prediction
            # (gsp_heading) and target (gsp_target) are present. The caller contract is
            # that gsp_target must be passed on every writerow call within an episode once
            # it's been passed on any — i.e. it tracks gsp_heading 1:1. Enforce here rather
            # than silently zipping misaligned buffers. Use NaN-aware aggregation so a
            # single physics glitch (prediction -> NaN) does not poison the summary.
            # Undefined correlations (zero-variance in predictions or targets) are written
            # as NaN so downstream analysis can distinguish "undefined" from "measured zero".
            if self.gsp_target and self.gsp_heading:
                if len(self.gsp_target) != len(self.gsp_heading):
                    raise ValueError(
                        f"gsp_target buffer length {len(self.gsp_target)} does not match "
                        f"gsp_heading buffer length {len(self.gsp_heading)}; gsp_target must "
                        "be passed on every writerow call within an episode once it's been "
                        "passed on any call."
                    )
                # Multi-dim GSP output: extract the LAST dim of gsp_heading for the
                # Δθ correlation metric. Convention: for cyl_kinematics_3d/goal_4d
                # the last dim is the cylinder Δθ component (matching env.py's convention).
                # For legacy 1d shapes (T,) or (T,R) with K=1, [-1] on the inner axis
                # is identical to the sole element — so 1d behavior is preserved exactly.
                # gsp_heading is a list of per-timestep values; each entry may be:
                #   - a scalar (legacy 1d flat)
                #   - a list/array of per-robot scalars (legacy, shape R)
                #   - a list/array of per-robot K-dim vectors (multi-dim, shape R×K)
                # We build a flat array of the last-dim of each robot's prediction across
                # all timesteps, then correlate against the ravelled target.
                _heading_last_dim = []
                for _step_entry in self.gsp_heading:
                    _entry_arr = np.asarray(_step_entry, dtype=np.float64)
                    if _entry_arr.ndim == 0:
                        # Scalar — single value
                        _heading_last_dim.append(float(_entry_arr))
                    elif _entry_arr.ndim == 1:
                        # Either (R,) scalars or (K,) dims for 1 robot
                        # Treat as per-robot scalars; take each element as-is
                        # (for K>1 single-robot case this picks [-1] per step, correct)
                        _heading_last_dim.extend(_entry_arr.ravel().tolist())
                    else:
                        # (R, K) — take last dim per robot
                        _heading_last_dim.extend(_entry_arr[:, -1].ravel().tolist())
                pred_arr = np.array(_heading_last_dim, dtype=np.float64)
                target_arr = np.array(self.gsp_target, dtype=np.float64).ravel()
                if pred_arr.size > 0:
                    pred_std = float(np.nanstd(pred_arr))
                    target_std = float(np.nanstd(target_arr))
                    # Tolerance guard: np.nanstd of a constant returns ~1e-18 due to
                    # sum-of-squares fuzz, which passes a strict `> 0` check and lets
                    # corrcoef return a garbage value. The observables here are radians
                    # clipped to [-1, 1], so 1e-12 is well below any physical variation.
                    STD_TOL = 1e-12
                    grp.attrs["gsp_output_std"] = pred_std
                    _shift = self._pred_target_shift
                    if _shift is not None:
                        _n_steps = len(self.gsp_target)
                        pred_pair = pred_arr.reshape(_n_steps, -1)[:max(_n_steps - _shift, 0)].ravel()
                        target_pair = target_arr.reshape(_n_steps, -1)[_shift:].ravel()
                        if pred_pair.size > 1 and pred_std > STD_TOL and target_std > STD_TOL:
                            mask = np.isfinite(pred_pair) & np.isfinite(target_pair)
                            if mask.sum() > 1:
                                corr = float(np.corrcoef(pred_pair[mask], target_pair[mask])[0, 1])
                            else:
                                corr = float("nan")
                        else:
                            corr = float("nan")
                        # Phase 5 metric cleanup (2026-04-29): the existing name
                        # `gsp_pred_target_corr` is misleading because pred=future_prox
                        # (head's training target at horizon=5) but target=delta_theta
                        # (cylinder's per-step heading change from calculate_gsp_reward).
                        # These are different physical quantities, so the correlation
                        # was apples-vs-oranges. The new name `production_pred_vs_deltatheta_corr`
                        # describes what's actually computed. Both names are written
                        # during a one-batch migration window; the deprecated alias
                        # will be removed in a follow-up PR after H-phase5-1 lands.
                        # See docs/superpowers/plans/2026-04-29-metric-cleanup.md.
                        grp.attrs["production_pred_vs_deltatheta_corr"] = corr
                        grp.attrs["gsp_pred_target_corr"] = corr  # DEPRECATED — see above

            # Phase 4 loss-step correlation diagnostic attrs.
            # gsp_loss_step_corr_mean: mean Pearson r between fresh forward-pass preds
            #   and replay-buffer labels, averaged over all GSP learn steps this episode.
            # gsp_loss_step_corr_std / _min / _max: spread and range across batches.
            # Written only when at least one valid (non-NaN) batch correlation was
            # recorded.  Non-GSP runs, test runs, and warm-up episodes where the replay
            # buffer is not yet full produce no attrs, preserving backward compatibility.
            if self.gsp_loss_step_corr_samples:
                _corr_arr = np.array(self.gsp_loss_step_corr_samples, dtype=np.float64)
                grp.attrs["gsp_loss_step_corr_mean"] = float(np.nanmean(_corr_arr))
                grp.attrs["gsp_loss_step_corr_std"] = float(np.nanstd(_corr_arr))
                grp.attrs["gsp_loss_step_corr_min"] = float(np.nanmin(_corr_arr))
                grp.attrs["gsp_loss_step_corr_max"] = float(np.nanmax(_corr_arr))
                grp.attrs["gsp_loss_step_corr_n_batches"] = int(len(_corr_arr))

            # JEPA latent-space diagnostic attrs.
            # Written as episode-group attrs when at least one learn step fired.
            if self.jepa_pred_mse:
                grp.attrs["jepa_pred_mse_mean"] = float(np.mean(self.jepa_pred_mse))
            if self.jepa_latent_var:
                grp.attrs["jepa_latent_var_mean"] = float(np.mean(self.jepa_latent_var))
            if self.jepa_latent_rank:
                grp.attrs["jepa_latent_rank_mean"] = float(np.mean(self.jepa_latent_rank))

        # Reset for next episode
        summary = {
            "episode_num": episode_num,
            "timesteps": timesteps,
            "success": success,
            "reward_per_robot": reward_per_robot,
            "gsp_reward_per_robot": gsp_per_robot,
        }
        self._reset()

        # Live telemetry: record this executed episode in the node ledger.
        # Fail-safe by construction (record_episode never raises); guarded again
        # here so a missing module can never affect training.
        if episode_counter is not None and self._count_episodes:
            episode_counter.record_episode(self.hdf5_path, episode_num)

        return summary
