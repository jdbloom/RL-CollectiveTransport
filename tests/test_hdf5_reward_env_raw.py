import h5py
import pytest

from src.hdf5_logger import HDF5Logger


def _row(logger, env_raw):
    logger.writerow(
        rewards=[1.0, 3.0], epsilons=0.5, terminations=False, losses=0.0,
        force_magnitudes=[0.0] * 2, force_angles=[0.0] * 2,
        average_force_vectors=[0.0, 0.0], cyl_x_poses=0.0, cyl_y_poses=0.0,
        cyl_angles=0.0, gate_stats=0, obstacle_stats=0, gsp_rewards=[0.0] * 2,
        gsp_headings=[0.0] * 2, run_times=0.0, robots_x_poses=[0.0] * 2,
        robots_y_poses=[0.0] * 2, robot_angles=[0.0] * 2, robot_failure=[False] * 2,
        env_rewards_raw=env_raw)


def test_reward_env_raw_is_sum_over_steps_of_robot_mean(tmp_path):
    path = str(tmp_path / "e.h5")
    logger = HDF5Logger(path, count_episodes=False)
    _row(logger, [1.0, 3.0])
    _row(logger, [-2.0, 0.0])
    logger.write_episode(0)
    with h5py.File(path) as f:
        assert f["episode_0000"].attrs["reward_env_raw"] == pytest.approx(1.0)


def test_partial_recording_fails_loud(tmp_path):
    logger = HDF5Logger(str(tmp_path / "e.h5"), count_episodes=False)
    _row(logger, [1.0, 3.0])
    _row(logger, None)
    with pytest.raises(RuntimeError, match="reward_env_raw"):
        logger.write_episode(0)
