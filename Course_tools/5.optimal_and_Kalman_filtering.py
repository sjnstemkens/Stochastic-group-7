# To run: 
# python Course_tools/5.optimal_and_Kalman_filtering.py

import matplotlib.pyplot as plt
import numpy as np
from filterpy.common import Q_discrete_white_noise
from filterpy.kalman import KalmanFilter


def generate_alpha_windows(dt_win: float = 0.25, n_windows: int = 200) -> dict[str, np.ndarray]:
    """Generate dummy alpha power windows for eyes-closed and eyes-open conditions."""
    rng = np.random.default_rng(67)
    t = np.arange(n_windows, dtype=float) * dt_win
    return {
        "eyes_closed": 25.0 + 4.0 * np.sin(0.5 * t) + rng.normal(0.0, 5.0, size=n_windows),
        "eyes_open": 10.0 + 1.5 * np.cos(0.4 * t) + rng.normal(0.0, 2.5, size=n_windows),
    }


def run_kalman_alpha_tracker(
        alpha: np.ndarray,
        dt_win: float = 0.25,
        process_var: float | None = None,
        measure_var: float | None = None,
    ) -> np.ndarray:
    """Track underlying alpha power across successive windows using a 2-state [power, d_power/dt] filter.

    Args:
        alpha (array):
            1D array-like sequence of observed alpha-band power measurements across time windows.
        dt_win (float, default=0.25):
            Time step in seconds between successive windows.
        process_var (float, optional):
            Process noise variance controlling how quickly the underlying alpha power/slope
            can drift per step. If None, estimated automatically from the variance of first differences.
        measure_var (float, optional):
            Measurement noise variance (R) representing observation noise on alpha. If None,
            estimated automatically from the variance of first differences.

    Returns:
        np.ndarray: 1D float array of Kalman-filtered alpha power estimates with the same length as alpha.
    """
    # Ensure input is a flat 1D float array so indexing and math behave predictably.
    obs = np.asarray(alpha, dtype=float).ravel()
    obs_diff = np.diff(obs)
    obs_var = float(np.var(obs))

    # Handle edge cases where the input is empty or a single point, returning it unchanged.
    if obs.size == 0:
        return np.array([], dtype=float)
    if obs.size == 1:
        return obs.copy()

    # Estimate step-to-step variance from first differences as a baseline scale for noise
    diff_var = float(np.var(obs_diff))

    # Measurement noise variance (R): higher values trust observations less -> smoother output
    if measure_var is None:
        measure_var = max(0.6 * diff_var, 1e-6)

    # Process noise variance (Q): higher values allow power/slope to change faster -> more responsive
    if process_var is None:
        process_var = max(0.05 * diff_var, 1e-7)

    # Create a 2-state filter: State 0. alpha power, state 1 - Rate of change of alpha power
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.x = np.array([[float(obs[0])], [0.0]])                           # Initial state x
    kf.P = np.eye(2) * max(obs_var, 1.0)                                # Initial state covariance P
    kf.F = np.array([[1.0, dt_win], [0.0, 1.0]])                        # State transition matrix F
    kf.H = np.array([[1.0, 0.0]])                                       # Measurement matrix H
    kf.R = np.array([[measure_var]])                                    # Measurement noise covariance R
    kf.Q = Q_discrete_white_noise(dim=2, dt=dt_win, var=process_var)    # Discrete-time process noise covariance Q

    # Run predict + update at each window and save both predicted and filtered values
    filtered = []
    for obs_val in obs:
        kf.predict()                        # Predict where the signal should be next
        kf.update(float(obs_val))           # Update the prediction with the actual observation
        filtered.append(float(kf.x[0, 0]))  # Store the updated alpha power estimate

    return np.asarray(filtered, dtype=float)


def filter_alpha_by_conditions(
    alpha_by_condition: dict[str, np.ndarray],
    dt_win: float = 0.25,
    plot: bool = True,
    save_path: str | None = None,
) -> dict[str, np.ndarray]:
    """Run Kalman filtering for each condition, print summary stats, and optionally plot results.

    Args:
        alpha_by_condition (dict[str, np.ndarray]):
            Mapping from condition name (eyes_closed or eyes_open) to a 1D sequence of
            windowed alpha-band power observations.
        dt_win (float, default=0.25):
            Time step in seconds between consecutive windows.
        plot (bool, optional):
            Whether to generate a plot comparing observed vs. filtered alpha power.
        save_path (str, optional):
            Optional file path to save the figure. If None, shows the plot interactively.

    Returns:
        dict[str, np.ndarray]: Mapping from each condition name to its 1D array of
            Kalman-filtered alpha power estimates.
    """
    filtered_by_condition: dict[str, np.ndarray] = {}
    obs_by_condition: dict[str, np.ndarray] = {}

    print(f"{'Condition':15s} | {'Obs Mean ± Std':18s} | {'Filt Mean ± Std':18s} | {'Std Reduction':13s}")
    print("-" * 74)

    for condition, raw_series in alpha_by_condition.items():
        # Convert to a flat 1D float array and run the 2-state Kalman tracker
        obs = np.asarray(raw_series, dtype=float).ravel()
        filt = run_kalman_alpha_tracker(obs, dt_win=dt_win)
        obs_by_condition[condition] = obs
        filtered_by_condition[condition] = filt

        # Measure how much window-to-window spread (std) is smoothed out by filtering
        obs_mean, obs_std = float(np.mean(obs)), float(np.std(obs))
        filt_mean, filt_std = float(np.mean(filt)), float(np.std(filt))
        std_reduction_pct = (1.0 - filt_std / obs_std) * 100.0 if obs_std > 0 else 0.0

        print(
            f"{condition:15s} | "
            f"{obs_mean:8.3f} ± {obs_std:7.3f} | "
            f"{filt_mean:8.3f} ± {filt_std:7.3f} | "
            f"{std_reduction_pct:11.1f}%"
        )

    n_conditions = len(filtered_by_condition)
    if plot and n_conditions > 0:
        # Stack one subplot per condition vertically, sharing the time x-axis
        fig, axes = plt.subplots(n_conditions, 1, figsize=(10, 3.0 * n_conditions), sharex=True)
        if n_conditions == 1:
            axes = [axes]

        # Plot observed and filtered alpha power for each condition on its own subplot
        for ax, (condition, raw_series) in zip(axes, alpha_by_condition.items()):
            obs = np.asarray(raw_series, dtype=float).ravel()
            filt = filtered_by_condition[condition]
            t_axis = np.arange(len(obs), dtype=float) * dt_win

            ax.plot(t_axis, obs, marker="o", markersize=3, alpha=0.65, label="Observed window power")
            ax.plot(t_axis, filt, linewidth=2.0, label="Kalman filtered estimate")
            ax.set_title(f"Condition: {condition}")
            ax.set_ylabel("Alpha power")
            ax.legend(loc="upper right")

        axes[-1].set_xlabel("Time (s)")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"Saved plot to {save_path}")
        else:
            plt.show()

    return filtered_by_condition


def main() -> None:
    dt_win = 0.25
    alpha_by_condition = globals().get("alpha_by_condition")

    # If no pre-defined alpha_by_condition exists, generate dummy data for demonstration.
    if not isinstance(alpha_by_condition, dict) or len(alpha_by_condition) == 0:
        alpha_by_condition = generate_alpha_windows(dt_win=dt_win, n_windows=200)

    filtered_by_condition = filter_alpha_by_conditions(alpha_by_condition=alpha_by_condition, dt_win=dt_win)

    # Difference summary if both keys exist
    if "eyes_closed" in filtered_by_condition and "eyes_open" in filtered_by_condition:
        diff_obs = np.asarray(alpha_by_condition["eyes_closed"]) - np.asarray(alpha_by_condition["eyes_open"])
        diff_filt = filtered_by_condition["eyes_closed"] - filtered_by_condition["eyes_open"]
        print("\nEyes-closed minus eyes-open:")
        print(f"Observed   mean diff: {np.mean(diff_obs):.3f} (std {np.std(diff_obs):.3f})")
        print(f"Kalman     mean diff: {np.mean(diff_filt):.3f} (std {np.std(diff_filt):.3f})")


if __name__ == "__main__":
    main()