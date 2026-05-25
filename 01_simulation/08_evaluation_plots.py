import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from matplotlib.lines import Line2D

STATION_Y, STATION_X = 319.1614, 642.5654
PRISM_BCS = np.array([0.0, 0.0, -0.3])


def wrap_angle(angle):
    """Wraps angular errors into the [-180, 180] degree range."""
    return (angle + 180) % 360 - 180


def create_ablation_plot(scenarios, error_col, title_prefix, file_name, corner_times):
    """Generates an error over time plot for multiple scenarios."""
    fig, axs = plt.subplots(4, 1, figsize=(14, 16), sharex=True)
    t_keys = [f'T{i}' for i in range(1, 11)]

    for ax, (title, df_res) in zip(axs, scenarios):
        if df_res.empty: continue
        rmse_total = np.sqrt((df_res[error_col] ** 2).mean())
        for corner_t in corner_times:
            ax.axvline(x=corner_t, color='lightgray', linestyle='-', linewidth=2, alpha=0.6, zorder=0)
        for tid in t_keys:
            subset = df_res[df_res['Target'] == tid]
            ax.plot(subset['t'], subset[error_col], marker='.', alpha=0.5, label=tid)

        ax.set_title(f"{title} | Total {title_prefix} RMSE: {rmse_total:.2f} mm", fontweight='bold')
        ax.set_ylabel('3D Error [mm]')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.set_ylim(-0.1, df_res[error_col].max() * 1.2)

        if ax == axs[0]:
            handles, labels = ax.get_legend_handles_labels()
            if corner_times:
                handles.append(Line2D([0], [0], color='lightgray', linewidth=2, linestyle='-'))
                labels.append('Corner (Curve)')
            ax.legend(handles, labels, bbox_to_anchor=(1.01, 1), loc="upper left", title="Targets")

    axs[-1].set_xlabel('Time [s]')
    fig.suptitle(f'Ablation Study: {title_prefix} Error over Time', fontsize=18, y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.savefig(f'plots/{file_name}', dpi=300, bbox_inches='tight')
    plt.close()


def plot_outliers_on_trajectory(df_gt, outlier_dict, file_name):
    """Plots the geometric location of detected outliers on the 2D drone trajectory."""
    plt.figure(figsize=(10, 8))
    plt.plot(df_gt['Prism_Y'], df_gt['Prism_X'], label='Drone Trajectory', color='blue', linewidth=1.5, zorder=1)
    plt.scatter(df_gt['Prism_Y'].iloc[0], df_gt['Prism_X'].iloc[0], color='green', marker='o', s=100, label='Start',
                zorder=2)
    plt.scatter(df_gt['Prism_Y'].iloc[-1], df_gt['Prism_X'].iloc[-1], color='red', marker='x', s=100, label='End',
                zorder=2)

    styles = {"ideal": ('cyan', 'o'), "rts": ('orange', 's'), "img": ('magenta', '^'), "combined": ('red', 'X')}
    for name, df_out in outlier_dict.items():
        if df_out.empty: continue
        times = df_out['t_outlier'].tolist()
        df_outliers = df_gt[df_gt['t'].isin(times)]
        plt.scatter(df_outliers['Prism_Y'], df_outliers['Prism_X'], color=styles[name][0], marker=styles[name][1], s=80,
                    label=f'Outliers: {name} ({len(times)})', zorder=5)

    plt.scatter(STATION_Y, STATION_X, color='orange', marker='^', s=150, label='Leica MS60', edgecolors='black',
                zorder=6)
    plt.title('Outlier Locations on Drone Trajectory (Y-X Plane)')
    plt.xlabel('Y-Coordinate (East)')
    plt.ylabel('X-Coordinate (North)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.axis('equal')
    plt.savefig(f'plots/{file_name}', dpi=300, bbox_inches='tight')
    plt.close()


def plot_pose_comparison(df_pose, df_gt, title, filename_part, corner_times):
    """Compares the computed 6DoF pose with the simulation ground truth."""
    df_merged = pd.merge_asof(df_pose, df_gt, on='t', direction='nearest', tolerance=0.1).dropna(subset=['X_gt'])
    if df_merged.empty: return

    x_err, y_err, z_err, roll_err, pitch_err, yaw_err = [], [], [], [], [], []
    for _, row in df_merged.iterrows():
        r_calc = R.from_euler('xyz', [row['Roll_deg'], row['Pitch_deg'], row['Yaw_deg']], degrees=True)
        origin_calc = np.array([row['Prism_X'], row['Prism_Y'], row['Prism_Z']]) - r_calc.apply(PRISM_BCS)
        origin_gt = np.array([row['X_gt'], row['Y_gt'], row['Z_gt']])

        diff = (origin_calc - origin_gt) * 1000.0
        x_err.append(diff[0]);
        y_err.append(diff[1]);
        z_err.append(diff[2])
        roll_err.append(wrap_angle(row['Roll_deg'] - row['Roll_gt']))
        pitch_err.append(wrap_angle(row['Pitch_deg'] - row['Pitch_gt']))
        yaw_err.append(wrap_angle(row['Yaw_deg'] - row['Yaw_gt']))

    rmse = lambda err: np.sqrt(np.mean(np.array(err) ** 2))

    fig, axs = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    for ax in axs:
        for ct in corner_times:
            ax.axvline(x=ct, color='lightgray', linestyle='-', linewidth=2, alpha=0.6, zorder=0)

    axs[0].plot(df_merged['t'], x_err, color='tab:red', alpha=0.8, label=f'X (RMSE: {rmse(x_err):.2f} mm)')
    axs[0].plot(df_merged['t'], y_err, color='tab:green', alpha=0.8, label=f'Y (RMSE: {rmse(y_err):.2f} mm)')
    axs[0].plot(df_merged['t'], z_err, color='tab:blue', alpha=0.8, label=f'Z (RMSE: {rmse(z_err):.2f} mm)')
    axs[0].set_title("Position Error (Platform Origin X, Y, Z)", fontweight='bold')
    axs[0].set_ylabel('Position Error [mm]')
    axs[0].grid(True, linestyle='--', alpha=0.7)

    axs[1].plot(df_merged['t'], roll_err, color='tab:purple', alpha=0.8, label=f'Roll (RMSE: {rmse(roll_err):.3f}°)')
    axs[1].plot(df_merged['t'], pitch_err, color='tab:orange', alpha=0.8, label=f'Pitch (RMSE: {rmse(pitch_err):.3f}°)')
    axs[1].plot(df_merged['t'], yaw_err, color='tab:cyan', alpha=0.8, label=f'Yaw (RMSE: {rmse(yaw_err):.3f}°)')
    axs[1].set_title("Attitude Error (Roll, Pitch, Yaw)", fontweight='bold')
    axs[1].set_ylabel('Attitude Error [deg]')
    axs[1].set_xlabel('Time [s]')
    axs[1].grid(True, linestyle='--', alpha=0.7)

    for ax in axs:
        handles, labels = ax.get_legend_handles_labels()
        if corner_times:
            handles.append(Line2D([0], [0], color='lightgray', linewidth=2, linestyle='-'))
            labels.append('Corner (Curve)')
        ax.legend(handles, labels, loc='upper right')

    fig.suptitle(f'Trajectory Comparison: {title}', fontsize=16, y=0.96)
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig(f'plots/11_comparison_{filename_part}.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    os.makedirs('plots', exist_ok=True)
    df_gt_targets = pd.read_csv('data/targets_global_trajectory.csv')
    df_gt_traj = pd.read_csv('data/platform_trajectory.csv', sep=r'\s+', header=None,
                             names=['t', 'X_gt', 'Y_gt', 'Z_gt', 'Roll_gt', 'Pitch_gt', 'Yaw_gt']).sort_values('t')

    corner_times = pd.read_csv('data/trajectory_corners.csv')['t'].tolist() if os.path.exists(
        'data/trajectory_corners.csv') else []

    scenarios = [
        ("ideal", "1. Ideal Conditions (Zero Noise)"),
        ("rts", "2. Total Station Noise Only"),
        ("img", "3. Image Noise Only"),
        ("combined", "4. Overall Noise (Combined Realistic)")
    ]

    # Load computed target errors
    target_data = [(title, pd.read_csv(f'results/09_simulation_{key}_noise.csv')) for key, title in scenarios]
    create_ablation_plot(target_data, 'error_bf_mm', 'Combinatorial Ambiguity Resolution (Initialization)',
                         '08_ablation_study_bf.png', corner_times)
    create_ablation_plot(target_data, 'error_6dof_mm', '6-DoF Adjustment', '08_ablation_study_6dof.png', corner_times)

    # Plot Outliers
    outlier_dict = {key: pd.read_csv(f'results/09_simulation_{key}_outliers.csv') for key, _ in scenarios}
    plot_outliers_on_trajectory(df_gt_targets, outlier_dict, '09_outliers_on_trajectory.png')

    # Pose Comparison
    for key, title in scenarios:
        df_pose = pd.read_csv(f'results/10_pose_{key}.csv').sort_values('t')
        plot_pose_comparison(df_pose, df_gt_traj, title, key, corner_times)


if __name__ == "__main__":
    main()