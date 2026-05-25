import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.spatial.transform import Rotation as R
from scipy.signal import find_peaks


def calculate_curvature(df_traj):
    """
    Calculates the trajectory curvature based on velocity and acceleration derivatives
    to identify sharp corners in the UAV flight path.
    """
    dt = np.gradient(df_traj['t'])
    dx = np.gradient(df_traj['X']) / dt
    dy = np.gradient(df_traj['Y']) / dt

    ddx = np.gradient(dx) / dt
    ddy = np.gradient(dy) / dt

    curvature = np.abs(dx * ddy - dy * ddx) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-8)
    return curvature


def main():
    """
    Reads trajectory data, identifies flight path corners, and computes the global
    coordinates for the prism and an asymmetrical arrangement of 10 targets
    designed to prevent prism occlusion. Generates 2D and time-series plots.
    """
    os.makedirs('data', exist_ok=True)
    os.makedirs('plots', exist_ok=True)

    columns = ['t', 'X', 'Y', 'Z', 'Roll', 'Pitch', 'Yaw']
    df_traj = pd.read_csv(r'data/platform_trajectory.csv', sep=r'\s+', names=columns)

    # Calculate and extract corners
    curvature = calculate_curvature(df_traj)
    peaks, _ = find_peaks(curvature, prominence=0.132, distance=50)
    df_corners = df_traj.iloc[peaks].copy()
    df_corners['curvature'] = curvature[peaks]
    df_corners.to_csv('data/trajectory_corners.csv', index=False)
    print(f"Exported {len(peaks)} corner points to data/trajectory_corners.csv")

    # Plot 1: Drone trajectory incl. Leica MS60
    STATION_COORDS = np.array([319.1614, 642.5654, 222.4327])

    plt.figure(figsize=(10, 8))
    plt.plot(df_traj['Y'], df_traj['X'], label='Drone Trajectory', color='blue', linewidth=1.5)
    plt.scatter(df_corners['Y'], df_corners['X'], color='orange', marker='X', s=80, label='Corners', zorder=6)
    plt.scatter(df_traj['Y'].iloc[0], df_traj['X'].iloc[0], color='green', marker='o', s=100, label='Start', zorder=5)
    plt.scatter(df_traj['Y'].iloc[-1], df_traj['X'].iloc[-1], color='red', marker='x', s=100, label='End', zorder=5)
    plt.scatter(STATION_COORDS[0], STATION_COORDS[1], color='orange', marker='^', s=150, label='Leica MS60',
                edgecolors='black', zorder=6)

    plt.title('2D Drone Trajectory (Geodetic System: Y-X Plane)')
    plt.xlabel('Y-Coordinate (East)')
    plt.ylabel('X-Coordinate (North)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.axis('equal')
    plt.savefig('plots/01_drone_trajectory_2d.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Calculate global coordinates for prism & targets
    PRISM_BCS = np.array([0.0, 0.0, -0.3])
    TARGETS_BCS = {
        'T1': np.array([0.8, -0.2, -0.5]), 'T2': np.array([-0.5, 0.9, -1.2]),
        'T3': np.array([0.3, 0.4, 0.8]), 'T4': np.array([-1.0, -0.7, -0.1]),
        'T5': np.array([0.1, -1.2, -0.8]), 'T6': np.array([1.1, 0.6, -1.0]),
        'T7': np.array([-0.8, 0.1, 0.6]), 'T8': np.array([0.4, -0.9, 0.3]),
        'T9': np.array([-0.2, -0.3, -1.6]), 'T10': np.array([1.3, -0.1, 0.1])
    }

    rots = R.from_euler('ZYX', df_traj[['Yaw', 'Pitch', 'Roll']].values, degrees=True)
    translations = df_traj[['X', 'Y', 'Z']].values

    prism_global = translations + rots.apply(PRISM_BCS)
    targets_global = {tid: translations + rots.apply(pos) for tid, pos in TARGETS_BCS.items()}

    out_data = {'t': df_traj['t'], 'Prism_X': prism_global[:, 0], 'Prism_Y': prism_global[:, 1],
                'Prism_Z': prism_global[:, 2]}
    for tid in TARGETS_BCS.keys():
        out_data[f'{tid}_X'] = targets_global[tid][:, 0]
        out_data[f'{tid}_Y'] = targets_global[tid][:, 1]
        out_data[f'{tid}_Z'] = targets_global[tid][:, 2]

    df_out = pd.DataFrame(out_data)
    df_out.to_csv('data/targets_global_trajectory.csv', index=False)
    print("Data for prism and 10 asymmetrical targets saved in 'data/targets_global_trajectory.csv'.")

    # Plot 2: Targets trajectory
    plt.figure(figsize=(10, 8))
    for tid in TARGETS_BCS.keys():
        plt.plot(df_out[f'{tid}_Y'], df_out[f'{tid}_X'], label=f'Target {tid}', linewidth=1)

    plt.title('2D Trajectory of 10 Asymmetrical Targets (Y-X Plane)')
    plt.xlabel('Y-Coordinate (East)')
    plt.ylabel('X-Coordinate (North)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.axis('equal')
    plt.savefig('plots/02_targets_2d_plot.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 3: Time series
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axs[0].plot(df_traj['t'], df_traj['X'], color='tab:red')
    axs[0].set_ylabel('X-Coord. (North) [m]')
    axs[0].set_title('Trajectory Coordinates Over Time')
    axs[0].grid(True, linestyle='--', alpha=0.7)

    axs[1].plot(df_traj['t'], df_traj['Y'], color='tab:green')
    axs[1].set_ylabel('Y-Coord. (East) [m]')
    axs[1].grid(True, linestyle='--', alpha=0.7)

    axs[2].plot(df_traj['t'], df_traj['Z'], color='tab:blue')
    axs[2].set_ylabel('Z-Coord. (Up) [m]')
    axs[2].set_xlabel('Time (t)')
    axs[2].grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig('plots/03_trajectory_time_series.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("All plots successfully saved in 'plots/'!")


if __name__ == "__main__":
    main()