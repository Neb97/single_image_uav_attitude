import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def format_subplot(ax, df, series_col, title_base, y_label, x_label=None):
    """Helper function to format measurement and attitude subplots consistently."""
    series = df[series_col]
    mean_val = series.mean()
    ax.plot(df['t'], series, color='tab:blue', linewidth=1.5, alpha=0.9)
    ax.set_title(f"{title_base}\n(Mean: {mean_val:.2f})")
    ax.set_ylabel(y_label)
    if x_label:
        ax.set_xlabel(x_label)
    ax.grid(True, linestyle='--', alpha=0.7)


def main():
    """
    Simulates spherical Total Station measurements (Hz, V, Slope Distance)
    from the Leica MS60 to the prism. Generates both ideal data and data with
    added Gaussian noise based on manufacturer specifications.
    """
    os.makedirs('data', exist_ok=True)
    os.makedirs('plots', exist_ok=True)

    df_targets = pd.read_csv('data/targets_global_trajectory.csv')
    STATION_Y, STATION_X, STATION_Z = 319.1614, 642.5654, 222.4327

    dY = df_targets['Prism_Y'] - STATION_Y
    dX = df_targets['Prism_X'] - STATION_X
    dZ = df_targets['Prism_Z'] - STATION_Z

    distance_m = np.sqrt(dY ** 2 + dX ** 2 + dZ ** 2)
    hz_rad = np.arctan2(dY, dX)
    hz_deg = np.mod(np.degrees(hz_rad), 360.0)
    hz_gon = hz_deg * (400.0 / 360.0)

    v_rad = np.arccos(dZ / distance_m)
    v_deg = np.degrees(v_rad)
    v_gon = v_deg * (400.0 / 360.0)

    df_ms60 = pd.DataFrame({
        't': df_targets['t'], 'Hz_deg': hz_deg, 'V_deg': v_deg,
        'Hz_gon': hz_gon, 'V_gon': v_gon, 'Distance_m': distance_m
    })

    output_file = 'data/simulated_ms60_measurements.csv'
    df_ms60.to_csv(output_file, index=False)
    print(f"Ideal measurements successfully calculated and saved in '{output_file}'!")

    # Add artificial noise
    sigma_distance_m = 0.001 + (1.5e-6 * distance_m)
    distance_m_noise = distance_m + np.random.normal(0, sigma_distance_m)

    sigma_angle_gon = 0.0003
    hz_gon_noise = np.mod(hz_gon + np.random.normal(0, sigma_angle_gon, len(hz_gon)), 400.0)
    v_gon_noise = v_gon + np.random.normal(0, sigma_angle_gon, len(v_gon))

    df_ms60_noise = pd.DataFrame({
        't': df_targets['t'],
        'Hz_deg': hz_gon_noise * (360.0 / 400.0), 'V_deg': v_gon_noise * (360.0 / 400.0),
        'Hz_gon': hz_gon_noise, 'V_gon': v_gon_noise, 'Distance_m': distance_m_noise
    })

    output_file_noise = 'data/simulated_ms60_measurements_noise.csv'
    df_ms60_noise.to_csv(output_file_noise, index=False)
    print(f"Noisy measurements successfully calculated and saved in '{output_file_noise}'!")

    # Plotting
    traj_columns = ['t', 'X', 'Y', 'Z', 'Roll', 'Pitch', 'Yaw']
    df_traj = pd.read_csv('data/platform_trajectory.csv', sep=r'\s+', names=traj_columns)
    df_plot = pd.merge(df_ms60, df_traj, on='t', how='inner')

    fig, axs = plt.subplots(3, 2, figsize=(15, 12), sharex=True)

    format_subplot(axs[0, 0], df_plot, 'Hz_gon', 'Horizontal Direction', 'Hz [Gon]')
    format_subplot(axs[1, 0], df_plot, 'V_gon', 'Zenith Distance', 'V [Gon]')
    format_subplot(axs[2, 0], df_plot, 'Distance_m', 'Slope Distance', 'Dist [m]', x_label='Time (t)')

    format_subplot(axs[0, 1], df_plot, 'Roll', 'UAV Attitude: Roll', 'Roll [°]')
    format_subplot(axs[1, 1], df_plot, 'Pitch', 'UAV Attitude: Pitch', 'Pitch [°]')
    format_subplot(axs[2, 1], df_plot, 'Yaw', 'UAV Attitude: Yaw', 'Yaw [°]', x_label='Time (t)')

    fig.suptitle('Simulated RTS Measurements and UAV Attitude Over Time', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(top=0.90)

    plot_path = 'plots/04_ms60_measurements_time_series.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Measurement plot successfully saved at '{plot_path}'!")


if __name__ == "__main__":
    main()