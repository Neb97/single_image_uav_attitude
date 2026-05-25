import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

STATION_Y, STATION_X, STATION_Z = 319.1614, 642.5654, 222.4327


def wrap_gon(angle):
    """Wraps gon angles into the [-200, 200] range."""
    return (angle + 200) % 400 - 200


def cartesian_to_spherical(Y, X, Z, S_Y, S_X, S_Z):
    """Converts Cartesian coordinates to spherical coordinates (Hz, V) in gons."""
    dY, dX, dZ = Y - S_Y, X - S_X, Z - S_Z
    dist_3d = np.sqrt(dY ** 2 + dX ** 2 + dZ ** 2)
    hz_rad = np.arctan2(dY, dX)
    v_rad = np.arccos(dZ / dist_3d)
    return hz_rad * 200 / np.pi, v_rad * 200 / np.pi


def main():
    """
    Computes local affine transformation parameters via least squares adjustment.
    Links the 2D image coordinates from the tachymeter's camera to angular
    measurements. Conducts a statistical correlation analysis of the parameters.
    """
    os.makedirs('data', exist_ok=True)
    os.makedirs('plots', exist_ok=True)

    df_targets = pd.read_csv('data/targets_global_trajectory.csv')
    df_img_px = pd.read_csv('data/simulated_image_coordinates_px.csv')

    results = []
    print(f"Calculating affine transformation for {len(df_targets)} images...")

    for i in range(len(df_targets)):
        row_t = df_targets.iloc[i]
        row_img = df_img_px.iloc[i]

        hz_p, v_p = cartesian_to_spherical(
            row_t['Prism_Y'], row_t['Prism_X'], row_t['Prism_Z'],
            STATION_Y, STATION_X, STATION_Z
        )

        A, b_hz, b_v = [], [], []

        for tid in [f'T{i}' for i in range(1, 11)]:
            hz_t, v_t = cartesian_to_spherical(
                row_t[f'{tid}_Y'], row_t[f'{tid}_X'], row_t[f'{tid}_Z'],
                STATION_Y, STATION_X, STATION_Z
            )

            A.append([row_img[f'{tid}_x'], row_img[f'{tid}_y'], 1.0])
            b_hz.append(wrap_gon(hz_t - hz_p))
            b_v.append(v_t - v_p)

        A, b_hz, b_v = np.array(A), np.array(b_hz), np.array(b_v)
        h_params, _, _, _ = np.linalg.lstsq(A, b_hz, rcond=None)
        v_params, _, _, _ = np.linalg.lstsq(A, b_v, rcond=None)

        results.append({
            't': row_t['t'],
            'h1': h_params[0], 'h2': h_params[1], 'h3': h_params[2],
            'v1': v_params[0], 'v2': v_params[1], 'v3': v_params[2]
        })

    df_res = pd.DataFrame(results)
    df_res.to_csv('data/affine_parameters_over_time.csv', index=False)

    print("Creating centered plot...")
    means = df_res[['h1', 'h2', 'h3', 'v1', 'v2', 'v3']].mean()
    for col in ['h1', 'h2', 'h3', 'v1', 'v2', 'v3']:
        df_res[col + '_centered'] = df_res[col] - means[col]

    fig, axs = plt.subplots(3, 2, figsize=(15, 12), sharex=True, sharey=True)

    def format_subplot(ax, col_name, title_base):
        ax.plot(df_res['t'], df_res[col_name + '_centered'], color='tab:blue')
        ax.set_title(f"{title_base}\n(Mean: {means[col_name]:.8f})")
        ax.grid(True, linestyle='--', alpha=0.7)

    format_subplot(axs[0, 0], 'h1', 'h1 (Influence of x-px on Hz)')
    axs[0, 0].set_ylabel('Deviation [Gon / px]')
    format_subplot(axs[1, 0], 'h2', 'h2 (Cross term: y-px on Hz)')
    axs[1, 0].set_ylabel('Deviation [Gon / px]')
    format_subplot(axs[2, 0], 'h3', 'h3 (Hz Offset)')
    axs[2, 0].set_ylabel('Deviation [Gon]')
    axs[2, 0].set_xlabel('Time (t)')

    format_subplot(axs[0, 1], 'v1', 'v1 (Cross term: x-px on V)')
    format_subplot(axs[1, 1], 'v2', 'v2 (Influence of y-px on V)')
    format_subplot(axs[2, 1], 'v3', 'v3 (V Offset)')
    axs[2, 1].set_xlabel('Time (t)')

    fig.suptitle('Fluctuations of Affine Parameters', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(top=0.90)

    plot_path = 'plots/04_affine_parameters_over_time.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print("\nLoading simulated RTS measurements and drone trajectory for correlation analysis...")
    df_ms60 = pd.read_csv('data/simulated_ms60_measurements.csv')
    df_traj = pd.read_csv('data/platform_trajectory.csv', sep=r'\s+',
                          names=['t', 'X', 'Y', 'Z', 'Roll', 'Pitch', 'Yaw'])
    df_merged = pd.merge(pd.merge(df_res, df_ms60, on='t', how='inner'), df_traj, on='t', how='inner')

    print("\n" + "=" * 50)
    print(" CORRELATION ANALYSIS RESULTS")
    print("=" * 50)
    print("\n--- h1 (Horizontal Scaling) ---")
    print(f"Correlation with RTS Hz:     {df_merged['h1'].corr(df_merged['Hz_deg']):>7.4f}")
    print(f"Correlation with RTS Zenith: {df_merged['h1'].corr(df_merged['V_deg']):>7.4f}")

    print("\n--- h3 (Horizontal Translation) ---")
    print(f"Correlation with RTS Zenith: {df_merged['h3'].corr(df_merged['V_deg']):>7.4f}")
    print(f"Correlation with UAV Roll:   {df_merged['h3'].corr(df_merged['Roll']):>7.4f}")
    print(f"Correlation with UAV Pitch:  {df_merged['h3'].corr(df_merged['Pitch']):>7.4f}")
    print(f"Correlation with UAV Yaw:    {df_merged['h3'].corr(df_merged['Yaw']):>7.4f}")

    print("\n--- v3 (Vertical Translation) ---")
    print(f"Correlation with RTS Zenith: {df_merged['v3'].corr(df_merged['V_deg']):>7.4f}")
    print(f"Correlation with UAV Roll:   {df_merged['v3'].corr(df_merged['Roll']):>7.4f}")
    print(f"Correlation with UAV Pitch:  {df_merged['v3'].corr(df_merged['Pitch']):>7.4f}")
    print(f"Correlation with UAV Yaw:    {df_merged['v3'].corr(df_merged['Yaw']):>7.4f}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()