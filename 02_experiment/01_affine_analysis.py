import pandas as pd
import numpy as np
import os
import json
import matplotlib.pyplot as plt


def calculate_measurements(station, target):
    """Computes horizontal (Hz) and vertical (V) angles in gons."""
    dY, dX, dZ = target['Y'] - station['Y'], target['X'] - station['X'], target['Z'] - station['Z']
    hz_gon = (np.arctan2(dY, dX) * 200 / np.pi) % 400
    v_gon = np.arctan2(dZ, np.sqrt(dY ** 2 + dX ** 2)) * 200 / np.pi
    return hz_gon, v_gon


def solve_affine(A, b_hz, b_v):
    """Solves the least squares system for the affine transformation."""
    if len(A) < 3: return None, None
    h_params = np.linalg.lstsq(A, b_hz, rcond=None)[0]
    v_params = np.linalg.lstsq(A, b_v, rcond=None)[0]
    return h_params, v_params


def main():
    """
    Computes both relative (calibration) and absolute affine transformation parameters.
    Exports calibration JSONs and plots the parameter stability over all positions.
    """
    os.makedirs('export', exist_ok=True)
    os.makedirs('plots', exist_ok=True)

    tachy = pd.read_csv('camera_calibration/tachy_pos.txt', skipinitialspace=True).iloc[0]
    station = {'Y': float(tachy['Y']), 'X': float(tachy['X']), 'Z': float(tachy['Z'])}
    targets_3d = pd.read_csv('camera_calibration/ref_points.txt', skipinitialspace=True)

    # 1. Calibration (Relative)
    calib_params = {}
    for cam, img_file in [('Intern', 'camera_calibration/cam_intern/ref_points_img.txt'),
                          ('Extern', 'camera_calibration/cam_extern/ref_points_img.txt')]:
        if not os.path.exists(img_file): continue
        df_img = pd.read_csv(img_file, skipinitialspace=True).rename(columns={'X': 'x', 'Y': 'y'})

        A, b_hz, b_v = [], [], []
        hz_ref, v_ref = calculate_measurements(station, targets_3d[targets_3d['ID'] == 'target_1'].iloc[0])

        for _, tgt in targets_3d.iterrows():
            img_row = df_img[df_img['ID'] == tgt['ID']]
            if img_row.empty: continue
            hz_t, v_t = calculate_measurements(station, tgt)
            d_hz_scaled = (((hz_t - hz_ref + 200) % 400 - 200)) * np.cos(v_ref * np.pi / 200)

            A.append([img_row.iloc[0]['x'], img_row.iloc[0]['y'], 1.0])
            b_hz.append(d_hz_scaled)
            b_v.append(v_t - v_ref)

        h_p, v_p = solve_affine(np.array(A), np.array(b_hz), np.array(b_v))
        if h_p is not None:
            params = list(h_p) + list(v_p)
            calib_params[cam] = {'h1': h_p[0], 'h2': h_p[1], 'h3': h_p[2], 'v1': v_p[0], 'v2': v_p[1], 'v3': v_p[2]}
            with open(f"export/calib_{cam.lower()}.json", 'w') as f:
                json.dump({'affine_parameters': params}, f, indent=4)
            print(f"Exported calibration JSON for {cam}")

    # 2. Absolute Analysis across all positions
    results = []
    for cam, folder, prefix in [('Intern', 'cam_intern', 'cam_intern_pos'), ('Extern', 'cam_extern', 'pi_cam_pos')]:
        for i in range(1, 14):
            gt_file = f"ground_truth/spheres_pos_{i}.txt"
            img_file = f"data/{folder}/{prefix}{i}.txt"
            if not (os.path.exists(gt_file) and os.path.exists(img_file)): continue

            df_gt = pd.read_csv(gt_file, skipinitialspace=True)
            df_img = pd.read_csv(img_file, skipinitialspace=True, na_values=['na']).rename(
                columns={'X': 'x', 'Y': 'y'}).dropna(subset=['x', 'y'])
            prism = df_gt[df_gt['ID'] == 'PRISMA']
            if prism.empty: continue
            hz_p, v_p = calculate_measurements(station, prism.iloc[0])

            A, b_hz, b_v = [], [], []
            for _, img_row in df_img.iterrows():
                tgt = df_gt[df_gt['ID'] == img_row['ID'].replace('target_', 'SPHERE')]
                if tgt.empty: continue
                hz_t, v_t = calculate_measurements(station, tgt.iloc[0])
                A.append([float(img_row['x']), float(img_row['y']), 1.0])
                b_hz.append((((hz_t - hz_p + 200) % 400 - 200)) * np.cos(v_p * np.pi / 200))
                b_v.append(v_t - v_p)

            h_p, v_p = solve_affine(np.array(A), np.array(b_hz), np.array(b_v))
            if h_p is not None:
                results.append(
                    {'Camera': cam, 'Position': i, 'h1': h_p[0], 'h2': h_p[1], 'h3': h_p[2], 'v1': v_p[0], 'v2': v_p[1],
                     'v3': v_p[2]})

    pd.DataFrame(results).to_csv('export/01_affine_absolute_params.csv', index=False)

    # 3. Plot
    df_res = pd.DataFrame(results)
    fig, axs = plt.subplots(3, 2, figsize=(16, 14), sharex=True, sharey='row')

    def plot_sub(ax, col, title):
        for cam, color in [('Intern', 'tab:blue'), ('Extern', 'tab:orange')]:
            df_cam = df_res[df_res['Camera'] == cam]
            ax.plot(df_cam['Position'], df_cam[col], marker='o', color=color, label=f'{cam} (Meas)')
            if cam in calib_params: ax.axhline(calib_params[cam][col], color=color, linestyle=':', lw=2,
                                               label=f'{cam} (Calib)')
        ax.set_title(title);
        ax.grid(True, alpha=0.3);
        ax.legend(fontsize=8)

    plot_sub(axs[0, 0], 'h1', 'h1 (Scale X to Hz)');
    plot_sub(axs[0, 1], 'v1', 'v1 (Cross term X to V)')
    plot_sub(axs[1, 0], 'h2', 'h2 (Cross term Y to Hz)');
    plot_sub(axs[1, 1], 'v2', 'v2 (Scale Y to V)')
    plot_sub(axs[2, 0], 'h3', 'h3 (Hz Offset)');
    plot_sub(axs[2, 1], 'v3', 'v3 (V Offset)')

    plt.tight_layout()
    plt.savefig('plots/01_affine_absolute_vs_calib.png', dpi=300)
    plt.close()


if __name__ == "__main__":
    main()