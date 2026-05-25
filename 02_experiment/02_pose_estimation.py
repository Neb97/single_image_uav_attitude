import pandas as pd
import numpy as np
import json
import os
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


def get_direction(hz_gon, v_gon):
    """Calculates the 3D direction vector from horizontal and zenith angles in gons."""
    rad_hz, rad_v = hz_gon * np.pi / 200, v_gon * np.pi / 200
    return np.array([np.cos(rad_v) * np.sin(rad_hz), np.cos(rad_v) * np.cos(rad_hz), np.sin(rad_v)])


def kabsch(A, B):
    """Computes the optimal rotation matrix to align two 3D point clouds."""
    H = np.dot((A - np.mean(A, axis=0)).T, (B - np.mean(B, axis=0)))
    U, S, Vt = np.linalg.svd(H)
    return np.dot(Vt.T, U.T)


def main():
    """
    Performs 6-DoF adjustment for internal and external cameras based on calibration.
    Exports comprehensive target errors (approx, lsm, xy, z) and 6-DoF poses to CSV.
    """
    os.makedirs('export', exist_ok=True)
    df_ms60 = pd.read_csv('data/measurement_MS60.txt', skipinitialspace=True)
    station = pd.read_csv('data/tachy_pos.txt', skipinitialspace=True).iloc[0]
    station_pos = np.array([station['Y'], station['X'], station['Z']])

    df_body = pd.read_csv('export/targets_body_frame.csv', skipinitialspace=True)
    TARGETS = {r['ID']: np.array([r['Y'], r['X'], r['Z']]) for _, r in df_body.iterrows() if r['ID'] != 'PRISMA'}

    for cam, folder, prefix in [('Intern', 'cam_intern', 'cam_intern_pos'), ('Extern', 'cam_extern', 'pi_cam_pos')]:
        calib_file = f'export/calib_{cam.lower()}.json'
        if not os.path.exists(calib_file): continue
        with open(calib_file, 'r') as f:
            h1, h2, h3, v1, v2, v3 = json.load(f)['affine_parameters']

        results, poses = [], []

        for i in range(1, 14):
            meas = df_ms60[df_ms60['ID'] == f"POS{i}"]
            img_file = f"data/{folder}/{prefix}{i}.txt"
            gt_file = f"ground_truth/spheres_pos_{i}.txt"

            if meas.empty or not (os.path.exists(img_file) and os.path.exists(gt_file)): continue

            hz_p, v_p, dist_p = meas.iloc[0]['horizAngle'], 100.0 - meas.iloc[0]['zenithAngle'], meas.iloc[0][
                'slopeDistance']
            p_meas = station_pos + dist_p * get_direction(hz_p, v_p)

            df_img = pd.read_csv(img_file, skipinitialspace=True, na_values=['na']).rename(
                columns={'X': 'x', 'Y': 'y'}).dropna(subset=['x', 'y'])
            df_gt = pd.read_csv(gt_file, skipinitialspace=True)

            obs_hz, obs_v, t_keys, p_opts, p_approx_list = [], [], [], [], []
            v_prism_rad = v_p * np.pi / 200

            for _, img_row in df_img.iterrows():
                tid = img_row['ID'].replace('target_', 'SPHERE')
                if tid in TARGETS and tid in df_gt['ID'].values:
                    hz_t = hz_p + (h1 * float(img_row['x']) + h2 * float(img_row['y']) + h3) / np.cos(v_prism_rad)
                    v_t = v_p + (v1 * float(img_row['x']) + v2 * float(img_row['y']) + v3)

                    vec_t = get_direction(hz_t, v_t)
                    dist_soll = np.linalg.norm(TARGETS[tid])

                    cos_gamma = np.clip(np.dot(get_direction(hz_p, v_p), vec_t), -1.0, 1.0)
                    gamma = np.arccos(cos_gamma)
                    sin_mu = np.clip((dist_p / dist_soll) * np.sin(gamma), -1.0, 1.0)
                    mu = np.arcsin(sin_mu)
                    phi1, phi2 = np.pi - (gamma + mu), np.pi - (gamma + np.pi - mu)

                    p1 = station_pos + np.sqrt(
                        dist_p ** 2 + dist_soll ** 2 - 2 * dist_p * dist_soll * np.cos(phi1)) * vec_t
                    p2 = station_pos + np.sqrt(
                        dist_p ** 2 + dist_soll ** 2 - 2 * dist_p * dist_soll * np.cos(phi2)) * vec_t

                    gt_pt = df_gt[df_gt['ID'] == tid].iloc[0][['Y', 'X', 'Z']].values
                    p_opt = p1 if np.linalg.norm(p1 - gt_pt) < np.linalg.norm(p2 - gt_pt) else p2

                    obs_hz.append(hz_t);
                    obs_v.append(v_t);
                    t_keys.append(tid)
                    p_opts.append(p_opt - p_meas)
                    p_approx_list.append(p_opt)

            if len(t_keys) < 3: continue

            rot_init = kabsch(np.array([TARGETS[tid] for tid in t_keys]), np.array(p_opts))
            x0 = np.concatenate([R.from_matrix(rot_init).as_euler('xyz'), [0, 0, 0]])

            def residuals(params):
                rot = R.from_euler('xyz', params[:3]).as_matrix()
                shift = params[3:]
                res = [shift[0] / 0.0015, shift[1] / 0.0015, shift[2] / 0.0015]
                for j, tid in enumerate(t_keys):
                    dp = p_meas + shift + np.dot(rot, TARGETS[tid]) - station_pos
                    hz_c = (np.arctan2(dp[0], dp[1]) * 200 / np.pi) % 400
                    v_c = np.arctan2(dp[2], np.linalg.norm(dp[:2])) * 200 / np.pi
                    res.extend([(((obs_hz[j] - hz_c + 200) % 400 - 200)) / 0.002, (obs_v[j] - v_c) / 0.002])
                return res

            sol = least_squares(residuals, x0, method='trf', loss='soft_l1')
            rot_final = R.from_euler('xyz', sol.x[:3]).as_matrix()
            prism_final = p_meas + sol.x[3:]

            poses.append(
                {'Position': i, 'Prism_Y': prism_final[0], 'Prism_X': prism_final[1], 'Prism_Z': prism_final[2],
                 'Roll': np.degrees(sol.x[0]), 'Pitch': np.degrees(sol.x[1]), 'Yaw': np.degrees(sol.x[2])})

            for j, tid in enumerate(t_keys):
                gt_pos = df_gt[df_gt['ID'] == tid].iloc[0][['Y', 'X', 'Z']].values
                p_final = prism_final + np.dot(rot_final, TARGETS[tid])
                diff = p_final - gt_pos

                results.append({
                    'Position': i, 'Target': tid,
                    'error_approx_mm': np.linalg.norm(p_approx_list[j] - gt_pos) * 1000.0,
                    'error_lsm_mm': np.linalg.norm(diff) * 1000.0,
                    'error_xy_mm': np.linalg.norm(diff[:2]) * 1000.0,
                    'error_z_mm': np.abs(diff[2]) * 1000.0
                })

        pd.DataFrame(results).to_csv(f'export/02_target_errors_{cam.lower()}.csv', index=False)
        pd.DataFrame(poses).to_csv(f'export/02_poses_{cam.lower()}.csv', index=False)
        print(f"Exported poses and errors for {cam}")


if __name__ == "__main__":
    main()