import pandas as pd
import numpy as np
import os
import itertools
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

# ==========================================
# 1. Configuration & Constants
# ==========================================
STATION_Y, STATION_X, STATION_Z = 319.1614, 642.5654, 222.4327
STATION_COORDS = np.array([STATION_X, STATION_Y, STATION_Z])
PRISM_BCS = np.array([0.0, 0.0, -0.3])

# Asymmetrical target arrangement in the body frame to prevent prism occlusion
TARGETS_BCS = {
    'T1': np.array([0.8, -0.2, -0.5]), 'T2': np.array([-0.5, 0.9, -1.2]),
    'T3': np.array([0.3, 0.4, 0.8]), 'T4': np.array([-1.0, -0.7, -0.1]),
    'T5': np.array([0.1, -1.2, -0.8]), 'T6': np.array([1.1, 0.6, -1.0]),
    'T7': np.array([-0.8, 0.1, 0.6]), 'T8': np.array([0.4, -0.9, 0.3]),
    'T9': np.array([-0.2, -0.3, -1.6]), 'T10': np.array([1.3, -0.1, 0.1])
}

SIGMA_HZ = 0.0003
SIGMA_V = 0.0003
SIGMA_PRISM = 0.0010
BF_OUTLIER_THRESHOLD_MM = 100.0
STEP_SIZE = 100


# ==========================================
# 2. Helper functions
# ==========================================
def get_direction_vector(hz_gon, v_zenith_gon):
    """Calculates the 3D direction vector from horizontal and zenith angles."""
    hz_rad = hz_gon * np.pi / 200.0
    v_rad = v_zenith_gon * np.pi / 200.0
    return np.array([np.sin(v_rad) * np.cos(hz_rad),
                     np.sin(v_rad) * np.sin(hz_rad),
                     np.cos(v_rad)])


def calc_3d_pos(dist, vec):
    """Calculates a 3D coordinate from the total station given a distance and direction vector."""
    return STATION_COORDS + dist * vec


def kabsch_umeyama(A, B):
    """Computes the optimal rotation matrix to align two sets of 3D points (A to B)."""
    centroid_A, centroid_B = np.mean(A, axis=0), np.mean(B, axis=0)
    H = np.dot((A - centroid_A).T, (B - centroid_B))
    U, S, Vt = np.linalg.svd(H)
    R_matrix = np.dot(Vt.T, U.T)
    if np.linalg.det(R_matrix) < 0:
        Vt[2, :] *= -1
        R_matrix = np.dot(Vt.T, U.T)
    return R_matrix


# ==========================================
# 3. Main evaluation function
# ==========================================
def evaluate_epoch(dataset_name, df_ms60, df_img, df_gt, df_model, step=1):
    """
    Performs 6-DoF pose estimation (Least Squares) for a given noise scenario.
    Extracts both target errors (mm) and the final UAV pose (X, Y, Z, Roll, Pitch, Yaw).
    """
    print(f"\nEvaluating Scenario: {dataset_name.upper()}...")
    df_merged = pd.merge(df_ms60, df_img, on='t', how='inner')
    df_merged = pd.merge(df_merged, df_gt, on='t', how='inner').iloc[::step].copy()

    num_targets = len(TARGETS_BCS)
    t_keys = [f'T{i}' for i in range(1, num_targets + 1)]

    true_prism_dists = {tid: np.linalg.norm(TARGETS_BCS[tid] - PRISM_BCS) for tid in t_keys}
    true_inter_dists = [np.linalg.norm(TARGETS_BCS[t_keys[i]] - TARGETS_BCS[t_keys[j]])
                        for i in range(num_targets) for j in range(i + 1, num_targets)]

    p_h1 = np.poly1d(df_model['h1'].iloc[:3])
    p_h3 = np.poly1d(df_model['h3'].iloc[:3])
    p_v3 = np.poly1d(df_model['v3'].iloc[:3])
    h2_const, v1_const, v2_const = df_model['h2'].iloc[2], df_model['v1'].iloc[2], df_model['v2'].iloc[2]

    target_errors, pose_data, skipped_times = [], [], []
    skipped_epochs = 0

    for _, row in df_merged.iterrows():
        V_val = row['V_deg']
        h1, h2, h3 = p_h1(V_val), h2_const, p_h3(V_val)
        v1, v2, v3 = v1_const, v2_const, p_v3(V_val)

        hz_p_gon, v_p_gon, dist_p = row['Hz_gon'], row['V_gon'], row['Distance_m']
        vec_p = get_direction_vector(hz_p_gon, v_p_gon)
        pos_p = calc_3d_pos(dist_p, vec_p)

        obs_t_hz_gon, obs_t_v_gon, roots_list, vecs_list = [], [], [], []

        for tid in t_keys:
            hz_t_gon = hz_p_gon + (h1 * row[f'{tid}_x'] + h2 * row[f'{tid}_y'] + h3)
            v_t_gon = v_p_gon + (v1 * row[f'{tid}_x'] + v2 * row[f'{tid}_y'] + v3)
            obs_t_hz_gon.append(hz_t_gon)
            obs_t_v_gon.append(v_t_gon)

            vec_t = get_direction_vector(hz_t_gon, v_t_gon)
            cos_gamma = np.clip(np.dot(vec_p, vec_t), -1.0, 1.0)
            gamma = np.arccos(cos_gamma)
            dist_pt_soll = true_prism_dists[tid]

            sin_mu = np.clip((dist_p / dist_pt_soll) * np.sin(gamma), -1.0, 1.0)
            mu_1 = np.arcsin(sin_mu)
            phi_1, phi_2 = np.pi - (gamma + mu_1), np.pi - (gamma + np.pi - mu_1)

            roots_list.append((np.sqrt(dist_p ** 2 + dist_pt_soll ** 2 - 2 * dist_p * dist_pt_soll * np.cos(phi_1)),
                               np.sqrt(dist_p ** 2 + dist_pt_soll ** 2 - 2 * dist_p * dist_pt_soll * np.cos(phi_2))))
            vecs_list.append(vec_t)

        # Brute-Force Initialization
        best_combo, min_err = None, np.inf
        for combo in itertools.product([0, 1], repeat=num_targets):
            pts = [calc_3d_pos(roots_list[i][combo[i]], vecs_list[i]) for i in range(num_targets)]
            err, idx = 0, 0
            for i in range(num_targets):
                for j in range(i + 1, num_targets):
                    err += (np.linalg.norm(pts[i] - pts[j]) - true_inter_dists[idx]) ** 2
                    idx += 1
                err += (np.linalg.norm(pts[i] - pos_p) - true_prism_dists[t_keys[i]]) ** 2
            if err < min_err: min_err, best_combo = err, combo

        pos_targets_bf = [calc_3d_pos(roots_list[i][best_combo[i]], vecs_list[i]) for i in range(num_targets)]

        # Outlier Rejection
        if BF_OUTLIER_THRESHOLD_MM is not None:
            max_bf_err_mm = max([np.linalg.norm(
                pos_targets_bf[i] - np.array([row[f'{tid}_X'], row[f'{tid}_Y'], row[f'{tid}_Z']])) * 1000.0 for i, tid
                                 in enumerate(t_keys)])
            if max_bf_err_mm > BF_OUTLIER_THRESHOLD_MM:
                skipped_epochs += 1
                skipped_times.append(row['t'])
                continue

        R_mat_init = kabsch_umeyama(np.array([TARGETS_BCS[tid] for tid in t_keys]) - PRISM_BCS,
                                    np.array(pos_targets_bf) - pos_p)

        # 6-DOF Least Squares Adjustment
        def residuals_6dof(params):
            rot = R.from_euler('xyz', params[:3]).as_matrix()
            t_shift = params[3:]
            res = [t_shift[0] / SIGMA_PRISM, t_shift[1] / SIGMA_PRISM, t_shift[2] / SIGMA_PRISM]
            curr_prism_pos = pos_p + t_shift
            for i, tid in enumerate(t_keys):
                vec_sp = curr_prism_pos + np.dot(rot, (TARGETS_BCS[tid] - PRISM_BCS)) - STATION_COORDS
                dist_3d = np.linalg.norm(vec_sp)
                hz_calc = (np.arctan2(vec_sp[1], vec_sp[0]) * 200 / np.pi) % 400
                v_calc = np.arccos(vec_sp[2] / dist_3d) * 200 / np.pi
                res.append(((obs_t_hz_gon[i] - hz_calc + 200) % 400 - 200) / SIGMA_HZ)
                res.append((obs_t_v_gon[i] - v_calc) / SIGMA_V)
            return res

        x0 = np.concatenate([R.from_matrix(R_mat_init).as_euler('xyz'), [0.0, 0.0, 0.0]])
        res_6dof = least_squares(residuals_6dof, x0, method='trf', loss='soft_l1', f_scale=1.5)

        final_rot = R.from_euler('xyz', res_6dof.x[:3]).as_matrix()
        final_prism_pos = pos_p + res_6dof.x[3:]
        final_pos_targets_6dof = [final_prism_pos + np.dot(final_rot, (TARGETS_BCS[tid] - PRISM_BCS)) for tid in t_keys]

        # Extract Pose
        pose_data.append({
            't': row['t'],
            'Prism_X': final_prism_pos[0], 'Prism_Y': final_prism_pos[1], 'Prism_Z': final_prism_pos[2],
            'Roll_deg': np.degrees(res_6dof.x[0]), 'Pitch_deg': np.degrees(res_6dof.x[1]),
            'Yaw_deg': np.degrees(res_6dof.x[2])
        })

        # Extract Target Errors
        for i, tid in enumerate(t_keys):
            gt_pos = np.array([row[f'{tid}_X'], row[f'{tid}_Y'], row[f'{tid}_Z']])
            diff_6dof = final_pos_targets_6dof[i] - gt_pos
            target_errors.append({
                't': row['t'], 'Target': tid,
                'error_bf_mm': np.linalg.norm(pos_targets_bf[i] - gt_pos) * 1000.0,
                'error_6dof_mm': np.linalg.norm(diff_6dof) * 1000.0,
                'error_xy_6dof_mm': np.linalg.norm(diff_6dof[:2]) * 1000.0,
                'error_z_6dof_mm': np.abs(diff_6dof[2]) * 1000.0
            })

    if skipped_epochs > 0:
        print(f" -> FILTER TRIGGERED: Skipped {skipped_epochs} epochs with BF error > {BF_OUTLIER_THRESHOLD_MM} mm")

    df_pose = pd.DataFrame(pose_data)
    if not df_pose.empty:
        df_pose[['Roll_deg', 'Pitch_deg', 'Yaw_deg']] = np.degrees(
            np.unwrap(np.radians(df_pose[['Roll_deg', 'Pitch_deg', 'Yaw_deg']])))

    return pd.DataFrame(target_errors), df_pose, skipped_times


def main():
    os.makedirs('results', exist_ok=True)
    df_model = pd.read_csv('models/hybrid_parameter_model.csv', index_col=0)
    df_gt = pd.read_csv('data/targets_global_trajectory.csv')

    scenarios = [
        ("ideal", pd.read_csv('data/simulated_ms60_measurements.csv'),
         pd.read_csv('data/simulated_image_coordinates_px.csv')),
        ("rts", pd.read_csv('data/simulated_ms60_measurements_noise.csv'),
         pd.read_csv('data/simulated_image_coordinates_px.csv')),
        ("img", pd.read_csv('data/simulated_ms60_measurements.csv'),
         pd.read_csv('data/simulated_image_coordinates_px_noise.csv')),
        ("combined", pd.read_csv('data/simulated_ms60_measurements_noise.csv'),
         pd.read_csv('data/simulated_image_coordinates_px_noise.csv'))
    ]

    for name, df_ms60, df_img in scenarios:
        df_err, df_pose, outliers = evaluate_epoch(name, df_ms60, df_img, df_gt, df_model, step=STEP_SIZE)
        df_err.to_csv(f'results/09_simulation_{name}_noise.csv', index=False)
        df_pose.to_csv(f'results/10_pose_{name}.csv', index=False)
        pd.DataFrame({'t_outlier': outliers}).to_csv(f'results/09_simulation_{name}_outliers.csv', index=False)
        print(f" -> Data exported for scenario: {name}")


if __name__ == "__main__":
    main()