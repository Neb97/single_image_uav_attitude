import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R


def wrap_angle(angle):
    """Wraps angular errors into the [-180, 180] degree range."""
    return (angle + 180) % 360 - 180


def kabsch_reconstruct(A, B):
    """Computes the optimal rotation matrix and translation vector between two 3D point clouds."""
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    AA = A - centroid_A
    BB = B - centroid_B
    H = np.dot(AA.T, BB)
    U, S, Vt = np.linalg.svd(H)
    R_matrix = np.dot(Vt.T, U.T)
    if np.linalg.det(R_matrix) < 0:
        Vt[2, :] *= -1
        R_matrix = np.dot(Vt.T, U.T)
    return R_matrix, centroid_B - np.dot(R_matrix, centroid_A)


def main():
    """
    Generates all original experimental plots:
    1. Approximation vs 6-DoF Target Errors
    2. Separated 2D XY and 1D Z Target Errors
    3. Trajectory Comparison (X, Y, Z and Roll, Pitch, Yaw Platform Origin Errors)
    """
    os.makedirs('plots', exist_ok=True)
    df_body = pd.read_csv('export/targets_body_frame.csv')
    TARGETS_BCS = {r['ID']: np.array([r['Y'], r['X'], r['Z']]) for _, r in df_body.iterrows() if r['ID'] != 'PRISMA'}

    # Reconstruct Ground Truth Poses from Laser Tracker Data
    df_gt_all = pd.read_csv('ground_truth/all_poses_combined.csv', skipinitialspace=True)
    gt_poses = []
    for pos in range(1, 14):
        df_pos = df_gt_all[df_gt_all['Position'] == pos]
        gt_targets = {r['ID']: np.array([r['Y'], r['X'], r['Z']]) for _, r in df_pos.iterrows() if
                      r['ID'].startswith('SPHERE')}
        common = list(set(gt_targets.keys()).intersection(TARGETS_BCS.keys()))
        if len(common) < 3: continue

        R_mat, t_vec = kabsch_reconstruct(np.array([TARGETS_BCS[t] for t in common]),
                                          np.array([gt_targets[t] for t in common]))
        rpy = R.from_matrix(R_mat).as_euler('xyz', degrees=True)
        gt_poses.append({'Position': pos, 'GT_Y': t_vec[0], 'GT_X': t_vec[1], 'GT_Z': t_vec[2], 'GT_Roll': rpy[0],
                         'GT_Pitch': rpy[1], 'GT_Yaw': rpy[2]})
    df_gt = pd.DataFrame(gt_poses)

    # Generate Plots for both cameras
    for cam in ['intern', 'extern']:
        pose_file = f'export/02_poses_{cam}.csv'
        tgt_file = f'export/02_target_errors_{cam}.csv'
        if not (os.path.exists(pose_file) and os.path.exists(tgt_file)): continue

        df_tgt = pd.read_csv(tgt_file)
        unique_targets = sorted(df_tgt['Target'].unique())

        # --- PLOT 1: APPROXIMATION VS 6-DOF ---
        fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        for tid in unique_targets:
            subset = df_tgt[df_tgt['Target'] == tid]
            ax1.plot(subset['Position'], subset['error_approx_mm'], marker='o', alpha=0.7, label=tid)
            ax2.plot(subset['Position'], subset['error_lsm_mm'], marker='o', alpha=0.7, label=tid)

        ax1.set_title(f'[{cam.upper()}] Initialization')
        ax1.set_ylabel('Error [mm]')
        ax1.grid(True, linestyle='--', alpha=0.6);
        ax1.legend(bbox_to_anchor=(1.04, 1), loc="upper left");
        ax1.set_xticks(range(1, 14))

        ax2.axhline(y=10.0, color='r', linestyle='--', label='Threshold')
        ax2.set_title(f'[{cam.upper()}] 6-DoF')
        ax2.set_ylabel('Error [mm]');
        ax2.set_xlabel('Position (1-13)')
        ax2.grid(True, linestyle='--', alpha=0.6);
        ax2.legend(bbox_to_anchor=(1.04, 1), loc="upper left")

        plt.tight_layout()
        plt.savefig(f"plots/02_experiment_comparison_approx_lsm_{cam}.png", dpi=300)
        plt.close()

        # --- PLOT 2: SEPARATED XY AND Z TARGET ERRORS ---
        fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        for tid in unique_targets:
            subset = df_tgt[df_tgt['Target'] == tid]
            ax3.plot(subset['Position'], subset['error_xy_mm'], marker='o', alpha=0.7, label=tid)
            ax4.plot(subset['Position'], subset['error_z_mm'], marker='o', alpha=0.7, label=tid)

        rmse_xy = np.sqrt(np.mean(df_tgt['error_xy_mm'] ** 2))
        rmse_z = np.sqrt(np.mean(df_tgt['error_z_mm'] ** 2))

        ax3.set_title(f"[{cam.upper()}] 2D Position Error (X,Y) | RMSE: {rmse_xy:.2f} mm")
        ax3.set_ylabel('XY Error [mm]');
        ax3.grid(True, linestyle='--', alpha=0.6);
        ax3.legend(bbox_to_anchor=(1.04, 1), loc="upper left");
        ax3.set_xticks(range(1, 14))
        ax4.set_title(f"[{cam.upper()}] Height Error (Z) | RMSE: {rmse_z:.2f} mm")
        ax4.set_ylabel('Z Error [mm]');
        ax4.set_xlabel('Position (1-13)');
        ax4.grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.savefig(f"plots/02_experiment_comparison_xy_z_{cam}.png", dpi=300)
        plt.close()

        # --- PLOT 3: TRAJECTORY ORIGIN COMPARISON (Vollständig restauriert) ---
        df_merged = pd.merge(pd.read_csv(pose_file), df_gt, on='Position')

        # Calculate platform origin geometric errors
        x_err = (df_merged['Prism_X'] - df_merged['GT_X']) * 1000.0
        y_err = (df_merged['Prism_Y'] - df_merged['GT_Y']) * 1000.0
        z_err = (df_merged['Prism_Z'] - df_merged['GT_Z']) * 1000.0

        # Calculate attitude angular errors (All 3 angles wrapped!)
        roll_err = wrap_angle(df_merged['Roll'] - df_merged['GT_Roll'])
        pitch_err = wrap_angle(df_merged['Pitch'] - df_merged['GT_Pitch'])
        yaw_err = wrap_angle(df_merged['Yaw'] - df_merged['GT_Yaw'])

        fig3, axs = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

        # Subplot Position
        axs[0].plot(df_merged['Position'], x_err, marker='o', color='tab:red', alpha=0.8,
                    label=f'X (RMSE: {np.sqrt(np.mean(x_err ** 2)):.2f} mm)')
        axs[0].plot(df_merged['Position'], y_err, marker='o', color='tab:green', alpha=0.8,
                    label=f'Y (RMSE: {np.sqrt(np.mean(y_err ** 2)):.2f} mm)')
        axs[0].plot(df_merged['Position'], z_err, marker='o', color='tab:blue', alpha=0.8,
                    label=f'Z (RMSE: {np.sqrt(np.mean(z_err ** 2)):.2f} mm)')
        axs[0].set_title("Position Error (Platform Origin X, Y, Z)", fontweight='bold')
        axs[0].set_ylabel('Position Error [mm]');
        axs[0].grid(True, linestyle='--', alpha=0.7);
        axs[0].legend(loc='upper right');
        axs[0].set_xticks(range(1, 14))
        max_pos = max(np.abs(x_err).max(), np.abs(y_err).max(), np.abs(z_err).max())
        axs[0].set_ylim(-max_pos * 1.2, max_pos * 1.2 if max_pos != 0 else 1.0)

        # Subplot Attitude (Roll, Pitch, Yaw)
        axs[1].plot(df_merged['Position'], roll_err, marker='o', color='tab:purple', alpha=0.8,
                    label=f'Roll (RMSE: {np.sqrt(np.mean(roll_err ** 2)):.3f}°)')
        axs[1].plot(df_merged['Position'], pitch_err, marker='o', color='tab:orange', alpha=0.8,
                    label=f'Pitch (RMSE: {np.sqrt(np.mean(pitch_err ** 2)):.3f}°)')
        axs[1].plot(df_merged['Position'], yaw_err, marker='o', color='tab:cyan', alpha=0.8,
                    label=f'Yaw (RMSE: {np.sqrt(np.mean(yaw_err ** 2)):.3f}°)')
        axs[1].set_title("Attitude Error (Roll, Pitch, Yaw)", fontweight='bold')
        axs[1].set_ylabel('Attitude Error [deg]');
        axs[1].set_xlabel('Position (1-13)');
        axs[1].grid(True, linestyle='--', alpha=0.7);
        axs[1].legend(loc='upper right')
        max_rot = max(np.abs(roll_err).max(), np.abs(pitch_err).max(), np.abs(yaw_err).max())
        axs[1].set_ylim(-max_rot * 1.2, max_rot * 1.2 if max_rot != 0 else 0.1)

        cam_title = "Internal MS60 Camera" if cam == "intern" else "External Raspberry Pi Camera"
        fig3.suptitle(f'Trajectory Comparison: {cam_title}', fontsize=16, y=0.96)

        plt.tight_layout()
        plt.subplots_adjust(top=0.88)
        plt.savefig(f'plots/13_comparison_experiment_{cam}.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Successfully generated all original plots for {cam}")


if __name__ == "__main__":
    main()