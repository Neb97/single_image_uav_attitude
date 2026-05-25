import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt


def kabsch_umeyama(A, B, allow_reflection=True):
    """
    Computes the optimal rotation and translation to align two 3D point clouds.
    """
    centroid_A, centroid_B = np.mean(A, axis=0), np.mean(B, axis=0)
    H = np.dot((A - centroid_A).T, (B - centroid_B))
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)
    if not allow_reflection and np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = np.dot(Vt.T, U.T)
    return R, centroid_B - np.dot(R, centroid_A)


def define_body_frame(input_file, export_dir):
    """
    Transforms points from the Ground Truth into a local Body Frame.
    The PRISM acts as the origin. Exports the frame to CSV and plots the X-Y plane.
    """
    os.makedirs(export_dir, exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    df = pd.read_csv(input_file)

    def get_coords(id_name):
        return df[df['ID'] == id_name][['Y', 'X', 'Z']].iloc[0].values[[1, 0, 2]]

    P_prisma, P1, P3, P8 = get_coords('PRISMA'), get_coords('SPHERE1'), get_coords('SPHERE3'), get_coords('SPHERE8')

    V_18, V_13 = P8 - P1, P3 - P1
    i_RH = V_18 / np.linalg.norm(V_18)
    k_RH = np.cross(V_18, V_13) / np.linalg.norm(np.cross(V_18, V_13))
    j_RH = np.cross(k_RH, i_RH)

    R_RH = np.vstack([i_RH, j_RH, k_RH])
    P_rel = np.vstack([df['X'], df['Y'], df['Z']]) - P_prisma[:, np.newaxis]
    P_body = R_RH @ P_rel

    df_body = pd.DataFrame({'ID': df['ID'], 'Y': P_body[1], 'X': P_body[0], 'Z': P_body[2]})
    output_file = os.path.join(export_dir, 'targets_body_frame.csv')
    df_body.to_csv(output_file, index=False, float_format='%.6f')
    print(f"Body frame exported to: {output_file}")

    # Plot X-Y Plane
    plt.figure(figsize=(10, 10))
    targets = df_body[df_body['ID'] != 'PRISMA']
    plt.scatter(0, 0, color='red', marker='^', s=200, label='PRISM (Origin)')
    plt.scatter(targets['Y'], targets['X'], color='blue', marker='o', s=100, label='Targets')
    for _, row in targets.iterrows():
        plt.text(row['Y'] + 0.005, row['X'] + 0.005, row['ID'], fontsize=9)

    plt.title('Body Frame - X-Y Plane')
    plt.xlabel('Y-Axis [m]')
    plt.ylabel('X-Axis [m]')
    plt.axis('equal')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper left')
    plt.savefig("plots/00_body_frame_xy_plane.png", dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    define_body_frame("ground_truth/spheres_pos_1.txt", "export")