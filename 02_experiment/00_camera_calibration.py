import pandas as pd
import numpy as np
import os
import itertools


def calculate_angle(v1, v2):
    """Calculates the angle between two 3D vectors in radians."""
    return np.arccos(np.clip(np.dot(v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2)), -1.0, 1.0))


def main():
    """
    Computes camera scale and angular resolution using coplanar reference targets.
    Exports the detailed calibration analysis to CSV.
    """
    os.makedirs('export', exist_ok=True)
    df_3d = pd.read_csv('camera_calibration/ref_points.txt', skipinitialspace=True).set_index('ID')
    df_tachy = pd.read_csv('camera_calibration/tachy_pos.txt', skipinitialspace=True)
    tachy_coord = np.array([df_tachy['Y'].iloc[0], df_tachy['X'].iloc[0], df_tachy['Z'].iloc[0]])

    cameras = [
        {'name': 'Intern', 'file': 'camera_calibration/cam_intern/ref_points_img.txt', 'c_m': 0.231, 's_px': None},
        {'name': 'Extern', 'file': 'camera_calibration/cam_extern/ref_points_img.txt', 'c_m': None, 's_px': 1.55e-6}
    ]

    for cam in cameras:
        if not os.path.exists(cam['file']): continue
        df_2d = pd.read_csv(cam['file'], skipinitialspace=True).set_index('ID')
        valid_ids = sorted(
            [tid for tid in set(df_3d.index).intersection(df_2d.index) if tid in [f'target_{i}' for i in range(1, 6)]])

        results = []
        for id1, id2 in itertools.combinations(valid_ids, 2):
            p1_3d, p2_3d = df_3d.loc[id1, ['Y', 'X', 'Z']].values, df_3d.loc[id2, ['Y', 'X', 'Z']].values
            dist_real = np.linalg.norm(p2_3d - p1_3d)
            angle_rad = calculate_angle(p1_3d - tachy_coord, p2_3d - tachy_coord)

            p1_2d, p2_2d = df_2d.loc[id1, ['X', 'Y']].values, df_2d.loc[id2, ['X', 'Y']].values
            dist_px = np.linalg.norm(p2_2d - p1_2d)

            results.append({'Pair': f"{id1}-{id2}", 'Dist_Real_m': dist_real, 'Dist_Px': dist_px,
                            'Scale_m_px': dist_real / dist_px, 'Rad_per_Px': angle_rad / dist_px})

        df_res = pd.DataFrame(results)
        avg_rad_px = df_res['Rad_per_Px'].mean()

        print(f"\nCamera: {cam['name']} | Avg Angular Res: {avg_rad_px * 200 / np.pi:.6f} gon/px")
        if cam['c_m']: print(f"-> Calculated pixel size: {avg_rad_px * cam['c_m'] * 1e6:.2f} µm")
        if cam['s_px']: print(f"-> Calculated eff. focal length: {(cam['s_px'] / avg_rad_px) * 1000:.2f} mm")

        df_res.to_csv(f"export/00_scale_analysis_{cam['name']}.csv", index=False)


if __name__ == "__main__":
    main()