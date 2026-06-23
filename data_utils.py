# data_utils.py
import numpy as np


def process_raw_fmcw(adc_data, n_samples=256, n_chirps=128, n_rx=4):

    data_cube = adc_data.reshape(n_chirps, n_samples, n_rx)


    range_profile = np.fft.fft(data_cube, axis=1)


    doppler_profile = np.fft.fft(range_profile, axis=0)

    radar_cube_3d = np.fft.fft(doppler_profile, axis=2)


    intensity_matrix = np.abs(radar_cube_3d)
    threshold = np.mean(intensity_matrix) * 2.5
    indices = np.argwhere(intensity_matrix > threshold)

    point_cloud = []
    for idx in indices:
        chirp_idx, sample_idx, rx_idx = idx[0], idx[1], idx[2]


        range_m = sample_idx * 0.0375
        velocity_ms = (chirp_idx - n_chirps // 2) * 0.13
        azimuth_rad = (rx_idx - n_rx // 2) * (np.pi / n_rx)

        x = range_m * np.sin(azimuth_rad)
        y = range_m * np.cos(azimuth_rad)
        z = np.random.uniform(-0.5, 1.0)

        intensity = intensity_matrix[chirp_idx, sample_idx, rx_idx]


        point_cloud.append([x, y, z, velocity_ms, intensity])

    return np.array(point_cloud) if len(point_cloud) > 0 else np.zeros((1, 5))


def fixed_cardinality_sampling(point_cloud, M=64):

    n_pts = point_cloud.shape[0]
    if n_pts >= M:

        choice = np.random.choice(n_pts, M, replace=False)
        sampled_pc = point_cloud[choice]
    else:

        padding = np.zeros((M - n_pts, 5))
        sampled_pc = np.vstack([point_cloud, padding])
    return sampled_pc