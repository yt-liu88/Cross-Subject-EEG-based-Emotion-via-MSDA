import mne
import os
import json
import scipy.io as sio
import csv
import datetime
import os
import numpy as np
from typing import List, Tuple
import scipy.signal as signal
from pykalman import KalmanFilter


def extract_psd_feature(raw_data: np.array, sample_freq: int, window_size: int, stride: int,
                        freq_bands: List[Tuple[int, int]], stft_n=256):
    """
    :param raw_data: numpy array with the shape of (n_channels, n_samples)
    :param sample_freq: Sample frequency of the input
    :param window_size: Nums of seconds used to calculate the feature
    :param freq_bands: Frequency span of different bands with the sequence of
        [(Delta_start, Delta_end),
        (Theta_start, Theta_end),
        (Alpha_start, Alpha_end),
        (Beta_start, Beta_end),
        (Gamma_start, Gamma_end)]
    :param stft_n: the resolution of the stft
    :return: feature: numpy array with the shape of (n_feature, n_channels, n_freq_bands)
    """
    n_channels, n_samples = raw_data.shape

    point_per_window = int(sample_freq * window_size)
    #window_num = int(n_samples // point_per_window)
    window_num = (n_samples - window_size * sample_freq) // (stride * sample_freq) + 1
    psd_feature = np.zeros((window_num, len(freq_bands), n_channels))

    for window_index in range(window_num):
        start_index, end_index = stride * sample_freq * window_index, stride * sample_freq * window_index + window_size * sample_freq
        window_data = raw_data[:, start_index:end_index]
        hdata = window_data * signal.hann(point_per_window)
        fft_data = np.fft.fft(hdata, n=stft_n)
        energy_graph = np.abs(fft_data[:, 0: int(stft_n / 2)])

        for band_index, band in enumerate(freq_bands):
            band_ave_psd = _get_average_psd(energy_graph, band, sample_freq, stft_n)
            psd_feature[window_index, band_index, :] = band_ave_psd
    return psd_feature


def _get_average_psd(energy_graph, freq_bands, sample_freq, stft_n=256):
    start_index = int(np.floor(freq_bands[0] / sample_freq * stft_n))
    end_index = int(np.floor(freq_bands[1] / sample_freq * stft_n))
    ave_psd = np.mean(energy_graph[:, start_index - 1:end_index] ** 2, axis=1)
    return ave_psd


def get_de_feature(psd_feature: np.array):
    """
    Transfer the psd feature to de feature approximately.
    :param psd_feature: the psd feature
    :return: de_feature with the same shape as the psd_feature
    """
    return np.log2(100 * psd_feature)


def smooth_feature(feature_data, method='LDS'):
    """ Input:
              feature_data:
              (sample_point_N, frequency_band_N, channel_N) feature array

              method:
                  'LDS': Kalman Smooth (Linear Dynamic System)
                  'moving_avg': Moving average method

        Output:
            Smoothed data which has the same shape as input
    """
    smoothed_data = np.zeros_like(feature_data)
    state_mean = np.mean(feature_data, axis=0)

    points_num, bands_num, channel_num = feature_data.shape
    for feature_band_index in range(bands_num):
        for channel_index in range(channel_num):
            kf = KalmanFilter(transition_matrices=1, observation_matrices=1, transition_covariance=0.001,
                              observation_covariance=1, initial_state_covariance=0.1,
                              initial_state_mean=state_mean[feature_band_index, channel_index])

            measurement = feature_data[:, feature_band_index, channel_index]
            smoothed_data[:, feature_band_index, channel_index] = kf.smooth(measurement)[0].flatten()
    return smoothed_data


if __name__ == '__main__':
    data_path = './SEED-VII/EEG_raw'
    montage_file_path = './SEED-VII/channel_62_pos.locs'
    raw_files = os.listdir(data_path)

    file_dict = {}
    for file in raw_files:
        if file[:-15] not in file_dict.keys():
            file_dict[file[:-15]] = [file]
        else:
            file_dict[file[:-15]].append(file)

    # with open(os.path.join('data', 'bad_channels.json'), "r") as f:
    #     bad_channels = json.load(f)