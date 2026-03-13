"""
数据预处理模块：处理原始采集数据，提取特征，生成标签
"""
import pandas as pd
import numpy as np
from scipy import signal
from scipy.stats import kurtosis, skew
import os
from tqdm import tqdm
import pickle
from merge_data import merge_sensor_data
from config import *


class DataPreprocessor:
    """数据预处理器"""

    def __init__(self, raw_data_path, processed_data_path):
        self.raw_path = raw_data_path
        self.processed_path = processed_data_path
        self.window_size = WINDOW_SIZE
        self.step_size = WINDOW_STEP
        self.sampling_rate = SAMPLING_RATE

    def load_raw_data(self, file_path):
        """
        加载原始数据文件
        格式：CSV文件，包含时间戳、设备A/B的传感器数据
        """
        df = pd.read_csv(file_path)
        return df

    def clean_data(self, df):
        """
        数据清洗：异常值检测、缺失值处理
        """
        # 复制数据避免修改原数据
        df_clean = df.copy()

        # 1. RSSI异常值处理
        # RSSI正常范围通常在-100到-30之间
        invalid_rssi = (df_clean['rssi'] < -100) | (df_clean['rssi'] > -30)
        if invalid_rssi.any():
            # 用前后有效值的均值替代
            df_clean.loc[invalid_rssi, 'rssi'] = np.nan

        # 2. IMU异常值处理
        # 加速度计正常范围通常在-20到20之间（包括重力）
        for axis in ['x', 'y', 'z']:
            col = f'accel_{axis}'
            invalid_accel = (df_clean[col] < -25) | (df_clean[col] > 25)
            df_clean.loc[invalid_accel, col] = np.nan

            # 角速度正常范围通常在-5到5之间
            col = f'gyro_{axis}'
            invalid_gyro = (df_clean[col] < -10) | (df_clean[col] > 10)
            df_clean.loc[invalid_gyro, col] = np.nan

        # 3. GPS精度过滤
        # 只保留精度<10米的数据
        if 'gps_accuracy' in df_clean.columns:
            df_clean = df_clean[df_clean['gps_accuracy'] < 10]

        # 4. 缺失值插补（线性插值）
        df_clean = df_clean.interpolate(method='linear', limit_direction='both')

        # 5. 中值滤波平滑RSSI
        df_clean['rssi'] = signal.medfilt(df_clean['rssi'], kernel_size=5)

        return df_clean

    def segment_windows(self, df):
        """
        将连续数据切分为时间窗口
        返回窗口列表，每个窗口包含固定时间步的数据
        """
        windows = []
        total_len = len(df)

        for start in range(0, total_len - self.window_size + 1, self.step_size):
            end = start + self.window_size
            window = df.iloc[start:end].copy()
            windows.append(window)

        return windows

    def extract_features_from_window(self, window):
        """
        从单个时间窗口提取特征
        """
        features = {}

        # ========== RSSI特征 ==========
        rssi = window['rssi'].values

        # 基本统计特征
        features['rssi_mean'] = np.mean(rssi)
        features['rssi_std'] = np.std(rssi)
        features['rssi_min'] = np.min(rssi)
        features['rssi_max'] = np.max(rssi)

        # 趋势特征（一阶差分均值）
        features['rssi_trend'] = np.mean(np.diff(rssi))

        # 分布特征
        features['rssi_kurtosis'] = kurtosis(rssi)
        features['rssi_skewness'] = skew(rssi)

        # 频域特征（FFT）
        rssi_fft = np.fft.fft(rssi)
        features['rssi_fft_magnitude'] = np.mean(np.abs(rssi_fft[:5]))

        # 自相关特征
        autocorr = np.correlate(rssi - np.mean(rssi), rssi - np.mean(rssi), mode='full')
        autocorr = autocorr[len(autocorr) // 2:]
        features['rssi_autocorr'] = autocorr[1] / autocorr[0] if autocorr[0] != 0 else 0

        # ========== IMU特征（大人端） ==========
        # 加速度特征
        for axis in ['x', 'y', 'z']:
            col = f'accel_{axis}'
            values = window[col].values
            features[f'accel_{axis}_mean'] = np.mean(values)
            features[f'accel_{axis}_std'] = np.std(values)

        # 加速度幅值
        acc_mag = np.sqrt(
            window['accel_x'] ** 2 +
            window['accel_y'] ** 2 +
            window['accel_z'] ** 2
        ).values
        features['accel_magnitude_mean'] = np.mean(acc_mag)
        features['accel_magnitude_std'] = np.std(acc_mag)

        # 角速度特征
        for axis in ['x', 'y', 'z']:
            col = f'gyro_{axis}'
            values = window[col].values
            features[f'gyro_{axis}_mean'] = np.mean(values)
            features[f'gyro_{axis}_std'] = np.std(values)

        # 角速度幅值
        gyro_mag = np.sqrt(
            window['gyro_x'] ** 2 +
            window['gyro_y'] ** 2 +
            window['gyro_z'] ** 2
        ).values
        features['gyro_magnitude_mean'] = np.mean(gyro_mag)

        # 磁力计特征（如果存在）
        if all(col in window.columns for col in ['mag_x', 'mag_y', 'mag_z']):
            # 计算航向角
            mag_x = window['mag_x'].values
            mag_y = window['mag_y'].values
            heading = np.arctan2(mag_y, mag_x) * 180 / np.pi
            features['mag_heading'] = np.mean(heading)

            for axis in ['x', 'y', 'z']:
                col = f'mag_{axis}'
                values = window[col].values
                features[f'mag_{axis}_mean'] = np.mean(values)
                features[f'mag_{axis}_std'] = np.std(values)

        # ========== 运动状态特征 ==========
        # 检测是否静止（加速度方差小）
        features['is_static'] = 1 if features['accel_magnitude_std'] < 0.1 else 0

        # 步频检测（如果存在）
        if 'step_count' in window.columns:
            features['step_freq'] = window['step_count'].sum() / (self.window_size / self.sampling_rate)

        # ========== 环境特征 ==========
        if 'gps_accuracy' in window.columns:
            features['gps_accuracy_mean'] = window['gps_accuracy'].mean()

        # RSSI稳定性指标（变异系数）
        features['rssi_stability'] = features['rssi_std'] / abs(features['rssi_mean']) if features[
                                                                                              'rssi_mean'] != 0 else 0

        # 多径指数（RSSI波动频率）
        rssi_diff = np.diff(rssi)
        zero_crossings = np.sum(np.diff(np.sign(rssi_diff)) != 0)
        features['multi_path_index'] = zero_crossings / len(rssi_diff)

        return features

    def extract_features(self, windows):
        """
        为所有窗口提取特征
        """
        all_features = []

        for window in tqdm(windows, desc="提取特征"):
            features = self.extract_features_from_window(window)
            all_features.append(features)

        return pd.DataFrame(all_features)

    def generate_labels(self, windows):
        """
        为每个窗口生成标签
        距离标签：基于UWB真实距离
        方位标签：基于GPS+罗盘
        """
        distance_labels = []
        direction_labels = []
        label_confidence = []

        for window in tqdm(windows, desc="生成标签"):
            # ========== 距离标签 ==========
            if 'uwb_distance' in window.columns:
                # 使用窗口内UWB距离的中位数
                uwb_dist = window['uwb_distance'].median()

                # 距离分类（三分类）
                if uwb_dist < DISTANCE_THRESHOLDS[0]:  # 0-20m
                    dist_label = 0  # 近
                elif uwb_dist < DISTANCE_THRESHOLDS[1]:  # 20-40m
                    dist_label = 1  # 中
                else:  # 40-60m
                    dist_label = 2  # 远

                # 计算距离标签置信度（基于窗口内距离的稳定性）
                dist_std = window['uwb_distance'].std()
                dist_conf = 1.0 / (1.0 + dist_std)  # 标准差越小，置信度越高
            else:
                dist_label = -1  # 无效标签
                dist_conf = 0

            # ========== 方位标签 ==========
            if ('gps_lat' in window.columns and 'gps_lon' in window.columns and
                    'heading' in window.columns):

                # 计算从大人到小孩的相对方位角
                # 简化的计算，实际需要根据两个设备的GPS坐标计算
                # 这里假设已经有大人和小孩的经纬度
                lat_a = window['gps_lat'].mean()
                lon_a = window['gps_lon'].mean()
                lat_b = window.get('gps_lat_child', window['gps_lat']).mean()
                lon_b = window.get('gps_lon_child', window['gps_lon']).mean()

                # 计算方位角
                delta_lon = lon_b - lon_a
                delta_lat = lat_b - lat_a
                azimuth = np.arctan2(delta_lon, delta_lat) * 180 / np.pi

                # 大人的航向角
                heading = window['heading'].mean()

                # 相对方位角
                rel_angle = (azimuth - heading) % 360

                # 四象限分类
                if (rel_angle >= 315) or (rel_angle < 45):
                    dir_label = 0  # 前
                elif rel_angle < 135:
                    dir_label = 1  # 右
                elif rel_angle < 225:
                    dir_label = 2  # 后
                else:
                    dir_label = 3  # 左

                # 方位标签置信度
                dir_conf = 1.0 - (window['gps_accuracy'].mean() / 10.0) if 'gps_accuracy' in window.columns else 0.5
                dir_conf = max(0, min(1, dir_conf))
            else:
                dir_label = -1
                dir_conf = 0

            distance_labels.append(dist_label)
            direction_labels.append(dir_label)
            label_confidence.append(min(dist_conf, dir_conf))

        return np.array(distance_labels), np.array(direction_labels), np.array(label_confidence)

    def process_file(self, filename):
        """
        处理单个文件
        """
        print(f"处理文件: {filename}")

        # 加载原始数据
        file_path = os.path.join(self.raw_path, filename)
        df = self.load_raw_data(file_path)

        # 数据清洗
        df_clean = self.clean_data(df)

        # 切分窗口
        windows = self.segment_windows(df_clean)

        # 提取特征
        features_df = self.extract_features(windows)

        # 生成标签
        distance_labels, direction_labels, confidence = self.generate_labels(windows)

        # 添加元数据
        features_df['environment'] = df_clean['environment'].iloc[0] if 'environment' in df_clean.columns else 'unknown'
        features_df['motion_scenario'] = df_clean['motion_scenario'].iloc[
            0] if 'motion_scenario' in df_clean.columns else 'unknown'
        features_df['distance_label'] = distance_labels
        features_df['direction_label'] = direction_labels
        features_df['label_confidence'] = confidence

        # 过滤无效标签
        features_df = features_df[features_df['distance_label'] >= 0]
        features_df = features_df[features_df['direction_label'] >= 0]

        return features_df

    def process_all_files(self):
        """
        处理所有原始数据文件
        """
        all_data = []

        files = [f for f in os.listdir(self.raw_path) if f.endswith('.csv')]

        for filename in tqdm(files, desc="处理文件"):
            df = self.process_file(filename)
            all_data.append(df)

        # 合并所有数据
        combined_df = pd.concat(all_data, ignore_index=True)

        # 保存预处理后的数据
        output_path = os.path.join(self.processed_path, 'processed_data.pkl')
        combined_df.to_pickle(output_path)
        print(f"预处理数据已保存到: {output_path}")

        # 同时保存为CSV便于查看
        combined_df.to_csv(os.path.join(self.processed_path, 'processed_data.csv'), index=False)

        return combined_df


if __name__ == "__main__":
    merge_sensor_data(None, './csvdata/distance.xlsx')
    # 测试数据预处理
    preprocessor = DataPreprocessor(RAW_DATA_PATH, PROCESSED_DATA_PATH)
    df = preprocessor.process_all_files()
    print(f"预处理完成，数据形状: {df.shape}")
    print(f"特征列表: {list(df.columns)[:20]}...")