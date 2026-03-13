"""
配置文件：包含所有超参数和路径设置
"""
import torch
import os

# ==================== 路径配置 ====================
RAW_DATA_PATH = "./data/raw/"          # 原始数据路径
PROCESSED_DATA_PATH = "./data/processed/"  # 预处理后数据路径
MODEL_SAVE_PATH = "./models/"           # 模型保存路径
LOG_PATH = "./logs/"                    # 日志路径

# 创建必要的目录
os.makedirs(RAW_DATA_PATH, exist_ok=True)
os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(LOG_PATH, exist_ok=True)

# ==================== 数据预处理参数 ====================
WINDOW_SIZE = 30          # 时间窗口大小（3秒，10Hz → 30个点）
WINDOW_STEP = 5           # 滑动步长（0.5秒）
SAMPLING_RATE = 10        # 采样频率（Hz）

# 距离分类阈值（米）
DISTANCE_THRESHOLDS = [20, 40, 60]  # 近:0-20m, 中:20-40m, 远:40-60m

# 特征名称列表
RSSI_FEATURES = ['rssi_mean', 'rssi_std', 'rssi_min', 'rssi_max',
                 'rssi_trend', 'rssi_kurtosis', 'rssi_skewness']

ACCEL_FEATURES = ['accel_x_mean', 'accel_x_std', 'accel_y_mean', 'accel_y_std',
                  'accel_z_mean', 'accel_z_std', 'accel_magnitude_mean']

GYRO_FEATURES = ['gyro_x_mean', 'gyro_x_std', 'gyro_y_mean', 'gyro_y_std',
                 'gyro_z_mean', 'gyro_z_std', 'gyro_magnitude_mean']

MAG_FEATURES = ['mag_x_mean', 'mag_x_std', 'mag_y_mean', 'mag_y_std',
                'mag_z_mean', 'mag_z_std', 'mag_heading']

CORRELATION_FEATURES = ['acc_correlation', 'gyro_correlation',
                        'heading_diff', 'motion_sync']

ENV_FEATURES = ['gps_accuracy_mean', 'rssi_stability', 'multi_path_index']

# 所有特征
ALL_FEATURES = (RSSI_FEATURES + ACCEL_FEATURES + GYRO_FEATURES +
                MAG_FEATURES + CORRELATION_FEATURES + ENV_FEATURES)

INPUT_DIM = len(ALL_FEATURES)  # 输入特征维度

# ==================== 模型参数 ====================
HIDDEN_DIM = 128           # LSTM隐藏层维度
NUM_LAYERS = 2             # LSTM层数
DROPOUT = 0.3              # Dropout比率
BIDIRECTIONAL = False      # 是否使用双向LSTM

# ==================== 训练参数 ====================
BATCH_SIZE = 64            # 批次大小
LEARNING_RATE = 0.001      # 学习率
NUM_EPOCHS = 100           # 训练轮数
EARLY_STOPPING_PATIENCE = 10  # 早停耐心值

# 损失函数权重
LOSS_WEIGHTS = {
    'classification': 1.0,   # 分类损失权重
    'physics': 0.3,          # 物理规律损失权重
    'continuity': 0.5,       # 历史连续性损失权重
    'adaptive': 0.1,         # 自适应损失权重
    'distance': 0.6,          # 距离分类子任务权重
    'direction': 0.4          # 方位分类子任务权重
}

# ==================== 设备配置 ====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================== 随机种子 ====================
SEED = 42