"""
PyTorch数据集类：加载预处理数据，创建数据加载器
"""
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle

from config import *


class PositionDataset(Dataset):
    """位置数据集类"""

    def __init__(self, data_path, feature_names=ALL_FEATURES, transform=None):
        """
        初始化数据集

        Args:
            data_path: 预处理数据路径
            feature_names: 使用的特征名称列表
            transform: 数据变换
        """
        # 加载数据
        if data_path.endswith('.pkl'):
            self.data = pd.read_pickle(data_path)
        else:
            self.data = pd.read_csv(data_path)

        self.feature_names = feature_names
        self.transform = transform

        # 提取特征和标签
        self.X = self.data[feature_names].values.astype(np.float32)
        self.y_distance = self.data['distance_label'].values.astype(np.int64)
        self.y_direction = self.data['direction_label'].values.astype(np.int64)

        # 置信度（可选）
        self.confidence = self.data['label_confidence'].values if 'label_confidence' in self.data.columns else np.ones(
            len(self.data))

        # 元数据
        self.metadata = self.data[
            ['environment', 'motion_scenario']].values if 'environment' in self.data.columns else None

        print(f"数据集加载完成:")
        print(f"  样本数: {len(self)}")
        print(f"  特征维度: {self.X.shape[1]}")
        print(f"  距离类别分布: {np.bincount(self.y_distance)}")
        print(f"  方位类别分布: {np.bincount(self.y_direction)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        获取单个样本
        返回: (特征, 距离标签, 方位标签, 置信度)
        """
        X = self.X[idx]
        y_dist = self.y_distance[idx]
        y_dir = self.y_direction[idx]
        conf = self.confidence[idx]

        # 转换为张量
        X = torch.tensor(X, dtype=torch.float32)
        y_dist = torch.tensor(y_dist, dtype=torch.long)
        y_dir = torch.tensor(y_dir, dtype=torch.long)
        conf = torch.tensor(conf, dtype=torch.float32)

        if self.transform:
            X = self.transform(X)

        return X, y_dist, y_dir, conf

    def get_class_weights(self):
        """
        计算类别权重，用于处理类别不平衡
        """
        # 距离类别权重
        dist_counts = np.bincount(self.y_distance)
        dist_weights = 1.0 / dist_counts
        dist_weights = dist_weights / dist_weights.sum()

        # 方位类别权重
        dir_counts = np.bincount(self.y_direction)
        dir_weights = 1.0 / dir_counts
        dir_weights = dir_weights / dir_weights.sum()

        return torch.tensor(dist_weights, dtype=torch.float32), torch.tensor(dir_weights, dtype=torch.float32)


def create_data_loaders(data_path, batch_size=BATCH_SIZE, train_ratio=0.7, val_ratio=0.15):
    """
    创建训练、验证、测试数据加载器

    Args:
        data_path: 预处理数据路径
        batch_size: 批次大小
        train_ratio: 训练集比例
        val_ratio: 验证集比例

    Returns:
        train_loader, val_loader, test_loader, scaler
    """
    # 加载数据集
    dataset = PositionDataset(data_path)

    # 特征标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(dataset.X)
    dataset.X = X_scaled

    # 划分数据集
    total_size = len(dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"数据集划分完成:")
    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")
    print(f"  测试集: {len(test_dataset)} 样本")

    return train_loader, val_loader, test_loader, scaler


if __name__ == "__main__":
    # 测试数据集
    data_path = os.path.join(PROCESSED_DATA_PATH, 'processed_data.pkl')
    train_loader, val_loader, test_loader, scaler = create_data_loaders(data_path)

    # 测试一个批次
    for X, y_dist, y_dir, conf in train_loader:
        print(f"批次特征形状: {X.shape}")
        print(f"距离标签形状: {y_dist.shape}")
        print(f"方位标签形状: {y_dir.shape}")
        print(f"置信度形状: {conf.shape}")
        break