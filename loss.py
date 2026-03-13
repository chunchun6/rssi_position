"""
综合损失函数：结合分类损失、物理规律损失、历史连续性损失
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from config import *


class CombinedLoss(nn.Module):
    """
    综合损失函数

    包含：
    1. 分类准确性损失
    2. 物理规律一致性损失
    3. 历史连续性损失
    4. 环境自适应损失
    """

    def __init__(self, weights=LOSS_WEIGHTS):
        super(CombinedLoss, self).__init__()

        self.weights = weights

        # 基础分类损失（交叉熵）
        self.classification_loss = nn.CrossEntropyLoss()

        # 可学习的物理模型参数
        self.register_buffer('P0', torch.tensor(-59.0))  # 参考距离处的RSSI
        self.register_buffer('d0', torch.tensor(1.0))  # 参考距离
        self.n = nn.Parameter(torch.tensor(2.0))  # 路径损耗指数

    def forward(self, predictions, targets, physics_inputs=None, history=None, epoch=None):
        """
        计算综合损失

        Args:
            predictions: 模型输出，包含distance_logits和direction_logits
            targets: 包含距离标签、方位标签、置信度
            physics_inputs: 物理输入（RSSI、IMU等）
            history: 历史状态信息
            epoch: 当前训练轮数（用于动态调整权重）

        Returns:
            total_loss: 总损失
            loss_components: 各分量损失
        """
        distance_logits = predictions['distance_logits']
        direction_logits = predictions['direction_logits']

        distance_labels = targets['distance']
        direction_labels = targets['direction']
        confidence = targets.get('confidence', torch.ones_like(distance_labels))

        # ========== 1. 分类准确性损失 ==========
        # 距离分类损失
        dist_loss = F.cross_entropy(distance_logits, distance_labels, reduction='none')
        dist_loss = (dist_loss * confidence).mean()

        # 方位分类损失
        dir_loss = F.cross_entropy(direction_logits, direction_labels, reduction='none')
        dir_loss = (dir_loss * confidence).mean()

        classification_loss = (self.weights['distance'] * dist_loss +
                               self.weights['direction'] * dir_loss)

        # ========== 2. 物理规律一致性损失 ==========
        physics_loss = torch.tensor(0.0, device=distance_logits.device)

        if physics_inputs is not None:
            # 2.1 信号传播一致性
            if 'rssi_observed' in physics_inputs:
                # 从预测距离类别转换为连续距离值
                # 简单映射：近=10m，中=30m，远=50m
                pred_dist = torch.argmax(distance_logits, dim=1)
                dist_values = torch.where(pred_dist == 0, torch.tensor(10.0, device=pred_dist.device),
                                          torch.where(pred_dist == 1, torch.tensor(30.0, device=pred_dist.device),
                                                      torch.tensor(50.0, device=pred_dist.device)))

                # 物理模型：RSSI = P0 - 10n log10(d/d0)
                expected_rssi = self.P0 - 10 * self.n * torch.log10(dist_values / self.d0 + 1e-6)
                observed_rssi = physics_inputs['rssi_observed']

                signal_loss = F.mse_loss(expected_rssi, observed_rssi)
                physics_loss += 0.5 * signal_loss

            # 2.2 运动学一致性
            if 'imu_displacement' in physics_inputs and 'predicted_displacement' in physics_inputs:
                imu_disp = physics_inputs['imu_displacement']
                pred_disp = physics_inputs['predicted_displacement']

                motion_loss = F.mse_loss(pred_disp, imu_disp)
                physics_loss += 0.3 * motion_loss

            # 2.3 几何约束
            # 惩罚不可能的方位变化
            if history is not None and 'prev_direction' in history:
                prev_dir = history['prev_direction']
                curr_dir = direction_labels

                # 方位变化不应太大（惩罚直接180°翻转）
                dir_change = torch.abs(curr_dir - prev_dir)
                dir_change = torch.min(dir_change, 4 - dir_change)  # 循环距离

                # 只有变化太大时才惩罚
                geometry_loss = torch.mean(torch.relu(dir_change - 2))  # 变化超过2个象限才惩罚
                physics_loss += 0.2 * geometry_loss

        # ========== 3. 历史连续性损失 ==========
        continuity_loss = torch.tensor(0.0, device=distance_logits.device)

        if history is not None:
            # 3.1 状态平滑性
            if 'prev_features' in history:
                curr_features = predictions['fused_features']
                prev_features = history['prev_features']

                smooth_loss = F.mse_loss(curr_features, prev_features.detach())
                continuity_loss += 0.4 * smooth_loss

            # 3.2 状态转移一致性
            if 'transition_model' in history:
                # 使用学习的状态转移模型
                predicted_next = history['transition_model'](history['prev_state'])
                curr_state = torch.stack([dist_loss.detach(), dir_loss.detach()], dim=1)

                transition_loss = F.mse_loss(predicted_next, curr_state)
                continuity_loss += 0.4 * transition_loss

            # 3.3 模式一致性（对比学习）
            if 'pattern_memory' in history:
                curr_features = predictions['fused_features']
                positive_samples = history['pattern_memory']['positive']
                negative_samples = history['pattern_memory']['negative']

                # 对比损失：拉近正样本，推远负样本
                pos_sim = F.cosine_similarity(curr_features.unsqueeze(1), positive_samples, dim=2)
                neg_sim = F.cosine_similarity(curr_features.unsqueeze(1), negative_samples, dim=2)

                pattern_loss = -torch.log(
                    torch.exp(pos_sim.mean(dim=1)) /
                    (torch.exp(pos_sim.mean(dim=1)) + torch.exp(neg_sim.mean(dim=1)) + 1e-6)
                ).mean()

                continuity_loss += 0.2 * pattern_loss

        # ========== 4. 环境自适应损失 ==========
        adaptive_loss = torch.tensor(0.0, device=distance_logits.device)

        if 'env_features' in predictions and physics_inputs is not None:
            if 'environment_label' in physics_inputs:
                # 环境一致性：相同环境的样本特征应该相似
                env_features = predictions['env_features']
                env_labels = physics_inputs['environment_label']

                # 简单实现：同类环境特征聚类
                unique_envs = torch.unique(env_labels)
                for env in unique_envs:
                    mask = env_labels == env
                    if mask.sum() > 1:
                        env_features_masked = env_features[mask]
                        # 计算类内方差
                        env_mean = env_features_masked.mean(dim=0)
                        env_var = (env_features_masked - env_mean).pow(2).mean()
                        adaptive_loss += 0.1 * env_var

            # 参数稀疏性（L1正则化）
            if 'model_params' in physics_inputs:
                l1_loss = sum(p.abs().sum() for p in physics_inputs['model_params'])
                adaptive_loss += 1e-5 * l1_loss

        # ========== 动态权重调整（可选） ==========
        if epoch is not None:
            # 随着训练进行，逐渐增加物理规律损失权重
            physics_weight = self.weights['physics'] * min(1.0, epoch / 50)
            continuity_weight = self.weights['continuity'] * min(1.0, epoch / 30)
        else:
            physics_weight = self.weights['physics']
            continuity_weight = self.weights['continuity']

        # ========== 总损失 ==========
        total_loss = (
                self.weights['classification'] * classification_loss +
                physics_weight * physics_loss +
                continuity_weight * continuity_loss +
                self.weights['adaptive'] * adaptive_loss
        )

        # 记录各分量损失（用于日志）
        loss_components = {
            'classification_loss': classification_loss.item(),
            'physics_loss': physics_loss.item(),
            'continuity_loss': continuity_loss.item(),
            'adaptive_loss': adaptive_loss.item(),
            'dist_loss': dist_loss.item(),
            'dir_loss': dir_loss.item(),
            'total_loss': total_loss.item()
        }

        return total_loss, loss_components


class PhysicsConsistencyLoss(nn.Module):
    """
    物理规律一致性损失（单独模块）
    """

    def __init__(self):
        super(PhysicsConsistencyLoss, self).__init__()

    def forward(self, distance_probs, direction_probs, rssi_sequence, imu_data):
        """
        计算物理规律一致性损失

        Args:
            distance_probs: 距离概率分布
            direction_probs: 方位概率分布
            rssi_sequence: RSSI序列
            imu_data: IMU数据

        Returns:
            physics_loss
        """
        # 1. 信号传播一致性
        # 根据距离概率计算期望距离
        dist_values = torch.tensor([10.0, 30.0, 50.0], device=distance_probs.device)
        expected_dist = (distance_probs * dist_values).sum(dim=1)

        # 根据方位概率调整信号衰减模型
        dir_factors = torch.tensor([1.0, 0.8, 0.6, 0.8], device=direction_probs.device)
        dir_factor = (direction_probs * dir_factors).sum(dim=1)

        # 预期RSSI
        expected_rssi = -59.0 - 20 * torch.log10(expected_dist + 1e-6) - 10 * dir_factor

        # 观测RSSI（取序列均值）
        observed_rssi = rssi_sequence.mean(dim=1)

        signal_loss = F.mse_loss(expected_rssi, observed_rssi)

        # 2. 运动几何一致性
        # 简化实现

        return signal_loss


if __name__ == "__main__":
    # 测试损失函数
    loss_fn = CombinedLoss()

    # 模拟数据
    batch_size = 4
    predictions = {
        'distance_logits': torch.randn(batch_size, 3),
        'direction_logits': torch.randn(batch_size, 4),
        'fused_features': torch.randn(batch_size, 128),
        'env_features': torch.randn(batch_size, 8)
    }

    targets = {
        'distance': torch.randint(0, 3, (batch_size,)),
        'direction': torch.randint(0, 4, (batch_size,)),
        'confidence': torch.ones(batch_size)
    }

    physics_inputs = {
        'rssi_observed': torch.randn(batch_size),
        'environment_label': torch.randint(0, 3, (batch_size,))
    }

    history = {
        'prev_features': torch.randn(batch_size, 128),
        'prev_direction': torch.randint(0, 4, (batch_size,))
    }

    loss, components = loss_fn(predictions, targets, physics_inputs, history)
    print(f"总损失: {loss:.4f}")
    print(f"损失分量: {components}")