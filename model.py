"""
多任务LSTM模型：共享LSTM层 + 距离/方位分类头
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import *


class MultiTaskLSTM(nn.Module):
    """
    多任务LSTM模型

    架构：
        - 共享LSTM层：提取时序特征
        - 注意力层：关注重要时间步
        - 距离分类头：三分类
        - 方位分类头：四分类
    """

    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                 num_layers=NUM_LAYERS, dropout=DROPOUT,
                 bidirectional=BIDIRECTIONAL):
        super(MultiTaskLSTM, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # ========== 共享LSTM层 ==========
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # ========== 注意力机制 ==========
        # 用于关注关键时间步
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * self.num_directions, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        # ========== 特征融合层 ==========
        # 将LSTM输出和注意力输出融合
        lstm_out_dim = hidden_dim * self.num_directions
        self.fusion = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # ========== 距离分类头 ==========
        self.distance_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3)  # 3个距离类别
        )

        # ========== 方位分类头 ==========
        self.direction_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 4)  # 4个方位类别
        )

        # ========== 环境自适应层 ==========
        # 用于学习环境相关的特征
        self.environment_encoder = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 8)
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化模型权重"""
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) > 1:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)

    def apply_attention(self, lstm_output):
        """
        应用注意力机制

        Args:
            lstm_output: (batch_size, seq_len, hidden_dim * num_directions)

        Returns:
            attended: (batch_size, hidden_dim * num_directions)
            attention_weights: (batch_size, seq_len)
        """
        # 计算注意力权重
        attention_scores = self.attention(lstm_output)  # (batch_size, seq_len, 1)
        attention_weights = F.softmax(attention_scores.squeeze(-1), dim=1)  # (batch_size, seq_len)

        # 应用注意力
        attended = torch.bmm(
            attention_weights.unsqueeze(1),  # (batch_size, 1, seq_len)
            lstm_output  # (batch_size, seq_len, hidden_dim * num_directions)
        ).squeeze(1)  # (batch_size, hidden_dim * num_directions)

        return attended, attention_weights

    def forward(self, x, return_attention=False, return_env_features=False):
        """
        前向传播

        Args:
            x: 输入特征 (batch_size, seq_len, input_dim)
            return_attention: 是否返回注意力权重
            return_env_features: 是否返回环境特征

        Returns:
            distance_logits: 距离分类logits (batch_size, 3)
            direction_logits: 方位分类logits (batch_size, 4)
            attention_weights: (可选) 注意力权重
            env_features: (可选) 环境特征
        """
        batch_size = x.size(0)

        # ========== LSTM编码 ==========
        # 初始化隐藏状态
        h0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size, self.hidden_dim
        ).to(x.device)
        c0 = torch.zeros_like(h0)

        # LSTM前向
        lstm_out, (h_n, c_n) = self.lstm(x, (h0, c0))
        # lstm_out: (batch_size, seq_len, hidden_dim * num_directions)

        # ========== 注意力机制 ==========
        attended_features, attention_weights = self.apply_attention(lstm_out)

        # ========== 特征融合 ==========
        fused_features = self.fusion(attended_features)

        # ========== 多任务输出 ==========
        distance_logits = self.distance_head(fused_features)
        direction_logits = self.direction_head(fused_features)

        # ========== 环境特征 ==========
        env_features = self.environment_encoder(fused_features)

        outputs = {
            'distance_logits': distance_logits,
            'direction_logits': direction_logits,
            'fused_features': fused_features,
            'attention_weights': attention_weights,
            'env_features': env_features
        }

        if return_attention:
            return outputs, attention_weights
        elif return_env_features:
            return outputs, env_features
        else:
            return outputs

    def get_embedding(self, x):
        """
        获取特征嵌入（用于分析）
        """
        with torch.no_grad():
            outputs = self.forward(x)
            return outputs['fused_features']


# ========== 轻量级模型（用于移动端部署） ==========
class LightweightMultiTaskLSTM(nn.Module):
    """
    轻量级多任务LSTM模型（模型压缩版）
    """

    def __init__(self, input_dim=INPUT_DIM, hidden_dim=64):
        super(LightweightMultiTaskLSTM, self).__init__()

        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)

        # 简化输出头
        self.distance_head = nn.Linear(hidden_dim, 3)
        self.direction_head = nn.Linear(hidden_dim, 4)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        # 取最后一个时间步
        features = lstm_out[:, -1, :]

        distance_logits = self.distance_head(features)
        direction_logits = self.direction_head(features)

        return {
            'distance_logits': distance_logits,
            'direction_logits': direction_logits
        }


if __name__ == "__main__":
    # 测试模型
    model = MultiTaskLSTM().to(DEVICE)

    # 创建模拟输入
    batch_size = 4
    seq_len = 30
    x = torch.randn(batch_size, seq_len, INPUT_DIM).to(DEVICE)

    # 前向传播
    outputs = model(x)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"距离输出形状: {outputs['distance_logits'].shape}")
    print(f"方位输出形状: {outputs['direction_logits'].shape}")
    print(f"注意力权重形状: {outputs['attention_weights'].shape}")