"""
工具函数模块
"""
import torch
import numpy as np
import random
import os
import json
import matplotlib.pyplot as plt
from datetime import datetime


def set_seed(seed=42):
    """设置随机种子，确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_config(config, filename):
    """保存配置"""
    with open(filename, 'w') as f:
        json.dump(config, f, indent=4)


def load_config(filename):
    """加载配置"""
    with open(filename, 'r') as f:
        return json.load(f)


def plot_feature_importance(model, feature_names, save_path=None):
    """
    绘制特征重要性（基于模型权重）
    """
    # 获取第一个线性层的权重
    weights = model.distance_head[0].weight.data.cpu().numpy()

    # 计算每个特征的平均权重绝对值
    importance = np.abs(weights).mean(axis=0)

    # 排序
    indices = np.argsort(importance)[::-1]

    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices[:20])), importance[indices[:20]][::-1])
    plt.yticks(range(len(indices[:20])), [feature_names[i] for i in indices[:20]][::-1])
    plt.xlabel('Importance')
    plt.title('Top 20 Feature Importance')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_attention_weights(attention_weights, title="Attention Weights"):
    """
    绘制注意力权重
    """
    plt.figure(figsize=(10, 4))
    plt.imshow(attention_weights, aspect='auto', cmap='viridis')
    plt.colorbar(label='Attention Weight')
    plt.xlabel('Time Step')
    plt.ylabel('Sample')
    plt.title(title)
    plt.tight_layout()
    plt.show()


def export_to_onnx(model, input_shape, save_path):
    """
    导出模型为ONNX格式（用于部署）
    """
    model.eval()

    # 创建示例输入
    dummy_input = torch.randn(input_shape)

    # 导出
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['distance_logits', 'direction_logits'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'distance_logits': {0: 'batch_size'},
            'direction_logits': {0: 'batch_size'}
        }
    )
    print(f"模型已导出到: {save_path}")


class Logger:
    """日志记录器"""

    def __init__(self, log_dir):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")

    def log(self, message):
        """记录日志"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_message = f"[{timestamp}] {message}"

        print(log_message)

        with open(self.log_file, 'a') as f:
            f.write(log_message + '\n')