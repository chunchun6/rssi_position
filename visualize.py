"""
可视化工具：用于分析模型行为和结果
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
import seaborn as sns

from config import *


class Visualizer:
    """可视化器"""

    def __init__(self, model, dataset, device=DEVICE):
        self.model = model.to(device)
        self.dataset = dataset
        self.device = device

    def plot_feature_space(self, num_samples=1000):
        """
        绘制特征空间的t-SNE可视化
        """
        # 随机采样
        indices = np.random.choice(len(self.dataset), num_samples, replace=False)

        features = []
        dist_labels = []
        dir_labels = []

        self.model.eval()
        with torch.no_grad():
            for idx in indices:
                X, y_dist, y_dir, _ = self.dataset[idx]
                X = X.unsqueeze(0).to(self.device)
                X = X.unsqueeze(1).repeat(1, WINDOW_SIZE, 1)

                outputs = self.model(X)
                feat = outputs['fused_features'].cpu().numpy()

                features.append(feat[0])
                dist_labels.append(y_dist.item())
                dir_labels.append(y_dir.item())

        features = np.array(features)
        dist_labels = np.array(dist_labels)
        dir_labels = np.array(dir_labels)

        # t-SNE降维
        tsne = TSNE(n_components=2, random_state=42)
        features_2d = tsne.fit_transform(features)

        # 绘制距离类别分布
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        colors = ['green', 'yellow', 'red']
        dist_names = ['近', '中', '远']

        for i in range(3):
            mask = dist_labels == i
            axes[0].scatter(
                features_2d[mask, 0],
                features_2d[mask, 1],
                c=colors[i],
                label=dist_names[i],
                alpha=0.6,
                s=20
            )

        axes[0].set_title('Feature Space by Distance Class')
        axes[0].legend()
        axes[0].set_xlabel('t-SNE Component 1')
        axes[0].set_ylabel('t-SNE Component 2')

        # 绘制方位类别分布
        colors = ['blue', 'orange', 'purple', 'brown']
        dir_names = ['前', '右', '后', '左']

        for i in range(4):
            mask = dir_labels == i
            axes[1].scatter(
                features_2d[mask, 0],
                features_2d[mask, 1],
                c=colors[i],
                label=dir_names[i],
                alpha=0.6,
                s=20
            )

        axes[1].set_title('Feature Space by Direction Class')
        axes[1].legend()
        axes[1].set_xlabel('t-SNE Component 1')
        axes[1].set_ylabel('t-SNE Component 2')

        plt.tight_layout()
        plt.savefig(os.path.join(LOG_PATH, 'feature_space.png'))
        plt.show()

    def plot_confidence_calibration(self, results):
        """
        绘制置信度校准曲线
        """
        from sklearn.calibration import calibration_curve

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 距离置信度校准
        dist_probs = results.get('dist_probs', None)
        if dist_probs is not None:
            prob_true, prob_pred = calibration_curve(
                results['dist_true'],
                dist_probs.max(axis=1),
                n_bins=10
            )

            axes[0].plot(prob_pred, prob_true, marker='o', label='Distance')
            axes[0].plot([0, 1], [0, 1], 'k--', label='Perfect')
            axes[0].set_xlabel('Mean Predicted Probability')
            axes[0].set_ylabel('Fraction of Positives')
            axes[0].set_title('Calibration Curve - Distance')
            axes[0].legend()

        # 方位置信度校准
        dir_probs = results.get('dir_probs', None)
        if dir_probs is not None:
            prob_true, prob_pred = calibration_curve(
                results['dir_true'],
                dir_probs.max(axis=1),
                n_bins=10
            )

            axes[1].plot(prob_pred, prob_true, marker='o', label='Direction')
            axes[1].plot([0, 1], [0, 1], 'k--', label='Perfect')
            axes[1].set_xlabel('Mean Predicted Probability')
            axes[1].set_ylabel('Fraction of Positives')
            axes[1].set_title('Calibration Curve - Direction')
            axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(LOG_PATH, 'calibration_curve.png'))
        plt.show()

    def plot_error_analysis(self, results):
        """
        错误分析：分析哪些样本被错误分类
        """
        dist_pred = results['dist_pred']
        dist_true = results['dist_true']
        dir_pred = results['dir_pred']
        dir_true = results['dir_true']
        confidence = results['confidence']

        # 找出错误样本
        dist_errors = dist_pred != dist_true
        dir_errors = dir_pred != dir_true
        both_correct = ~dist_errors & ~dir_errors

        print(f"距离错误样本数: {dist_errors.sum()}")
        print(f"方位错误样本数: {dir_errors.sum()}")
        print(f"两者都正确样本数: {both_correct.sum()}")

        # 分析错误样本的置信度分布
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # 正确样本的置信度
        axes[0].hist(confidence[both_correct], bins=20, alpha=0.7, label='Both Correct')
        axes[0].set_xlabel('Confidence')
        axes[0].set_ylabel('Count')
        axes[0].set_title('Confidence - Correct Samples')
        axes[0].legend()

        # 距离错误的置信度
        axes[1].hist(confidence[dist_errors], bins=20, alpha=0.7, color='red', label='Distance Errors')
        axes[1].set_xlabel('Confidence')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Confidence - Distance Errors')
        axes[1].legend()

        # 方位错误的置信度
        axes[2].hist(confidence[dir_errors], bins=20, alpha=0.7, color='orange', label='Direction Errors')
        axes[2].set_xlabel('Confidence')
        axes[2].set_ylabel('Count')
        axes[2].set_title('Confidence - Direction Errors')
        axes[2].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(LOG_PATH, 'error_analysis.png'))
        plt.show()