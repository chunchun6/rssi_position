"""
评估脚本：测试模型性能
"""
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json

from config import *
from model import MultiTaskLSTM
from dataset import create_data_loaders


class Evaluator:
    """评估器类"""

    def __init__(self, model, test_loader, device=DEVICE):
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device

    def evaluate(self):
        """完整评估"""
        self.model.eval()

        all_dist_pred = []
        all_dist_true = []
        all_dir_pred = []
        all_dir_true = []
        all_conf = []
        all_features = []

        with torch.no_grad():
            for X, y_dist, y_dir, conf in self.test_loader:
                X = X.to(self.device)
                X = X.unsqueeze(1).repeat(1, WINDOW_SIZE, 1)

                outputs = self.model(X)

                dist_pred = outputs['distance_logits'].argmax(dim=1).cpu().numpy()
                dir_pred = outputs['direction_logits'].argmax(dim=1).cpu().numpy()

                all_dist_pred.extend(dist_pred)
                all_dist_true.extend(y_dist.numpy())
                all_dir_pred.extend(dir_pred)
                all_dir_true.extend(y_dir.numpy())
                all_conf.extend(conf.numpy())
                all_features.extend(outputs['fused_features'].cpu().numpy())

        # 转换为numpy数组
        all_dist_pred = np.array(all_dist_pred)
        all_dist_true = np.array(all_dist_true)
        all_dir_pred = np.array(all_dir_pred)
        all_dir_true = np.array(all_dir_true)
        all_conf = np.array(all_conf)
        all_features = np.array(all_features)

        # 计算准确率
        dist_acc = np.mean(all_dist_pred == all_dist_true)
        dir_acc = np.mean(all_dir_pred == all_dir_true)

        print(f"\n=== 评估结果 ===")
        print(f"距离分类准确率: {dist_acc:.4f} ({dist_acc * 100:.2f}%)")
        print(f"方位分类准确率: {dir_acc:.4f} ({dir_acc * 100:.2f}%)")

        # 按置信度分层评估
        for threshold in [0.5, 0.7, 0.9]:
            mask = all_conf >= threshold
            if mask.sum() > 0:
                dist_acc_high = np.mean(all_dist_pred[mask] == all_dist_true[mask])
                dir_acc_high = np.mean(all_dir_pred[mask] == all_dir_true[mask])
                print(f"\n置信度 >= {threshold} (样本数: {mask.sum()})")
                print(f"  距离准确率: {dist_acc_high:.4f}")
                print(f"  方位准确率: {dir_acc_high:.4f}")

        return {
            'dist_acc': dist_acc,
            'dir_acc': dir_acc,
            'dist_pred': all_dist_pred,
            'dist_true': all_dist_true,
            'dir_pred': all_dir_pred,
            'dir_true': all_dir_true,
            'confidence': all_conf,
            'features': all_features
        }

    def plot_confusion_matrices(self, results):
        """绘制混淆矩阵"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 距离混淆矩阵
        dist_cm = confusion_matrix(results['dist_true'], results['dist_pred'])
        sns.heatmap(dist_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                    xticklabels=['近', '中', '远'],
                    yticklabels=['近', '中', '远'])
        axes[0].set_title('Distance Classification Confusion Matrix')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('True')

        # 方位混淆矩阵
        dir_cm = confusion_matrix(results['dir_true'], results['dir_pred'])
        sns.heatmap(dir_cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                    xticklabels=['前', '右', '后', '左'],
                    yticklabels=['前', '右', '后', '左'])
        axes[1].set_title('Direction Classification Confusion Matrix')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('True')

        plt.tight_layout()
        plt.savefig(os.path.join(LOG_PATH, 'confusion_matrices.png'))
        plt.show()

    def print_classification_reports(self, results):
        """打印分类报告"""
        print("\n=== 距离分类报告 ===")
        print(classification_report(
            results['dist_true'],
            results['dist_pred'],
            target_names=['近', '中', '远']
        ))

        print("\n=== 方位分类报告 ===")
        print(classification_report(
            results['dir_true'],
            results['dir_pred'],
            target_names=['前', '右', '后', '左']
        ))


def main():
    """主评估函数"""
    # 加载测试数据
    data_path = os.path.join(PROCESSED_DATA_PATH, 'processed_data.pkl')
    _, _, test_loader, _ = create_data_loaders(data_path)

    # 加载模型
    model = MultiTaskLSTM()
    checkpoint = torch.load(os.path.join(MODEL_SAVE_PATH, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"模型加载成功，验证损失: {checkpoint['val_loss']:.4f}")

    # 评估
    evaluator = Evaluator(model, test_loader)
    results = evaluator.evaluate()

    # 可视化
    evaluator.plot_confusion_matrices(results)
    evaluator.print_classification_reports(results)

    return results


if __name__ == "__main__":
    results = main()