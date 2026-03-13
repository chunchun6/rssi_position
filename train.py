"""
训练脚本：多任务LSTM模型训练
"""
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import os
import time
import json
from tqdm import tqdm
import matplotlib.pyplot as plt

from config import *
from model import MultiTaskLSTM
from loss import CombinedLoss
from dataset import create_data_loaders


class Trainer:
    """训练器类"""

    def __init__(self, model, train_loader, val_loader, loss_fn,
                 optimizer, scheduler=None, device=DEVICE):

        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_dist_acc': [],
            'val_dist_acc': [],
            'train_dir_acc': [],
            'val_dir_acc': [],
            'learning_rate': []
        }

        # 早停相关
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.best_model_state = None

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        total_dist_correct = 0
        total_dir_correct = 0
        total_samples = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1} [Train]")

        for batch_idx, (X, y_dist, y_dir, conf) in enumerate(pbar):
            # 移动到设备
            X = X.to(self.device)
            y_dist = y_dist.to(self.device)
            y_dir = y_dir.to(self.device)
            conf = conf.to(self.device)

            # 重塑输入为 (batch_size, seq_len, input_dim)
            # 注意：我们的特征是窗口统计值，不是时间序列
            # 这里简单扩展一维作为序列
            X = X.unsqueeze(1).repeat(1, WINDOW_SIZE, 1)  # (batch, seq_len, input_dim)

            # 前向传播
            outputs = self.model(X)

            # 准备目标
            targets = {
                'distance': y_dist,
                'direction': y_dir,
                'confidence': conf
            }

            # 物理输入（简化）
            physics_inputs = {
                'rssi_observed': X[:, -1, 0]  # 取最后一个时间步的RSSI
            }

            # 历史信息（简化）
            history = None
            if batch_idx > 0 and hasattr(self, 'prev_features'):
                history = {'prev_features': self.prev_features}

            # 计算损失
            loss, loss_components = self.loss_fn(outputs, targets, physics_inputs, history, epoch)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # 保存当前特征用于下一个批次
            self.prev_features = outputs['fused_features'].detach()

            # 统计
            total_loss += loss.item() * X.size(0)

            # 计算准确率
            dist_pred = outputs['distance_logits'].argmax(dim=1)
            dir_pred = outputs['direction_logits'].argmax(dim=1)

            total_dist_correct += (dist_pred == y_dist).sum().item()
            total_dir_correct += (dir_pred == y_dir).sum().item()
            total_samples += X.size(0)

            # 更新进度条
            pbar.set_postfix({
                'loss': loss.item(),
                'dist_acc': f"{total_dist_correct / total_samples:.3f}",
                'dir_acc': f"{total_dir_correct / total_samples:.3f}"
            })

        # 计算epoch平均
        avg_loss = total_loss / total_samples
        dist_acc = total_dist_correct / total_samples
        dir_acc = total_dir_correct / total_samples

        return avg_loss, dist_acc, dir_acc

    def validate(self, epoch):
        """验证"""
        self.model.eval()
        total_loss = 0
        total_dist_correct = 0
        total_dir_correct = 0
        total_samples = 0

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {epoch + 1} [Val]")

            for X, y_dist, y_dir, conf in pbar:
                X = X.to(self.device)
                y_dist = y_dist.to(self.device)
                y_dir = y_dir.to(self.device)
                conf = conf.to(self.device)

                # 重塑输入
                X = X.unsqueeze(1).repeat(1, WINDOW_SIZE, 1)

                # 前向传播
                outputs = self.model(X)

                # 准备目标
                targets = {
                    'distance': y_dist,
                    'direction': y_dir,
                    'confidence': conf
                }

                # 物理输入
                physics_inputs = {
                    'rssi_observed': X[:, -1, 0]
                }

                # 计算损失
                loss, _ = self.loss_fn(outputs, targets, physics_inputs)

                # 统计
                total_loss += loss.item() * X.size(0)

                # 准确率
                dist_pred = outputs['distance_logits'].argmax(dim=1)
                dir_pred = outputs['direction_logits'].argmax(dim=1)

                total_dist_correct += (dist_pred == y_dist).sum().item()
                total_dir_correct += (dir_pred == y_dir).sum().item()
                total_samples += X.size(0)

                pbar.set_postfix({
                    'loss': loss.item(),
                    'dist_acc': f"{total_dist_correct / total_samples:.3f}",
                    'dir_acc': f"{total_dir_correct / total_samples:.3f}"
                })

        avg_loss = total_loss / total_samples
        dist_acc = total_dist_correct / total_samples
        dir_acc = total_dir_correct / total_samples

        return avg_loss, dist_acc, dir_acc

    def train(self, num_epochs=NUM_EPOCHS):
        """完整训练流程"""
        print("开始训练...")
        start_time = time.time()

        for epoch in range(num_epochs):
            # 训练
            train_loss, train_dist_acc, train_dir_acc = self.train_epoch(epoch)

            # 验证
            val_loss, val_dist_acc, val_dir_acc = self.validate(epoch)

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_dist_acc'].append(train_dist_acc)
            self.history['val_dist_acc'].append(val_dist_acc)
            self.history['train_dir_acc'].append(train_dir_acc)
            self.history['val_dir_acc'].append(val_dir_acc)
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])

            # 学习率调整
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # 打印进度
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print(f"  Train - Loss: {train_loss:.4f}, Dist Acc: {train_dist_acc:.4f}, Dir Acc: {train_dir_acc:.4f}")
            print(f"  Val   - Loss: {val_loss:.4f}, Dist Acc: {val_dist_acc:.4f}, Dir Acc: {val_dir_acc:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            # 早停检查
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                self.patience_counter = 0

                # 保存最佳模型
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_dist_acc': val_dist_acc,
                    'val_dir_acc': val_dir_acc,
                }, os.path.join(MODEL_SAVE_PATH, 'best_model.pth'))
                print(f"  ✓ 保存最佳模型 (val_loss: {val_loss:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= EARLY_STOPPING_PATIENCE:
                    print(f"早停于 epoch {epoch + 1}")
                    break

        total_time = time.time() - start_time
        print(f"\n训练完成！总用时: {total_time // 60:.0f}m {total_time % 60:.0f}s")

        # 加载最佳模型
        self.model.load_state_dict(self.best_model_state)

        return self.history

    def plot_history(self):
        """绘制训练历史"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        epochs = range(1, len(self.history['train_loss']) + 1)

        # 损失曲线
        axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', label='Train Loss')
        axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', label='Val Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # 距离准确率
        axes[0, 1].plot(epochs, self.history['train_dist_acc'], 'b-', label='Train Dist Acc')
        axes[0, 1].plot(epochs, self.history['val_dist_acc'], 'r-', label='Val Dist Acc')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Distance Classification Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # 方位准确率
        axes[1, 0].plot(epochs, self.history['train_dir_acc'], 'b-', label='Train Dir Acc')
        axes[1, 0].plot(epochs, self.history['val_dir_acc'], 'r-', label='Val Dir Acc')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title('Direction Classification Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # 学习率
        axes[1, 1].plot(epochs, self.history['learning_rate'], 'g-')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(LOG_PATH, 'training_history.png'))
        plt.show()


def main():
    """主训练函数"""
    # 创建数据加载器
    data_path = os.path.join(PROCESSED_DATA_PATH, 'processed_data.pkl')
    train_loader, val_loader, test_loader, scaler = create_data_loaders(
        data_path, batch_size=BATCH_SIZE
    )

    # 保存标准化器
    import joblib
    joblib.dump(scaler, os.path.join(MODEL_SAVE_PATH, 'scaler.pkl'))

    # 创建模型
    model = MultiTaskLSTM()
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 创建损失函数
    loss_fn = CombinedLoss()

    # 创建优化器
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 学习率调度器
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # 创建训练器
    trainer = Trainer(model, train_loader, val_loader, loss_fn, optimizer, scheduler)

    # 开始训练
    history = trainer.train(NUM_EPOCHS)

    # 绘制训练历史
    trainer.plot_history()

    # 保存最终模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history,
        'config': {
            'input_dim': INPUT_DIM,
            'hidden_dim': HIDDEN_DIM,
            'num_layers': NUM_LAYERS,
            'dropout': DROPOUT
        }
    }, os.path.join(MODEL_SAVE_PATH, 'final_model.pth'))

    print(f"模型已保存到: {MODEL_SAVE_PATH}")

    return trainer


if __name__ == "__main__":
    trainer = main()