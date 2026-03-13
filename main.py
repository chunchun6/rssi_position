"""
主程序入口：整合所有模块
"""
import argparse
import os
import torch

from config import *
from data_preprocessing import DataPreprocessor
from dataset import create_data_loaders
from model import MultiTaskLSTM
from train import Trainer, CombinedLoss
from evaluate import Evaluator
from utils import set_seed, Logger


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='多任务学习位置估计系统')

    parser.add_argument('--mode', type=str, default='train',
                        choices=['preprocess', 'train', 'evaluate', 'all'],
                        help='运行模式')

    parser.add_argument('--data_path', type=str, default=RAW_DATA_PATH,
                        help='原始数据路径')

    parser.add_argument('--processed_path', type=str, default=PROCESSED_DATA_PATH,
                        help='预处理数据保存路径')

    parser.add_argument('--model_path', type=str, default=MODEL_SAVE_PATH,
                        help='模型保存路径')

    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE,
                        help='批次大小')

    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS,
                        help='训练轮数')

    parser.add_argument('--lr', type=float, default=LEARNING_RATE,
                        help='学习率')

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    # 设置随机种子
    set_seed(SEED)

    # 创建日志器
    logger = Logger(LOG_PATH)
    logger.log(f"启动程序，模式: {args.mode}")
    logger.log(f"使用设备: {DEVICE}")

    # ========== 数据预处理 ==========
    if args.mode in ['preprocess', 'all']:
        logger.log("开始数据预处理...")
        preprocessor = DataPreprocessor(args.data_path, args.processed_path)
        preprocessor.process_all_files()
        logger.log("数据预处理完成")

    # ========== 训练 ==========
    if args.mode in ['train', 'all']:
        logger.log("开始训练...")

        # 创建数据加载器
        data_file = os.path.join(args.processed_path, 'processed_data.pkl')
        train_loader, val_loader, test_loader, scaler = create_data_loaders(
            data_file, batch_size=args.batch_size
        )

        # 创建模型
        model = MultiTaskLSTM()
        logger.log(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

        # 创建损失函数
        loss_fn = CombinedLoss()

        # 创建优化器
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        # 学习率调度器
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )

        # 创建训练器
        trainer = Trainer(model, train_loader, val_loader, loss_fn,
                          optimizer, scheduler)

        # 开始训练
        history = trainer.train(args.epochs)

        # 绘制训练历史
        trainer.plot_history()

        logger.log("训练完成")

    # ========== 评估 ==========
    if args.mode in ['evaluate', 'all']:
        logger.log("开始评估...")

        # 加载测试数据
        data_file = os.path.join(args.processed_path, 'processed_data.pkl')
        _, _, test_loader, _ = create_data_loaders(data_file)

        # 加载模型
        model = MultiTaskLSTM()
        checkpoint_path = os.path.join(args.model_path, 'best_model.pth')
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.log(f"模型加载成功，验证损失: {checkpoint['val_loss']:.4f}")
        else:
            logger.log(f"错误: 模型文件不存在 {checkpoint_path}")
            return

        # 评估
        evaluator = Evaluator(model, test_loader)
        results = evaluator.evaluate()

        # 可视化
        evaluator.plot_confusion_matrices(results)
        evaluator.print_classification_reports(results)

        logger.log("评估完成")

    logger.log("程序运行完成")


if __name__ == "__main__":
    main()