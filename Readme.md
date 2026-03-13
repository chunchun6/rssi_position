# 说明

环境安装

将采集的原始数据（CSV格式）放在 `./data/raw/` 目录下。

数据预处理 + 训练 + 评估

python main.py --mode all

或分步运行

python main.py --mode preprocess
python main.py --mode train --epochs 100 --batch_size 64
python main.py --mode evaluate

自定义训练

修改参数    python main.py --mode train --epochs 200 --lr 0.0005 --batch_size 32