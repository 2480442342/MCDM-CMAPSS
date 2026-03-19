import argparse
import torch

# FD002 数据集列定义
# 原始列: id, cycle, setting1, setting2, setting3, s1...s21
feature_columns = [f's{i}' for i in range(1, 22)]  # s1 - s21 (21维)
settings_columns = ['cycle', 'setting1', 'setting2', 'setting3'] # (4维)

arg_parser = argparse.ArgumentParser(description='FD002 Diffusion Model')

# 1. 核心架构参数
arch_group = arg_parser.add_argument_group('arch', 'Model Architecture')
arch_group.add_argument('--model_name', type=str, default='U-DiT-FD002')
arch_group.add_argument('--hidden', type=int, default=32, help='Base hidden dimension for U-DiT')
arch_group.add_argument('--dim_mults', type=tuple, default=(1, 2, 4), help='Channel multipliers')

# 2. 数据与维度参数 (自动适配 FD002)
col_group = arg_parser.add_argument_group('columns', 'Data Columns')
col_group.add_argument('--feature_columns', default=feature_columns)
col_group.add_argument('--settings_columns', default=settings_columns)
col_group.add_argument('--input_size', default=21, type=int, help='Input features (Sensors)')
col_group.add_argument('--output_size', default=4, type=int, help='Condition dim (Settings)')
col_group.add_argument('--window_size', default=64, type=int, help='Sequence Length')

# 3. 训练参数
optim_group = arg_parser.add_argument_group('optimization', 'Training Settings')
optim_group.add_argument('--epoch', default=200, type=int)
optim_group.add_argument('--batch_size', default=64, type=int) # 显存够可调大
optim_group.add_argument('--lr', default=1e-4, type=float)
optim_group.add_argument('--grad_clip', default=1.0, type=float)
optim_group.add_argument('--loss_type', default='mse', choices=['mse', 'l1'])
optim_group.add_argument('--sample_type', default='euler', choices=['euler', 'heun'])
optim_group.add_argument('--multiplier', default=2.5, type=float, help='Warmup multiplier')

# 4. Diffusion 参数
arg_parser.add_argument('--T', default=1000, type=int, help='Not used in Rectified Flow but kept for compatibility')
arg_parser.add_argument('--w', default=1.5, type=float, help='CFG Scale (Conditioning strength)')
arg_parser.add_argument('--dropout', default=0.1, type=float, help='Label dropout prob for CFG training')

# 5. 路径与设备
arg_parser.add_argument('--dataset', default='FD001', type=str)
arg_parser.add_argument('--state', default='train', choices=['train', 'sample'])
arg_parser.add_argument('--device', default=torch.device('cuda' if torch.cuda.is_available() else 'cpu'), type=str)
# 路径将在 MainCondition.py 中动态生成，这里只给默认占位
arg_parser.add_argument('--model_path', default='./weights/best_fd002.pth', type=str)
arg_parser.add_argument('--syndata_path', default='./weights/syn_fd002.npz', type=str)

args = arg_parser.parse_args()