import os
import sys
import torch
import numpy as np
import wandb
from args import args
import data.Dataloader as DAPTenMindata
from Model.TrainCondition import train, sample

if __name__ == '__main__':
    # 1. 路径配置 (请确保文件在 data 目录下)
    args.dataset = 'FD004'  # 动态指定数据集
    args.model_path = os.path.join('weights', f'best_{args.dataset.lower()}.pth')
    args.syndata_path = os.path.join('weights', rf'syn_data_test\syn_{args.dataset.lower()}.npz')
    train_path = os.path.join('data', f'train_{args.dataset}.txt')
    test_path = os.path.join('data', f'test_{args.dataset}.txt')

    # 2. 目录创建
    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    
    # 3. 数据加载
    print("Initializing Data Loader for FD002...")
    dataset = DAPTenMindata.DAPTenMindata(
        sequence_length=args.window_size,
        train_path=train_path,
        test_path=test_path
    )
    
    # 4. 动态参数更新
    args.input_size = len(dataset.feature_columns)   # 21
    args.output_size = len(dataset.setting_columns)  # 4
    
    # 传递统计参数 (用于反归一化)
    args.mean_normal = dataset.mean_feat
    args.std_normal = dataset.std_feat
    args.mean_label = dataset.mean_cond
    args.std_label = dataset.std_cond
    
    print(f"Config: Input={args.input_size}, Output={args.output_size}, Window={args.window_size}")
    
    # 5. 获取数据 Tensor
    # DAPTenMindata 已经处理好了 Tensor，直接获取
    train_tensor = dataset.train_features # (N, 30, 21)
    train_label_tensor = dataset.train_labels # (N, 30, 4)
    
    # 训练/采样流程
    if args.state == 'train':
        train(args, train_tensor, train_label_tensor)
        
    elif args.state == 'sample':
        # 获取测试集第一个 ID 的数据进行测试
        test_id = 1
        test_data_dict = dataset.test_data_map.get(test_id)
        if test_data_dict:
            test_lbl = test_data_dict['label']
            sample(args, test_lbl)
        else:
            print(f"No test data found for ID {test_id}")