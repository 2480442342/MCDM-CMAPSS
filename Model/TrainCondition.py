import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import wandb
import os

from Model.DiffusionCondition import RectifiedFlowTrainer, RectifiedFlowSampler
from Model.UDiT import U_DiT
from Scheduler import GradualWarmupScheduler

def train(args, train_data, train_label):
    device = args.device
    
    # [SHAPE MONITOR] 确保输入是 (Batch, Seq_Len, Features)
    print(f"\n[SHAPE MONITOR] DataLoader Input: {train_data.shape}")
    
    # 数据集准备: Rectified Flow 通常在 Model 内部处理 (B, C, L)
    # 我们先保持 (B, L, C) 放入 DataLoader，取出来后再 permute
    train_dataset = TensorDataset(train_data, train_label)
    dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    # 初始化模型
    net_model = U_DiT(
        dim=args.hidden,
        dim_mults=args.dim_mults,
        channels=args.input_size,    # 21
        num_classes=args.output_size # 4
    ).to(device)

    optimizer = optim.AdamW(net_model.parameters(), lr=args.lr, weight_decay=1e-4)
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch)
    warmup_scheduler = GradualWarmupScheduler(optimizer, multiplier=args.multiplier, warm_epoch=5, after_scheduler=cosine_scheduler)
    
    # 训练器
    trainer = RectifiedFlowTrainer(net_model, label_drop_prob=args.dropout).to(device)

    print(f"Start Training on {device}...")
    
    for e in range(args.epoch):
        net_model.train()
        epoch_loss = []
        
        with tqdm(dataloader, dynamic_ncols=True, desc=f"Epoch {e+1}") as pbar:
            for x, y in pbar:
                x, y = x.to(device), y.to(device)
                
                # [SHAPE MONITOR] 仅在第一轮打印
                if e == 0 and len(epoch_loss) == 0:
                     print(f"[SHAPE MONITOR] Before Permute: {x.shape}")
                
                # 关键：转置为 (Batch, Channels, Length)
                if x.ndim == 3 and x.shape[-1] == args.input_size:
                    x = x.permute(0, 2, 1)
                
                optimizer.zero_grad()
                loss = trainer(x, y) # y 是 condition
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_model.parameters(), args.grad_clip)
                optimizer.step()
                
                epoch_loss.append(loss.item())
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        warmup_scheduler.step()
        avg_loss = np.mean(epoch_loss)
        if e % 10 == 0:
            print(f"Epoch {e}: Loss {avg_loss:.5f}")
            torch.save(net_model.state_dict(), args.model_path)

    torch.save(net_model.state_dict(), args.model_path)
    print("Training Finished.")
    
    # 自动开始采样
    sample(args, train_label[:100]) # 采样前100个作为示例

def sample(args, cond_labels):
    print("\n[Sampling] Starting...")
    device = args.device
    
    # 加载模型
    net_model = U_DiT(dim=args.hidden, channels=args.input_size, num_classes=args.output_size).to(device)
    net_model.load_state_dict(torch.load(args.model_path, map_location=device))
    net_model.eval()
    
    sampler = RectifiedFlowSampler(net_model).to(device)
    
    # 构造噪声 (Batch, Channels, Length)
    # cond_labels 如果是 DataLoader 出来的，可能是 (B, L, Cond_Dim)，我们取最后一个时间步或平均
    if cond_labels.ndim == 3:
        cond_labels = cond_labels[:, -1, :] # (B, 4)
    
    n_samples = cond_labels.shape[0]
    noisy = torch.randn(n_samples, args.input_size, args.window_size).to(device)
    
    print(f"[SHAPE MONITOR] Sampling Noise: {noisy.shape}, Cond: {cond_labels.shape}")
    
    # 采样
    generated = sampler(noisy, cond_labels.to(device), steps=50, cfg_scale=args.w)
    generated = generated.cpu().numpy() # (B, C, L)
    
    # 反归一化
    # generated: (B, 21, 30)
    # std_normal: (21,) -> reshape to (1, 21, 1)
    std = args.std_normal.reshape(1, -1, 1)
    mean = args.mean_normal.reshape(1, -1, 1)
    
    denorm_data = generated * std + mean
    # 转回 (B, L, C) 以便查看
    denorm_data = np.transpose(denorm_data, (0, 2, 1))
    
    print(f"Saved generated data to {args.syndata_path} (Shape: {denorm_data.shape})")
    np.savez(args.syndata_path, data=denorm_data, label=cond_labels.cpu().numpy())
    return denorm_data