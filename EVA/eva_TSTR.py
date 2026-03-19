import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import pandas as pd
import os
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from scipy.stats import wasserstein_distance
from scipy.linalg import sqrtm
from dtaidistance import dtw_ndim
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 0. 核心配置 & 模型定义
# ==========================================
class Config:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.lr = 1e-3
        self.batch_size = 128
        self.eva_epoch = 20        # 评估训练轮数
        
        self.lstm_hidden = 64
        self.fc_hidden = 64
        self.num_layers = 2
        self.dropout = 0.2
        
        # FD001/FD002/FD004 敏感传感器索引 (14个)
        self.feature_indices = [1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20]

# 通用 LSTM 模型
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers, dropout):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.gap = nn.AdaptiveAvgPool1d(1) # Global Average Pooling
        
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        # x: [Batch, Seq, Feat]
        out, _ = self.lstm(x) 
        out = out.permute(0, 2, 1) # -> [Batch, Hidden, Seq]
        out = self.gap(out).squeeze(2) # -> [Batch, Hidden]
        return self.regressor(out)

# ==========================================
# 1. 判别性评价 (Discriminative Score)
# ==========================================
def evaluate_discriminative_score(config, real_data, fake_data):
    """训练二分类器区分 Real(0) vs Fake(1)"""
    print("\n[Metric 1] Calculating Discriminative Score...")
    
    real_label = torch.zeros(len(real_data), 1)
    fake_label = torch.ones(len(fake_data), 1)
    
    data = torch.cat([real_data, fake_data], dim=0)
    labels = torch.cat([real_label, fake_label], dim=0)
    
    dataset = TensorDataset(data, labels)
    train_size = int(0.8 * len(dataset))
    train_ds, test_ds = random_split(dataset, [train_size, len(dataset) - train_size])
    
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False)
    
    model = LSTMModel(input_size=real_data.shape[2], hidden_size=config.lstm_hidden, 
                      output_size=1, num_layers=config.num_layers, dropout=config.dropout).to(config.device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.BCEWithLogitsLoss()
    
    for epoch in range(config.eva_epoch):
        model.train()
        for x, y in train_loader:
            x, y = x.to(config.device), y.to(config.device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(config.device), y.to(config.device)
            logits = model(x)
            preds = (torch.sigmoid(logits) > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            
    acc = accuracy_score(all_labels, all_preds)
    score = abs(0.5 - acc) # 越接近0越好
    print(f"-> Discriminator Acc: {acc:.4f} (Ideal: 0.5)")
    print(f"-> Discriminative Score: {score:.4f} (Lower is better)")
    return score

# ==========================================
# 2. 预测性评价 (Predictive Score - 自回归 TSTR)
# ==========================================
def evaluate_predictive_score(config, real_test_data, fake_train_data):
    """
    TSTR: 在 Fake 数据上训练，在 Real 数据上测试。
    任务：自回归预测，使用前 Seq-1 步的特征预测最后 1 步的特征。
    """
    print("\n[Metric 2] Calculating Predictive Score (Next-step TSTR)...")
    
    # 构建序列预测任务 X: [:-1], Y: [-1]
    X_train = fake_train_data[:, :-1, :]
    Y_train = fake_train_data[:, -1, :]
    
    X_test = real_test_data[:, :-1, :]
    Y_test = real_test_data[:, -1, :]
    
    train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, Y_test), batch_size=config.batch_size, shuffle=False)
    
    num_features = fake_train_data.shape[2]
    model = LSTMModel(input_size=num_features, hidden_size=config.lstm_hidden, 
                      output_size=num_features, num_layers=config.num_layers, 
                      dropout=config.dropout).to(config.device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.MSELoss()
    
    for epoch in range(config.eva_epoch):
        model.train()
        for x, y in train_loader:
            x, y = x.to(config.device), y.to(config.device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            
    model.eval()
    preds_list, targets_list = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(config.device), y.to(config.device)
            pred = model(x)
            preds_list.append(pred.cpu().numpy())
            targets_list.append(y.cpu().numpy())
            
    preds_np = np.concatenate(preds_list, axis=0)
    targets_np = np.concatenate(targets_list, axis=0)
    rmse = np.sqrt(mean_squared_error(targets_np, preds_np))
    
    print(f"-> Predictive RMSE (Next-step): {rmse:.4f} (Lower is better)")
    return rmse

# ==========================================
# 3. 统计与几何距离评价
# ==========================================
def evaluate_statistical_geometric(real_data, fake_data, n_samples=100):
    """计算统计距离 (Wasserstein, FID-like) 和 几何距离 (DTW)"""
    print(f"\n[Metric 3 & 4] Calculating Statistical & Geometric Metrics...")
    
    r_np = real_data.cpu().numpy()
    f_np = fake_data.cpu().numpy()
    
    # 展平数据用于计算分布距离
    r_flat = r_np.reshape(-1, r_np.shape[-1])
    f_flat = f_np.reshape(-1, f_np.shape[-1])
    
    # 1. Wasserstein Distance
    wd_list = [wasserstein_distance(r_flat[:, i], f_flat[:, i]) for i in range(r_flat.shape[1])]
    avg_wd = np.mean(wd_list)
    
    # 2. Frechet Distance
    mu1, sigma1 = np.mean(r_flat, axis=0), np.cov(r_flat, rowvar=False)
    mu2, sigma2 = np.mean(f_flat, axis=0), np.cov(f_flat, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean): 
        covmean = covmean.real
    fid_score = np.sqrt(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))
    
    # 3. DTW Distance (防崩溃采样)
    actual_samples = min(len(r_np), len(f_np), n_samples)
    print(f"   (Sampling {actual_samples} sequences for DTW to save time)")
    idx = np.random.choice(min(len(r_np), len(f_np)), actual_samples, replace=False)
    r_sample, f_sample = r_np[idx], f_np[idx]
    
    dtw_list = [dtw_ndim.distance(r_sample[i], f_sample[i]) for i in range(actual_samples)]
    avg_dtw = np.mean(dtw_list)

    print(f"-> Average Wasserstein Dist: {avg_wd:.4f}")
    print(f"-> Frechet Distance (FID):   {fid_score:.4f}")
    print(f"-> Average DTW Distance:     {avg_dtw:.4f}")
    
    return avg_wd, fid_score, avg_dtw

# ==========================================
# 4. 数据加载与智能归一化处理
# ==========================================
def load_and_preprocess_data(real_path, syn_path, config):
    # --- A. 加载 Synthetic ---
    syn_pack = np.load(syn_path, allow_pickle=True)
    if isinstance(syn_pack, np.ndarray):
        syn_data = syn_pack
    else:
        syn_key = 'data' if 'data' in syn_pack else list(syn_pack.keys())[0]
        syn_data = syn_pack[syn_key]
    
    if syn_data.ndim == 3 and syn_data.shape[1] in [14, 21] and syn_data.shape[2] > 21:
        syn_data = syn_data.transpose(0, 2, 1)

    # --- B. 加载 Real ---
    df = pd.read_csv(real_path, sep=r'\s+', header=None)
    real_raw = df.iloc[:, 5:26].values if df.shape[1] >= 26 else df.values
    
    seq_len = syn_data.shape[1]
    real_seqs = [real_raw[i : i + seq_len] for i in range(0, len(real_raw) - seq_len + 1, seq_len)]
    real_data = np.array(real_seqs)

    # --- C. 特征对齐 ---
    if syn_data.shape[2] == 21:
        syn_data = syn_data[:, :, config.feature_indices]
        real_data = real_data[:, :, config.feature_indices]
    elif syn_data.shape[2] == 14:
        real_data = real_data[:, :, config.feature_indices]
        
    print(f"-> Raw Data Loaded. Real: {real_data.shape}, Syn: {syn_data.shape}")

    # --- D. 内部归一化 (为深度学习模型准备) ---
    # 利用真实数据 Fit 归一化器，然后 Transform 真实和合成数据
    scaler = StandardScaler()
    
    # 转换形状用于拟合: (N, Seq, Feat) -> (N*Seq, Feat)
    N_r, S_r, F = real_data.shape
    N_s, S_s, _ = syn_data.shape
    
    real_flat = real_data.reshape(-1, F)
    syn_flat = syn_data.reshape(-1, F)
    
    real_scaled_flat = scaler.fit_transform(real_flat)
    syn_scaled_flat = scaler.transform(syn_flat)
    
    # 还原形状
    real_scaled = real_scaled_flat.reshape(N_r, S_r, F)
    syn_scaled = syn_scaled_flat.reshape(N_s, S_s, F)
    
    print("-> Data Standardized (Z-score) internally for stable training.")
    
    return torch.from_numpy(real_scaled).float(), torch.from_numpy(syn_scaled).float()


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import os

# 设置绘图风格
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

def evaluate_multivariate_timeseries_visual(real_data, syn_data, feature_names=None, save_prefix='FD001'):
    """
    专门针对 3D 时序数据 (Batch, Seq, Feature) 的可视化诊断
    real_data: Tensor or Numpy array (N, Seq, Feat)
    syn_data: Tensor or Numpy array (M, Seq, Feat)
    """
    print("\n[Visual Debugging] Generating diagnostic plots...")
    
    # 转为 numpy
    if hasattr(real_data, 'cpu'): real_data = real_data.cpu().numpy()
    if hasattr(syn_data, 'cpu'): syn_data = syn_data.cpu().numpy()
        
    N_r, Seq, D = real_data.shape
    N_s, _, _ = syn_data.shape
    
    if feature_names is None:
        feature_names = [f'S_{i+1}' for i in range(D)] # 传感器名称

    # ---------------------------------------------------------
    # 0. 【新增】时序轨迹走势对比 (排查 DTW 巨大的原因)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    fig.suptitle("Time-Series Trajectory Comparison (Random Samples)", fontsize=16)
    
    # 随机抽样 5 条真实曲线和 5 条生成曲线
    sample_r = np.random.choice(N_r, 5, replace=False)
    sample_s = np.random.choice(N_s, 5, replace=False)
    
    # 画前 6 个传感器的轨迹
    for i, ax in enumerate(axes.flatten()):
        if i >= D: break
        # 画真实序列 (蓝色实线)
        for idx in sample_r:
            ax.plot(real_data[idx, :, i], color='blue', alpha=0.5, linewidth=1.5, 
                    label='Real' if idx == sample_r[0] else "")
        # 画生成序列 (红色虚线)
        for idx in sample_s:
            ax.plot(syn_data[idx, :, i], color='red', alpha=0.5, linewidth=1.5, linestyle='--', 
                    label='Syn' if idx == sample_s[0] else "")
        ax.set_title(f"Feature: {feature_names[i]}")
        if i == 0: ax.legend()
        
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_Trajectory_Comparison.png', dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # 以下为适配 3D 数据的“三板斧”：需要先将数据展平为 (N*Seq, Feat)
    # ---------------------------------------------------------
    real_flat = real_data.reshape(-1, D)
    syn_flat = syn_data.reshape(-1, D)

    # 1. 相关性矩阵对比
    corr_real = np.nan_to_num(np.corrcoef(real_flat.T))
    corr_syn = np.nan_to_num(np.corrcoef(syn_flat.T))
    
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    sns.heatmap(corr_real, ax=ax[0], cmap='coolwarm', vmin=-1, vmax=1)
    ax[0].set_title("Real Data Correlation")
    
    sns.heatmap(corr_syn, ax=ax[1], cmap='coolwarm', vmin=-1, vmax=1)
    ax[1].set_title("Synthetic Data Correlation")
    
    diff = np.abs(corr_real - corr_syn)
    sns.heatmap(diff, ax=ax[2], cmap='Reds', vmin=0, vmax=0.5)
    ax[2].set_title(f"Difference (Frobenius: {np.linalg.norm(diff):.4f})")
    
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_Correlation_Comparison.png', dpi=300)
    plt.close()
    
    # 2. 逐特征分布对比 (KDE) - 排查 Wasserstein 距离高的原因
    selected_feats = np.random.choice(range(D), min(D, 4), replace=False)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    
    # 采样 5000 个点画分布
    idx_r = np.random.choice(len(real_flat), min(len(real_flat), 5000), replace=False)
    idx_s = np.random.choice(len(syn_flat), min(len(syn_flat), 5000), replace=False)
    
    for i, feat_idx in enumerate(selected_feats):
        sns.kdeplot(real_flat[idx_r, feat_idx], ax=axes[i], color='blue', label='Real', fill=True, alpha=0.1)
        sns.kdeplot(syn_flat[idx_s, feat_idx], ax=axes[i], color='red', label='Syn', linestyle='--')
        axes[i].set_title(f"Dist of {feature_names[feat_idx]}")
        if i == 0: axes[i].legend()
        
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_KDE_Comparison.png', dpi=300)
    plt.close()

    # 3. t-SNE 可视化 (降维分布对比)
    print("   -> Calculating t-SNE (Sampled points)...")
    num_samples = min(len(real_flat), len(syn_flat), 1500) # 3D 数据点多，适当增加采样
    idx_real = np.random.choice(len(real_flat), num_samples, replace=False)
    idx_syn = np.random.choice(len(syn_flat), num_samples, replace=False)
    
    X_combined = np.concatenate([real_flat[idx_real], syn_flat[idx_syn]], axis=0)
    labels = np.concatenate([['Real'] * num_samples, ['Synthetic'] * num_samples])
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    X_emb = tsne.fit_transform(X_combined)
    
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_emb[:,0], y=X_emb[:,1], hue=labels, 
                    palette={'Real':'blue', 'Synthetic':'red'}, 
                    alpha=0.5, s=15, edgecolor=None)
    plt.legend(title='Data Source')
    plt.title(f"t-SNE Comparison (Flattened 3D Data)")
    plt.savefig(f'{save_prefix}_TSNE.png', dpi=300)
    plt.close()
    
    print(f"   -> Visualizations saved as {save_prefix}_*.png")


# ==========================================
# 主程序
# ==========================================
if __name__ == '__main__':
    cfg = Config()
    
    # 配置路径
    name_cong_dataset = 'FD002'
    REAL_PATH = rf'data/test_{name_cong_dataset}.txt'
    FAKE_PATH = rf'E:\CMPASS\AGitHub\MC-CMSDM-Compared-CMAPSS\RTX3080Ti217\syn_fd002.npz'
    
    print("="*50)
    print(f" STARTING EVALUATION: {name_cong_dataset} ".center(50, "="))
    print(f" Device in use: {cfg.device}")
    print("="*50)
    
    try:
        if not os.path.exists(FAKE_PATH):
            raise FileNotFoundError(f"Synthetic file not found: {FAKE_PATH}")
            
        # 1. 加载并标准化数据
        real_data, fake_data = load_and_preprocess_data(REAL_PATH, FAKE_PATH, cfg)
        
        # 2. 判别性评价 (Discriminative)
        disc_score = evaluate_discriminative_score(cfg, real_data, fake_data)
        
        # 3. 统计与几何评价 (Distances)
        wd_val, fd_val, dtw_val = evaluate_statistical_geometric(real_data, fake_data, n_samples=100)
        
        # 4. 预测性评价 (Predictive)
        rmse_val = evaluate_predictive_score(cfg, real_data, fake_data)
        
        # 5. 打印最终报告
        print("\n" + "="*50)
        print(f" FINAL REPORT: {name_cong_dataset} ".center(50, "="))
        print(f" 1. Discriminative Score: {disc_score:.4f} (Ideal: 0.0)")
        print(f" 2. Predictive RMSE:      {rmse_val:.4f} (Lower is better)")
        print(f" 3. Wasserstein Dist:     {wd_val:.4f}")
        print(f" 4. Frechet Distance:     {fd_val:.4f}")
        print(f" 5. Average DTW:          {dtw_val:.4f}")
        print("="*50)
        
        evaluate_multivariate_timeseries_visual(real_data, fake_data, save_prefix=name_cong_dataset)
    
    except Exception as e:
        print(f"\n[ERROR] Evaluation interrupted: {e}")
        import traceback
        traceback.print_exc()