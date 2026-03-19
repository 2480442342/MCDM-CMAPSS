import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import pandas as pd
import os
import random
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from scipy.stats import wasserstein_distance
from scipy.linalg import sqrtm
from scipy.fft import fft, fftfreq
import statsmodels.api as sm
from dtaidistance import dtw_ndim
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 0. 核心配置 & 工具函数
# ==========================================
class Config:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.seed = 42
        self.lr = 1e-3
        self.batch_size = 128
        self.eva_epoch = 20
        
        self.lstm_hidden = 64
        self.fc_hidden = 64
        self.num_layers = 2
        self.dropout = 0.2
        
        # FD002/FD004 特有配置 (14个敏感传感器)
        self.feature_indices = [1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20]
        self.feature_names = [
            'T24', 'T30', 'T50', 'P30', 'Nf', 'Nc', 'Ps30', 
            'phi', 'NRf', 'NRc', 'BPR', 'htBleed', 'W31', 'W32'
        ]

    def print_config(self):
        print("-" * 50)
        print(" Evaluation Configuration ".center(50, "-"))
        print(f"Device:         {self.device}")
        print(f"Batch Size:     {self.batch_size}")
        print(f"Epochs:         {self.eva_epoch}")
        print(f"Selected Feats: {len(self.feature_indices)} sensors")
        print("-" * 50)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 通用 LSTM 模型
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers, dropout):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        out, _ = self.lstm(x) 
        out = out.permute(0, 2, 1)
        out = self.gap(out).squeeze(2)
        return self.regressor(out)

# ==========================================
# 1. 判别性与预测性评价
# ==========================================
def evaluate_discriminative_score(config, real_data, fake_data):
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
    score = abs(0.5 - acc)
    print(f"-> Discriminator Acc: {acc:.4f} (Ideal: 0.5)")
    return score

def evaluate_predictive_score(config, real_test_data, fake_train_data):
    print("\n[Metric 2] Calculating Predictive Score (Next-step TSTR)...")
    X_train, Y_train = fake_train_data[:, :-1, :], fake_train_data[:, -1, :]
    X_test, Y_test = real_test_data[:, :-1, :], real_test_data[:, -1, :]
    
    train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, Y_test), batch_size=config.batch_size, shuffle=False)
    
    num_features = fake_train_data.shape[2]
    model = LSTMModel(input_size=num_features, hidden_size=config.lstm_hidden, 
                      output_size=num_features, num_layers=config.num_layers, dropout=config.dropout).to(config.device)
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
            preds_list.append(model(x).cpu().numpy())
            targets_list.append(y.cpu().numpy())
            
    rmse = np.sqrt(mean_squared_error(np.concatenate(targets_list), np.concatenate(preds_list)))
    print(f"-> Predictive RMSE: {rmse:.4f} (Lower is better)")
    return rmse

# ==========================================
# 2. 几何与分布距离评价
# ==========================================
def evaluate_statistical_geometric(real_data, fake_data, n_samples=100):
    print(f"\n[Metric 3 & 4] Calculating Statistical & Geometric Metrics...")
    r_np = real_data.cpu().numpy()
    f_np = fake_data.cpu().numpy()
    
    r_flat = r_np.reshape(-1, r_np.shape[-1])
    f_flat = f_np.reshape(-1, f_np.shape[-1])
    
    avg_wd = np.mean([wasserstein_distance(r_flat[:, i], f_flat[:, i]) for i in range(r_flat.shape[1])])
    
    mu1, sigma1 = np.mean(r_flat, axis=0), np.cov(r_flat, rowvar=False)
    mu2, sigma2 = np.mean(f_flat, axis=0), np.cov(f_flat, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean): covmean = covmean.real
    fid_score = np.sqrt(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))
    
    actual_samples = min(len(r_np), len(f_np), n_samples)
    idx = np.random.choice(min(len(r_np), len(f_np)), actual_samples, replace=False)
    avg_dtw = np.mean([dtw_ndim.distance(r_np[idx][i], f_np[idx][i]) for i in range(actual_samples)])

    print(f"-> Average Wasserstein Dist: {avg_wd:.4f}")
    print(f"-> Frechet Distance (FID):   {fid_score:.4f}")
    print(f"-> Average DTW Distance:     {avg_dtw:.4f}")
    return avg_wd, fid_score, avg_dtw

# ==========================================
# 3. 【新增】时间相关性评价 (ACF, FFT, 波动率)
# ==========================================
def evaluate_temporal_consistency(real_data, syn_data, feature_names, save_prefix='FD'):
    print(f"\n[Metric 5] Calculating Temporal Consistency (ACF, FFT, Volatility)...")
    
    r_np = real_data.cpu().numpy()
    f_np = syn_data.cpu().numpy()
    
    N_r, Seq, D = r_np.shape
    N_s, _, _ = f_np.shape
    
    # 随机采样最多 300 条序列求平均，避免计算过慢
    eval_len = min(N_r, N_s, 300)
    idx_r = np.random.choice(N_r, eval_len, replace=False)
    idx_s = np.random.choice(N_s, eval_len, replace=False)
    
    # --- 1. ACF (自相关性) ---
    nlags = min(30, Seq - 1)
    acf_errors = []
    fig_acf, axes_acf = plt.subplots(D, 1, figsize=(10, 2.5 * D), constrained_layout=True)
    
    for i in range(D):
        # 逐序列计算 ACF 后取平均
        acf_r = np.mean([sm.tsa.acf(r_np[b, :, i], nlags=nlags, fft=True) for b in idx_r], axis=0)
        acf_s = np.mean([sm.tsa.acf(f_np[b, :, i], nlags=nlags, fft=True) for b in idx_s], axis=0)
        
        mse = np.mean((acf_r[1:] - acf_s[1:]) ** 2)
        acf_errors.append(mse)
        
        axes_acf[i].plot(acf_r, label='Real ACF', color='blue')
        axes_acf[i].plot(acf_s, label='Syn ACF', color='red', linestyle='--')
        axes_acf[i].set_title(f"{feature_names[i]} - ACF MSE: {mse:.4f}")
        axes_acf[i].legend()
    
    fig_acf.savefig(f'{save_prefix}_Temporal_ACF.png', dpi=300)
    plt.close(fig_acf)

    # --- 2. FFT (频域功率谱) ---
    fft_errors = []
    fig_fft, axes_fft = plt.subplots(D, 1, figsize=(10, 2.5 * D), constrained_layout=True)
    freqs = fftfreq(Seq)[:Seq//2]
    
    for i in range(D):
        power_r = np.mean([np.abs(fft(r_np[b, :, i]))[:Seq//2] for b in idx_r], axis=0)
        power_s = np.mean([np.abs(fft(f_np[b, :, i]))[:Seq//2] for b in idx_s], axis=0)
        
        # 归一化为概率分布以计算 Wasserstein
        p_r = power_r / (np.sum(power_r) + 1e-8)
        p_s = power_s / (np.sum(power_s) + 1e-8)
        
        wd = wasserstein_distance(p_r, p_s)
        fft_errors.append(wd)
        
        axes_fft[i].plot(freqs, p_r, label='Real Spectrum', color='blue')
        axes_fft[i].plot(freqs, p_s, label='Syn Spectrum', color='red', linestyle='--')
        axes_fft[i].set_title(f"{feature_names[i]} - FFT WD: {wd:.4f}")
        axes_fft[i].legend()
        
    fig_fft.savefig(f'{save_prefix}_Temporal_FFT.png', dpi=300)
    plt.close(fig_fft)

    # --- 3. 差分分布 (局部波动率) ---
    # 在时间维度 (axis=1) 上做差分，然后展平
    diff_r = np.diff(r_np, axis=1).reshape(-1, D)
    diff_s = np.diff(f_np, axis=1).reshape(-1, D)
    
    diff_errors = []
    fig_diff, axes_diff = plt.subplots(D, 1, figsize=(10, 2.5 * D), constrained_layout=True)
    
    for i in range(D):
        wd = wasserstein_distance(diff_r[:, i], diff_s[:, i])
        diff_errors.append(wd)
        
        axes_diff[i].hist(diff_r[:, i], bins=50, density=True, alpha=0.5, color='blue', label='Real Diff')
        axes_diff[i].hist(diff_s[:, i], bins=50, density=True, alpha=0.5, color='red', label='Syn Diff')
        axes_diff[i].set_title(f"{feature_names[i]} - Volatility WD: {wd:.4f}")
        axes_diff[i].legend()
        
    fig_diff.savefig(f'{save_prefix}_Temporal_Volatility.png', dpi=300)
    plt.close(fig_diff)

    avg_acf = np.mean(acf_errors)
    avg_fft = np.mean(fft_errors)
    avg_diff = np.mean(diff_errors)
    
    print(f"-> Average ACF MSE:           {avg_acf:.4f}")
    print(f"-> Average FFT Spectrum WD:   {avg_fft:.4f}")
    print(f"-> Average Volatility WD:     {avg_diff:.4f}")
    
    return avg_acf, avg_fft, avg_diff

# ==========================================
# 4. 数据加载 (跨引擎物理边界修复版)
# ==========================================
def load_and_preprocess_data(real_path, syn_path, config):
    print("\nLoading and Preprocessing Data (Engine-Boundary Safe Slicing)...")
    
    syn_pack = np.load(syn_path, allow_pickle=True)
    if isinstance(syn_pack, np.ndarray):
        syn_data = syn_pack
    else:
        syn_key = 'data' if 'data' in syn_pack else list(syn_pack.keys())[0]
        syn_data = syn_pack[syn_key]
    
    if syn_data.ndim == 3 and syn_data.shape[1] in [14, 21] and syn_data.shape[2] > 21:
        syn_data = syn_data.transpose(0, 2, 1)
        
    seq_len = syn_data.shape[1]

    df = pd.read_csv(real_path, sep=r'\s+', header=None)
    real_seqs = []
    engine_ids = df.iloc[:, 0].unique()
    
    for engine_id in engine_ids:
        engine_data = df[df.iloc[:, 0] == engine_id]
        sensor_data = engine_data.iloc[:, 5:26].values
        
        # 强制在单台发动机的连续时间段内切片
        for i in range(0, len(sensor_data) - seq_len + 1, seq_len):
            real_seqs.append(sensor_data[i : i + seq_len])
            
    real_data = np.array(real_seqs)

    if syn_data.shape[2] == 21:
        syn_data = syn_data[:, :, config.feature_indices]
        real_data = real_data[:, :, config.feature_indices]
    elif syn_data.shape[2] == 14:
        real_data = real_data[:, :, config.feature_indices]

    scaler = StandardScaler()
    N_r, S_r, F = real_data.shape
    N_s, S_s, _ = syn_data.shape
    
    real_flat = real_data.reshape(-1, F)
    syn_flat = syn_data.reshape(-1, F)
    
    real_scaled_flat = scaler.fit_transform(real_flat)
    syn_scaled_flat = scaler.transform(syn_flat)
    
    real_scaled = real_scaled_flat.reshape(N_r, S_r, F)
    syn_scaled = syn_scaled_flat.reshape(N_s, S_s, F)
    
    print("-> Data Standardized (Z-score) internally for stable training.")
    return torch.from_numpy(real_scaled).float(), torch.from_numpy(syn_scaled).float()

# ==========================================
# 5. 多变量基础可视化诊断
# ==========================================
def evaluate_multivariate_timeseries_visual(real_data, syn_data, feature_names, save_prefix='FD002'):
    print("\n[Visual Debugging] Generating basic diagnostic plots...")
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['axes.unicode_minus'] = False
    sns.set_style("whitegrid")
    
    if hasattr(real_data, 'cpu'): real_data = real_data.cpu().numpy()
    if hasattr(syn_data, 'cpu'): syn_data = syn_data.cpu().numpy()
        
    N_r, Seq, D = real_data.shape
    N_s, _, _ = syn_data.shape

    # --- 1. 时序轨迹走势对比 ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    fig.suptitle("Time-Series Trajectory Comparison", fontsize=16)
    
    sample_r = np.random.choice(N_r, 5, replace=False)
    sample_s = np.random.choice(N_s, 5, replace=False)
    
    for i, ax in enumerate(axes.flatten()):
        if i >= D: break
        for idx in sample_r:
            ax.plot(real_data[idx, :, i], color='blue', alpha=0.5, label='Real' if idx == sample_r[0] else "")
        for idx in sample_s:
            ax.plot(syn_data[idx, :, i], color='red', alpha=0.5, linestyle='--', label='Syn' if idx == sample_s[0] else "")
        ax.set_title(feature_names[i])
        if i == 0: ax.legend()
        
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_Trajectory_Comparison.png', dpi=300)
    plt.close()

    # --- 展平数据绘图 ---
    real_flat, syn_flat = real_data.reshape(-1, D), syn_data.reshape(-1, D)

    # --- 2. 相关性矩阵对比 ---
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
    plt.savefig(f'{save_prefix}_Correlation_Comparison.png', dpi=300)
    plt.close()
    
    # --- 3. KDE 和 t-SNE ---
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    idx_r = np.random.choice(len(real_flat), min(len(real_flat), 5000), replace=False)
    idx_s = np.random.choice(len(syn_flat), min(len(syn_flat), 5000), replace=False)
    for i, feat_idx in enumerate(np.random.choice(range(D), min(D, 4), replace=False)):
        sns.kdeplot(real_flat[idx_r, feat_idx], ax=axes[i], color='blue', label='Real', fill=True, alpha=0.1)
        sns.kdeplot(syn_flat[idx_s, feat_idx], ax=axes[i], color='red', label='Syn', linestyle='--')
        axes[i].set_title(f"Dist of {feature_names[feat_idx]}")
        if i == 0: axes[i].legend()
    plt.savefig(f'{save_prefix}_KDE_Comparison.png', dpi=300)
    plt.close()

    print("   -> Calculating t-SNE...")
    num_samples = min(len(real_flat), len(syn_flat), 1500)
    X_comb = np.concatenate([real_flat[np.random.choice(len(real_flat), num_samples, replace=False)], 
                             syn_flat[np.random.choice(len(syn_flat), num_samples, replace=False)]])
    labels = np.concatenate([['Real'] * num_samples, ['Synthetic'] * num_samples])
    X_emb = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X_comb)
    
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_emb[:,0], y=X_emb[:,1], hue=labels, palette={'Real':'blue', 'Synthetic':'red'}, alpha=0.5, s=15)
    plt.title("t-SNE Comparison (Flattened Data)")
    plt.savefig(f'{save_prefix}_TSNE.png', dpi=300)
    plt.close()
    
    print(f"   -> Diagnostic visuals saved to current directory.")

# ==========================================
# 主程序入口
# ==========================================
if __name__ == '__main__':
    cfg = Config()
    set_seed(cfg.seed)
    cfg.print_config()
    
    name_cong_dataset = 'FD001'
    REAL_PATH = rf'data/test_{name_cong_dataset}.txt'
    FAKE_PATH = rf'E:\CMPASS\AGitHub\MC-CMSDM-Compared-CMAPSS\RTX3080Ti217\syn_data_test\syn_FD001.npz'
    
    print("\n" + "="*50)
    print(f" STARTING CMAPSS EVALUATION: {name_cong_dataset} ".center(50, "="))
    print("="*50)
    
    try:
        if not os.path.exists(FAKE_PATH):
            raise FileNotFoundError(f"File not found: {FAKE_PATH}")
            
        real_data, fake_data = load_and_preprocess_data(REAL_PATH, FAKE_PATH, cfg)
        
        # 1. Base Metrics
        disc_score = evaluate_discriminative_score(cfg, real_data, fake_data)
        rmse_val = evaluate_predictive_score(cfg, real_data, fake_data)
        wd_val, fd_val, dtw_val = evaluate_statistical_geometric(real_data, fake_data, n_samples=100)
        
        # 2. Temporal Metrics (ACF, FFT, Volatility)
        acf_val, fft_val, diff_val = evaluate_temporal_consistency(real_data, fake_data, 
                                                                   feature_names=cfg.feature_names, 
                                                                   save_prefix=name_cong_dataset)
        
        # 3. Final Report
        print("\n" + "="*50)
        print(f" FINAL COMPREHENSIVE REPORT: {name_cong_dataset} ".center(50, "="))
        print("--- Classification & Prediction ---")
        print(f" 1. Discriminative Score : {disc_score:.4f} (Ideal: 0.0)")
        print(f" 2. Predictive RMSE      : {rmse_val:.4f} (Lower is better)")
        print("\n--- Distribution & Geometry ---")
        print(f" 3. Wasserstein Dist     : {wd_val:.4f}")
        print(f" 4. Frechet Distance     : {fd_val:.4f}")
        print(f" 5. Average DTW          : {dtw_val:.4f}")
        print("\n--- Temporal Consistency ---")
        print(f" 6. ACF Error (Time Dep) : {acf_val:.4f}")
        print(f" 7. FFT Spectrum WD      : {fft_val:.4f}")
        print(f" 8. Volatility WD (Diff) : {diff_val:.4f}")
        print("="*50)
        
        # 4. Generate Visuals
        evaluate_multivariate_timeseries_visual(real_data, fake_data, 
                                                feature_names=cfg.feature_names, 
                                                save_prefix=name_cong_dataset)
    
    except Exception as e:
        print(f"\n[ERROR] Evaluation interrupted: {e}")
        import traceback
        traceback.print_exc()