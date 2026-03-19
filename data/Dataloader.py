import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from numpy.lib.stride_tricks import sliding_window_view

class DAPTenMindata:
    def __init__(self, sequence_length, train_path=None, test_path=None):
        self.sequence_length = sequence_length
        
        # 定义 FD002 列名 (26列)
        self.feature_columns = ['s2', 's3', 's4', 's7', 's8', 's9', 's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21']
        self.feature_columns_all = [f's{i}' for i in range(1, 22)]
        self.setting_columns = ['cycle', 'setting1', 'setting2', 'setting3']
        # 原始数据包含 id 和 cycle，后面才是 settings 和 sensors，读取时给全部列名
        # 注意：C-MAPSS txt列顺序通常是: id, cycle, set1, set2, set3, s1...s21
        self.all_cols = ['id', 'cycle', 'setting1', 'setting2', 'setting3'] + self.feature_columns_all
        
        # 1. 读取数据
        print(f"Loading Train: {train_path}")
        print(f"Loading Test:  {test_path}")
        # 使用 \s+ 处理不定长空格
        train_df = pd.read_csv(train_path, sep='\s+', header=None, names=self.all_cols)
        test_df = pd.read_csv(test_path, sep='\s+', header=None, names=self.all_cols)
        
        # [SHAPE MONITOR] 原始读取维度
        print(f"\n[SHAPE MONITOR] Raw Train DataFrame: {train_df.shape}") # 预期 (Rows, 26)
        
        # 2. 全局标准化 (Fit Train, Transform Test)
        self.scaler_feat = StandardScaler()
        self.scaler_cond = StandardScaler()
        
        # 拟合特征
        train_df[self.feature_columns] = self.scaler_feat.fit_transform(train_df[self.feature_columns])
        test_df[self.feature_columns] = self.scaler_feat.transform(test_df[self.feature_columns])
        
        # 拟合条件 (Cycle + Settings)
        train_df[self.setting_columns] = self.scaler_cond.fit_transform(train_df[self.setting_columns])
        test_df[self.setting_columns] = self.scaler_cond.transform(test_df[self.setting_columns])
        
        # 保存统计量供反归一化使用 (导出为 numpy)
        self.mean_feat = self.scaler_feat.mean_
        self.std_feat = self.scaler_feat.scale_
        self.mean_cond = self.scaler_cond.mean_
        self.std_cond = self.scaler_cond.scale_
        
        # 3. 滑动窗口处理
        print("Processing Windows...")
        self.train_features, self.train_labels = self._process_data(train_df)
        
        # 4. 处理测试集 (按ID存储)
        self.test_data_map = {}
        for eid in test_df['id'].unique():
            sub_df = test_df[test_df['id'] == eid]
            f, l = self._process_data(sub_df, is_test_split=True)
            if f is not None:
                self.test_data_map[eid] = {'feature': f, 'label': l}
        
        # [SHAPE MONITOR] 最终训练 Tensor
        if self.train_features is not None:
            print(f"[SHAPE MONITOR] Final Train Tensor: {self.train_features.shape}") 
            # 预期: (N_samples, 30, 21)
    
    def _process_data(self, df, is_test_split=False):
        """按引擎 ID 分组切片"""
        feats_list = []
        lbls_list = []
        
        # 如果已经是单引擎切片(测试集循环中)，直接处理
        if is_test_split:
            f_data = df[self.feature_columns].values
            l_data = df[self.setting_columns].values
            return self._create_windows(f_data), self._create_windows(l_data)
            
        # 否则按 ID 分组处理
        for eid in df['id'].unique():
            sub = df[df['id'] == eid]
            f_data = sub[self.feature_columns].values
            l_data = sub[self.setting_columns].values
            
            f_win = self._create_windows(f_data)
            l_win = self._create_windows(l_data)
            
            if f_win is not None:
                feats_list.append(f_win)
                lbls_list.append(l_win)
                
        if not feats_list: return None, None
        return (torch.from_numpy(np.concatenate(feats_list, axis=0).astype(np.float32)),
                torch.from_numpy(np.concatenate(lbls_list, axis=0).astype(np.float32)))

    def _create_windows(self, data):
        if len(data) < self.sequence_length:
            return None
        # sliding_window_view output: (N, Window, Dim) after moveaxis
        windows = sliding_window_view(data, window_shape=self.sequence_length, axis=0)
        # 默认是 (N_windows, Dim, Window)，需要转置为 (N, Window, Dim)
        return np.moveaxis(windows, -1, 1)

    # === 接口适配 ===
    def get_train_data(self): return "TRAIN_FLAG"
    def get_feature_slice(self, flag): 
        return self.train_features if flag == "TRAIN_FLAG" else self.test_data_map[flag['id']]['feature']
    def get_label_slice(self, flag): 
        return self.train_labels if flag == "TRAIN_FLAG" else self.test_data_map[flag['id']]['label']
    def get_test_data(self, test_id): 
        return {"id": test_id, "type": "TEST"} if test_id in self.test_data_map else None
    def get_test_label_slice(self, data): return self.get_label_slice(data)