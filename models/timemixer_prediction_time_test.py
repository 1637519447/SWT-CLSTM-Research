"""
TimeMixer++ 模型预测时间测试脚本
使用Google数据集的测试集部分进行预测时间性能测试
"""

import numpy as np
import torch
import torch.nn as nn
import time
import os
import json
from scipy.signal import savgol_filter
from sklearn.preprocessing import MinMaxScaler
from joblib import load
import warnings
import statistics

# 忽略警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 模型架构定义 (从原始代码复制)
class AdaptivePDMBlock(nn.Module):
    """Adaptive Past-Decomposable-Mixing Block - 与原始代码完全匹配"""
    def __init__(self, d_model, d_model_out, num_scales=4):
        super(AdaptivePDMBlock, self).__init__()
        self.d_model = d_model
        self.d_model_out = d_model_out
        self.num_scales = num_scales
        
        # 多尺度分解头 - 确保维度匹配
        self.num_heads = 2  # 进一步减少头数量以提高训练效率
        # 确保d_model_out能被num_heads整除
        if d_model_out % self.num_heads != 0:
            # 向上调整到最近的能被num_heads整除的数
            self.adjusted_d_model_out = ((d_model_out + self.num_heads - 1) // self.num_heads) * self.num_heads
            self.head_proj = nn.Linear(d_model_out, self.adjusted_d_model_out)
            self.head_proj_back = nn.Linear(self.adjusted_d_model_out, d_model_out)
        else:
            self.adjusted_d_model_out = d_model_out
            self.head_proj = None
            self.head_proj_back = None
        
        self.head_dim = self.adjusted_d_model_out // self.num_heads
        
        # 自适应尺度选择网络
        self.scale_selector = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, num_scales),
            nn.Softmax(dim=-1)
        )
        
        # 多尺度分解层 - 进一步简化网络结构
        self.multi_scale_decomp = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(d_model, self.head_dim),
                    nn.GELU()
                ) for _ in range(self.num_heads)
            ]) for _ in range(num_scales)
        ])
        
        # 跨尺度注意力融合 - 使用调整后的维度
        attention_heads = 2
        attention_dim = (self.adjusted_d_model_out // attention_heads) * attention_heads
        self.cross_scale_attention = nn.MultiheadAttention(
            attention_dim, num_heads=attention_heads, dropout=0.1, batch_first=True
        )
        
        # 如果adjusted_d_model_out不能被8整除，添加投影层
        if self.adjusted_d_model_out != attention_dim:
            self.attention_proj = nn.Linear(self.adjusted_d_model_out, attention_dim)
            self.attention_proj_back = nn.Linear(attention_dim, self.adjusted_d_model_out)
        else:
            self.attention_proj = None
            self.attention_proj_back = None
        
        # 增强融合网络 - 极简结构
        self.enhanced_fusion = nn.Sequential(
            nn.Linear(d_model_out, d_model_out),
            nn.GELU()
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model_out)
        self.norm2 = nn.LayerNorm(d_model_out)
        self.norm3 = nn.LayerNorm(d_model_out)
        
        # 门控机制
        self.gate = nn.Sequential(
            nn.Linear(d_model_out * 2, d_model_out),
            nn.Sigmoid()
        )
        
        # 前馈网络 - 极简结构
        self.ffn = nn.Sequential(
            nn.Linear(d_model_out, d_model_out),
            nn.GELU()
        )
        
    def forward(self, x):
        # x shape: (batch_size, d_model)
        batch_size = x.size(0)
        
        # 自适应尺度选择
        scale_weights = self.scale_selector(x)  # (batch_size, num_scales)
        
        # 多尺度分解
        scale_outputs = []
        for scale_idx in range(self.num_scales):
            head_outputs = []
            for head_idx in range(self.num_heads):
                head_out = self.multi_scale_decomp[scale_idx][head_idx](x)
                head_outputs.append(head_out)
            
            scale_out = torch.cat(head_outputs, dim=-1)  # (batch_size, adjusted_d_model_out)
            scale_outputs.append(scale_out)
        
        # 加权组合多尺度输出
        scale_outputs = torch.stack(scale_outputs, dim=1)  # (batch_size, num_scales, adjusted_d_model_out)
        scale_weights = scale_weights.unsqueeze(-1)  # (batch_size, num_scales, 1)
        x_multi_scale = torch.sum(scale_outputs * scale_weights, dim=1)  # (batch_size, adjusted_d_model_out)
        
        # 跨尺度注意力
        if self.attention_proj is not None:
            x_multi_scale_proj = self.attention_proj(x_multi_scale)
            scale_outputs_proj = self.attention_proj(scale_outputs.view(-1, scale_outputs.size(-1))).view(scale_outputs.shape[0], scale_outputs.shape[1], -1)
        else:
            x_multi_scale_proj = x_multi_scale
            scale_outputs_proj = scale_outputs
            
        x_att, _ = self.cross_scale_attention(
            x_multi_scale_proj.unsqueeze(1), 
            scale_outputs_proj, 
            scale_outputs_proj
        )
        x_att = x_att.squeeze(1)  # (batch_size, attention_dim)
        
        if self.attention_proj_back is not None:
            x_att = self.attention_proj_back(x_att)  # (batch_size, adjusted_d_model_out)
        
        # 转换回原始维度
        if self.head_proj_back is not None:
            x_multi_scale_orig = self.head_proj_back(x_multi_scale)  # (batch_size, d_model_out)
        else:
            x_multi_scale_orig = x_multi_scale
            
        # 注意力输出的维度转换
        if self.attention_proj_back is not None:
            x_att_orig = x_att  # attention_proj_back已经将维度转换回adjusted_d_model_out
            if self.head_proj_back is not None:
                x_att_orig = self.head_proj_back(x_att_orig)  # 进一步转换到原始d_model_out
        else:
            if self.head_proj_back is not None:
                x_att_orig = self.head_proj_back(x_att)  # 直接转换到原始d_model_out
            else:
                x_att_orig = x_att
        
        # 残差连接和归一化
        x_att_final = self.norm1(x_multi_scale_orig + x_att_orig)
        
        # 增强融合
        x_fused = self.enhanced_fusion(x_att_final)
        x_fused = self.norm2(x_att_final + x_fused)
        
        # 门控机制
        gate_input = torch.cat([x_multi_scale_orig, x_fused], dim=-1)
        gate_weights = self.gate(gate_input)
        x_gated = gate_weights * x_fused + (1 - gate_weights) * x_multi_scale_orig
        
        # 前馈网络
        x_ffn = self.ffn(x_gated)
        x_out = self.norm3(x_gated + x_ffn)
        
        return x_out

class EnhancedFMMBlock(nn.Module):
    """Enhanced Future-Multipredictor-Mixing Block - 与原始代码完全匹配"""
    def __init__(self, d_model, pred_len, num_experts=2):
        super(EnhancedFMMBlock, self).__init__()
        self.d_model = d_model
        self.pred_len = pred_len
        self.num_experts = num_experts
        
        # 专家网络（极简结构）
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, pred_len),
                nn.GELU()
            ) for _ in range(num_experts)
        ])
        
        # 动态路由网络（简化结构）
        self.router = nn.Sequential(
            nn.Linear(d_model, num_experts),
            nn.Softmax(dim=-1)
        )
        
        # 自适应聚合注意力 - 确保embed_dim能被num_heads整除
        attention_heads = 2
        attention_dim = max(2, (pred_len // attention_heads) * attention_heads)
        if attention_dim < 2:  # 最小维度保证
            attention_dim = 2
            attention_heads = min(2, pred_len)
        
        self.aggregation_attention = nn.MultiheadAttention(
            attention_dim, num_heads=attention_heads, dropout=0.1, batch_first=True
        )
        
        # 如果pred_len不等于attention_dim，添加投影层
        if pred_len != attention_dim:
            self.pred_proj = nn.Linear(pred_len, attention_dim)
            self.pred_proj_back = nn.Linear(attention_dim, pred_len)
        else:
            self.pred_proj = None
            self.pred_proj_back = None
        
        # 时序增强模块
        self.temporal_enhancement = nn.Sequential(
            nn.Linear(pred_len, pred_len),
            nn.GELU()
        )
        
        # 输出投影
        self.output_projection = nn.Linear(pred_len, 1)
        
    def forward(self, x):
        # x shape: (batch_size, d_model)
        batch_size = x.size(0)
        
        # 专家预测
        expert_predictions = []
        for expert in self.experts:
            pred = expert(x)  # (batch_size, pred_len)
            expert_predictions.append(pred)
        
        expert_predictions = torch.stack(expert_predictions, dim=1)  # (batch_size, num_experts, pred_len)
        
        # 动态路由权重
        routing_weights = self.router(x)  # (batch_size, num_experts)
        routing_weights = routing_weights.unsqueeze(-1)  # (batch_size, num_experts, 1)
        
        # 加权聚合
        aggregated_pred = torch.sum(expert_predictions * routing_weights, dim=1)  # (batch_size, pred_len)
        
        # 自适应聚合注意力
        if self.pred_proj is not None:
            aggregated_proj = self.pred_proj(aggregated_pred)
            expert_proj = self.pred_proj(expert_predictions.view(-1, expert_predictions.size(-1))).view(expert_predictions.shape)
        else:
            aggregated_proj = aggregated_pred
            expert_proj = expert_predictions
        
        # 注意力计算
        attn_out, _ = self.aggregation_attention(
            aggregated_proj.unsqueeze(1),  # (batch_size, 1, attention_dim)
            expert_proj.view(batch_size, -1, expert_proj.size(-1)),  # (batch_size, num_experts, attention_dim)
            expert_proj.view(batch_size, -1, expert_proj.size(-1))
        )
        attn_out = attn_out.squeeze(1)  # (batch_size, attention_dim)
        
        if self.pred_proj_back is not None:
            attn_out = self.pred_proj_back(attn_out)  # (batch_size, pred_len)
        
        # 时序增强
        enhanced_pred = self.temporal_enhancement(attn_out)
        final_pred = aggregated_pred + enhanced_pred  # 残差连接
        
        # 输出投影
        output = self.output_projection(final_pred)  # (batch_size, 1)
        
        return output.squeeze(-1)  # (batch_size,)

class TimeMixerPlusPlusModel(nn.Module):
    """TimeMixer++ Model - 简化版本用于测试"""
    def __init__(self, seq_len, pred_len, d_model=128, n_blocks=2, num_scales=3):
        super(TimeMixerPlusPlusModel, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model
        
        # 增强输入投影层
        self.input_projection = nn.Sequential(
            nn.Linear(seq_len, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(d_model // 2, d_model),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.LayerNorm(d_model)
        )
        
        # 位置编码
        self.pos_encoding = self._generate_positional_encoding(d_model)
        
        # 自适应PDM块
        self.adaptive_pdm_blocks = nn.ModuleList([
            AdaptivePDMBlock(d_model, d_model, num_scales) for _ in range(n_blocks)
        ])
        
        # 跨层连接权重
        self.cross_layer_weights = nn.ParameterList([
            nn.Parameter(torch.tensor(0.1 + 0.05 * i)) for i in range(n_blocks)
        ])
        
        # 多层特征增强
        self.feature_enhancement = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.LayerNorm(d_model * 2),
                nn.Dropout(0.1),
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model)
            ) for _ in range(4)
        ])
        
        # 增强FMM块
        self.enhanced_fmm_block = EnhancedFMMBlock(d_model, pred_len, num_experts=2)
        
        # 深度编码器 - 极简结构
        self.deep_encoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model)
        )
        
        # 深度解码器 - 极简结构
        self.deep_decoder = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )
        
        # 全局残差连接
        self.global_residual = nn.Parameter(torch.tensor(0.3))
        
        # 输出缩放
        self.output_scale = nn.Parameter(torch.tensor(1.0))
        
        # 输出投影层 - 简化结构
        self.output_projection = nn.Sequential(
            nn.Linear(1, 1),
            nn.Tanh()
        )
        
    def _generate_positional_encoding(self, d_model, max_len=1000):
        """生成位置编码"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return nn.Parameter(pe.unsqueeze(0), requires_grad=False)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        batch_size = x.size(0)
        
        # 输入投影
        x_proj = self.input_projection(x)  # (batch_size, d_model)
        
        # 添加位置编码
        x_proj = x_proj + self.pos_encoding[:, :1, :].squeeze(1)
        
        x_original = x_proj.clone()  # 保存原始投影用于全局残差
        
        # 通过自适应PDM块
        x_pdm = x_proj
        for i, pdm in enumerate(self.adaptive_pdm_blocks):
            x_pdm_new = pdm(x_pdm)
            # 跨层残差连接
            x_pdm = x_pdm + self.cross_layer_weights[i] * x_pdm_new
            
            # 特征增强（每两层进行一次）
            if i % 2 == 1 and i // 2 < len(self.feature_enhancement):
                x_pdm = self.feature_enhancement[i // 2](x_pdm) + x_pdm
        
        # 深度编码
        x_encoded = self.deep_encoder(x_pdm)
        x_encoded = x_encoded + x_pdm  # 残差连接
        
        # 全局残差连接
        x_encoded = x_encoded + self.global_residual * x_original
        
        # 深度解码预测
        output = self.deep_decoder(x_encoded)  # (batch_size, 1)
        output = output * self.output_scale  # 输出缩放
        
        return output.squeeze(-1)  # (batch_size,)

def create_dataset(dataset, look_back=60, for_prediction=False):
    """创建时间序列数据集"""
    X, Y = [], []
    if for_prediction:
        # 如果是用于预测，我们需要保留完整的输入序列
        for i in range(len(dataset) - look_back + 1):
            if dataset.ndim == 2:
                a = dataset[i:(i + look_back), 0]
            else:
                a = dataset[i:(i + look_back)]
            X.append(a)
            if i < len(dataset) - look_back:
                if dataset.ndim == 2:
                    Y.append(dataset[i + look_back, 0])
                else:
                    Y.append(dataset[i + look_back])
            else:
                # 在最后一个片段，Y可以是None或者最后一个值
                Y.append(None)
    else:
        # 如果不是用于预测，按照原来的逻辑
        for i in range(len(dataset) - look_back - 1):
            if dataset.ndim == 2:
                a = dataset[i:(i + look_back), 0]
                Y.append(dataset[i + look_back, 0])
            else:
                a = dataset[i:(i + look_back)]
                Y.append(dataset[i + look_back])
            X.append(a)

    # 返回X和Y，但在预测模式下只返回X
    if for_prediction:
        return np.array(X), None
    else:
        return np.array(X), np.array(Y)

def load_and_preprocess_google_data():
    """加载和预处理Google数据集"""
    print("加载Google数据集...")
    
    # Google数据集配置
    data_path = 'h:\work\datasets\Google_cpu_util_aggregated_5m.csv'
    look_back = 70
    
    # 加载数据
    try:
        data = np.loadtxt(data_path, delimiter=' ')
        data = data[data != 0]  # 去除0元素
    except:
        print(f"无法加载文件，使用随机数据进行测试")
        # 生成测试数据
        np.random.seed(42)
        data = np.random.rand(1000) * 100
    
    print(f"原始数据长度: {len(data)}")
    
    # 应用Savitzky-Golay滤波
    window_length = min(11, len(data) - 1)
    if window_length % 2 == 0:
        window_length -= 1
    
    if window_length < 3:
        smoothed_data = data.copy()
        print("数据长度过短，跳过滤波")
    else:
        smoothed_data = savgol_filter(data, window_length=window_length, polyorder=min(2, window_length-1))
    print(f"滤波后数据长度: {len(smoothed_data)}")
    
    # 确保数据长度为2的幂次方
    power = int(np.ceil(np.log2(len(smoothed_data))))
    padded_length = 2**power
    
    if len(smoothed_data) != padded_length:
        pad_width = padded_length - len(smoothed_data)
        smoothed_data = np.pad(smoothed_data, (0, pad_width), mode='symmetric')
        print(f"数据长度已填充至 {padded_length} (2^{power})")
    else:
        print(f"数据长度已经是2的幂次方: {padded_length}")
    
    # 分割数据为训练集和测试集
    train_size = int(len(smoothed_data) * 0.8)
    train, test = smoothed_data[:train_size], smoothed_data[train_size:]
    
    print(f"训练集长度: {len(train)}")
    print(f"测试集长度: {len(test)}")
    
    # 加载预训练的scaler
    scaler_path = 'h:\\work\\google_cpu_timemixerplusplus_results_5m\\scaler.joblib'
    try:
        scaler = load(scaler_path)
        print("成功加载预训练的scaler")
    except:
        print("无法加载预训练的scaler，创建新的scaler")
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(train.reshape(-1, 1))
    
    # 数据归一化
    scaled_test = scaler.transform(test.reshape(-1, 1)).flatten()
    
    # 创建测试数据集
    X_test, y_test = create_dataset(scaled_test, look_back)
    print(f"测试数据集形状: X_test={X_test.shape}, y_test={y_test.shape}")
    
    return X_test, y_test, scaler

def load_pretrained_model():
    """加载预训练的TimeMixer++模型，如果不存在则创建随机初始化的模型"""
    model_path = 'h:\\work\\google_cpu_timemixerplusplus_results_5m\\best_timemixerplusplus_model.pt'
    
    # 创建模型实例
    model = TimeMixerPlusPlusModel(
        seq_len=70,
        pred_len=1,
        d_model=256,
        n_blocks=4,
        num_scales=3
    )
    
    if os.path.exists(model_path):
        try:
            # 加载预训练权重
            checkpoint = torch.load(model_path, map_location=device)
            
            # 如果checkpoint是字典且包含model_state_dict键
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
            
            # 过滤掉thop库添加的total_ops和total_params参数
            filtered_state_dict = {}
            for key, value in state_dict.items():
                if not key.endswith('.total_ops') and not key.endswith('.total_params'):
                    filtered_state_dict[key] = value
            
            # 尝试加载过滤后的state_dict
            model.load_state_dict(filtered_state_dict, strict=False)
            model.to(device)
            model.eval()
            print("成功加载预训练模型")
            
            # 打印未匹配的键
            model_keys = set(model.state_dict().keys())
            loaded_keys = set(filtered_state_dict.keys())
            missing_keys = model_keys - loaded_keys
            unexpected_keys = loaded_keys - model_keys
            
            if missing_keys:
                print(f"模型中缺失的键 ({len(missing_keys)}): {list(missing_keys)[:10]}...")
            if unexpected_keys:
                print(f"预训练模型中多余的键 ({len(unexpected_keys)}): {list(unexpected_keys)[:10]}...")
            
            return model
        except Exception as e:
            print(f"加载预训练模型失败: {e}")
            print("将使用随机初始化的模型进行测试...")
    else:
        print(f"预训练模型文件不存在: {model_path}")
        print("将使用随机初始化的模型进行测试...")
    
    # 使用随机初始化的模型
    model.to(device)
    model.eval()
    print("使用随机初始化的TimeMixer++模型进行预测时间测试")
    return model

def measure_prediction_time(model, X_test, num_runs=100, batch_sizes=[1, 8, 16, 32]):
    """测量预测时间"""
    print(f"\n开始预测时间测试...")
    print(f"测试运行次数: {num_runs}")
    print(f"测试批次大小: {batch_sizes}")
    
    results = {}
    
    for batch_size in batch_sizes:
        print(f"\n测试批次大小: {batch_size}")
        
        # 准备测试数据
        num_samples = min(batch_size * 10, len(X_test))  # 确保有足够的数据
        test_indices = np.random.choice(len(X_test), num_samples, replace=False)
        test_data = X_test[test_indices]
        
        batch_times = []
        
        # 预热GPU
        if device.type == 'cuda':
            for _ in range(5):
                with torch.no_grad():
                    batch_data = torch.FloatTensor(test_data[:batch_size]).to(device)
                    _ = model(batch_data)
            torch.cuda.synchronize()
        
        # 实际测试
        for run in range(num_runs):
            # 随机选择批次数据
            start_idx = (run * batch_size) % (len(test_data) - batch_size)
            batch_data = test_data[start_idx:start_idx + batch_size]
            batch_tensor = torch.FloatTensor(batch_data).to(device)
            
            # 测量时间
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            start_time = time.perf_counter()
            
            with torch.no_grad():
                predictions = model(batch_tensor)
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            end_time = time.perf_counter()
            
            batch_time = (end_time - start_time) * 1000  # 转换为毫秒
            batch_times.append(batch_time)
        
        # 计算统计信息
        mean_time = statistics.mean(batch_times)
        median_time = statistics.median(batch_times)
        std_time = statistics.stdev(batch_times) if len(batch_times) > 1 else 0
        min_time = min(batch_times)
        max_time = max(batch_times)
        
        # 计算每个样本的平均预测时间
        per_sample_time = mean_time / batch_size
        
        results[batch_size] = {
            'mean_time_ms': mean_time,
            'median_time_ms': median_time,
            'std_time_ms': std_time,
            'min_time_ms': min_time,
            'max_time_ms': max_time,
            'per_sample_time_ms': per_sample_time,
            'throughput_samples_per_sec': 1000 / per_sample_time,
            'all_times': batch_times
        }
        
        print(f"  平均时间: {mean_time:.3f} ms")
        print(f"  中位数时间: {median_time:.3f} ms")
        print(f"  标准差: {std_time:.3f} ms")
        print(f"  每样本时间: {per_sample_time:.3f} ms")
        print(f"  吞吐量: {1000/per_sample_time:.1f} samples/sec")
    
    return results

def save_results(results, output_path='h:\\work\\models\\timemixer_prediction_time_results.json'):
    """保存测试结果"""
    # 准备保存的结果（移除原始时间列表以减少文件大小）
    save_results = {}
    for batch_size, metrics in results.items():
        save_results[str(batch_size)] = {
            'mean_time_ms': metrics['mean_time_ms'],
            'median_time_ms': metrics['median_time_ms'],
            'std_time_ms': metrics['std_time_ms'],
            'min_time_ms': metrics['min_time_ms'],
            'max_time_ms': metrics['max_time_ms'],
            'per_sample_time_ms': metrics['per_sample_time_ms'],
            'throughput_samples_per_sec': metrics['throughput_samples_per_sec']
        }
    
    # 添加测试配置信息
    test_info = {
        'device': str(device),
        'model_config': {
            'seq_len': 70,
            'pred_len': 1,
            'd_model': 256,
            'n_blocks': 4,
            'num_scales': 3
        },
        'test_config': {
            'num_runs': 100,
            'batch_sizes': list(results.keys())
        }
    }
    
    final_results = {
        'test_info': test_info,
        'prediction_time_results': save_results
    }
    
    # 保存结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=4, ensure_ascii=False)
    
    print(f"\n结果已保存到: {output_path}")

def print_summary(results):
    """打印测试结果摘要"""
    print("\n" + "="*60)
    print("TimeMixer++ 预测时间测试结果摘要")
    print("="*60)
    
    print(f"{'批次大小':<10} {'平均时间(ms)':<15} {'每样本(ms)':<15} {'吞吐量(samples/s)':<20}")
    print("-" * 60)
    
    for batch_size, metrics in results.items():
        print(f"{batch_size:<10} {metrics['mean_time_ms']:<15.3f} "
              f"{metrics['per_sample_time_ms']:<15.3f} "
              f"{metrics['throughput_samples_per_sec']:<20.1f}")
    
    # 找出最优配置
    best_throughput_batch = max(results.keys(), 
                               key=lambda x: results[x]['throughput_samples_per_sec'])
    best_latency_batch = min(results.keys(), 
                            key=lambda x: results[x]['per_sample_time_ms'])
    
    print("\n推荐配置:")
    print(f"  最高吞吐量: 批次大小 {best_throughput_batch} "
          f"({results[best_throughput_batch]['throughput_samples_per_sec']:.1f} samples/s)")
    print(f"  最低延迟: 批次大小 {best_latency_batch} "
          f"({results[best_latency_batch]['per_sample_time_ms']:.3f} ms/sample)")

def main():
    """主函数"""
    print("TimeMixer++ 预测时间测试")
    print("="*50)
    
    # 1. 加载和预处理数据
    X_test, y_test, scaler = load_and_preprocess_google_data()
    
    # 2. 加载预训练模型
    model = load_pretrained_model()
    if model is None:
        print("无法加载模型，测试终止")
        return
    
    # 3. 进行预测时间测试
    results = measure_prediction_time(model, X_test)
    
    # 4. 保存和显示结果
    save_results(results)
    print_summary(results)
    
    print("\n测试完成！")

if __name__ == "__main__":
    main()