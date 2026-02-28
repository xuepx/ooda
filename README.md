# OpenDriver数据集OODA相位分析

本目录包含针对OpenDriver数据集的完整OODA（观察-定向-决策-行动）相位分析代码，实现论文中提出的驾驶员疲劳评估方法。

## 目录结构

```
analyst/
├── opendriver_ooda_analysis.py  # 主分析脚本
├── config.yaml                   # 配置文件
├── README.md                     # 本文档
└── requirements.txt              # Python依赖
```

## 功能模块

### 1. 数据加载 (`OpenDriverDataLoader`)
- 支持加载OpenDriver格式的CSV数据
- 自动识别字段（时间戳、方向盘、ECG、标签等）
- 如果数据不存在，自动生成示例数据用于测试

### 2. 自适应事件检测 (`AdaptiveEventDetector`)
- 基于MAD z-score的鲁棒阈值检测
- 支持分位数阈值方法
- 不应期机制防止重复触发
- 可配置的检测参数

### 3. OODA相位特征提取 (`OODAPhaseExtractor`)
- 四个相位的时间窗口分段：
  - **Observe**: -1200ms 到 -800ms
  - **Orient**: -800ms 到 -300ms
  - **Decide**: -300ms 到 0ms
  - **Act**: 0ms 到 +600ms

- 提取的特征类型：
  - **时域特征**: 均值、标准差、最大值、RMS、范围
  - **频域特征**: 漂移频带功率(0.1-0.3Hz)、颤动频带功率(3.0-8.0Hz)
  - **HRV特征**: 心率均值、RR间期标准差、RMSSD、pNN50

### 4. 统计分析 (`OODAStatisticalAnalyzer`)
- 效应量计算：Cohen's d、Cliff's delta
- 统计显著性检验：Mann-Whitney U检验
- AUC计算
- 多重比较校正（Benjamini-Hochberg FDR）
- 详细的统计摘要报告

### 5. 可视化 (`OODAVisualizer`)
- 相位对比箱线图
- 效应量热力图
- 学术论文标准配色
- 高分辨率输出（300 DPI）

## 使用方法

### 基本用法

```bash
# 运行完整分析
python opendriver_ooda_analysis.py
```

### 自定义配置

编辑 `config.yaml` 文件修改参数：

```yaml
# 修改OODA相位窗口
ooda_phases:
  Observe:
    start: -1.2
    end: -0.8

# 修改事件检测阈值
event_detection:
  mad_threshold: 3.0
  refractory_period: 1.0
```

## 输出结果

分析完成后，结果保存在 `outputs/opendriver_analysis/` 目录：

```
outputs/opendriver_analysis/
├── ooda_features.csv              # 提取的特征矩阵
├── Observe_steer_std.png          # Observe相位对比图
├── Orient_steer_std.png           # Orient相位对比图
├── Decide_steer_std.png           # Decide相位对比图
├── Act_steer_std.png              # Act相位对比图
└── phase_effect_heatmap.png       # 效应量热力图
```

## 分析流程

```
1. 数据加载
   ↓
2. 自适应事件检测（MAD z-score）
   ↓
3. OODA相位分段
   ↓
4. 多模态特征提取
   ├─ 方向盘动力学特征
   ├─ 频域特征
   └─ ECG/HRV特征
   ↓
5. 统计分析
   ├─ 效应量计算
   ├─ 显著性检验
   └─ AUC评估
   ↓
6. 可视化与报告生成
```

## 核心算法

### MAD z-score事件检测

```python
median = np.median(signal)
mad = np.median(np.abs(signal - median))
z_score = |signal - median| / (1.4826 * MAD)
event = z_score > threshold
```

### Cohen's d效应量

```python
pooled_std = sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
cohen_d = (mean1 - mean2) / pooled_std
```

### Cliff's delta效应量

```python
dominance = sum(x > y for x in group1 for y in group2)
cliff_delta = (2*dominance - n1*n2) / (n1*n2)
```

## 扩展功能

### 添加新特征

在 `OODAPhaseExtractor` 类中添加新的特征提取方法：

```python
def extract_custom_feature(self, signal):
    # 自定义特征计算
    return custom_value
```

### 添加新的统计检验

在 `OODAStatisticalAnalyzer` 类中添加：

```python
def custom_statistical_test(self, group1, group2):
    # 自定义统计检验
    return statistic, p_value
```

### 添加新的可视化

在 `OODAVisualizer` 类中添加：

```python
def plot_custom_visualization(self, data):
    # 自定义可视化
    plt.savefig(self.output_dir / 'custom_plot.png')
```

## 依赖要求

```
numpy>=1.20.0
pandas>=1.3.0
scipy>=1.7.0
scikit-learn>=0.24.0
matplotlib>=3.4.0
seaborn>=0.11.0
pyyaml>=5.4.0
```

安装依赖：
```bash
pip install -r requirements.txt
```