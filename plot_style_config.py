#!/usr/bin/env python3
"""
统一的图表样式配置文件
用于确保所有OODA分析图表具有一致的学术论文风格
"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

# 字体设置
FONT_PATH = Path(__file__).parent.parent / "paper" / "fonts" / "SimSun.ttf"

def setup_academic_style():
    """设置学术论文标准样式"""
    
    # 基础字体设置
    plt.rcParams.update({
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'lines.linewidth': 2.0,
        'lines.markersize': 6,
        'axes.linewidth': 1.2,
        'grid.linewidth': 0.8,
        'grid.alpha': 0.3,
        'axes.grid': True,
        'axes.axisbelow': True,
        'axes.edgecolor': '#333333',
        'axes.labelcolor': '#333333',
        'xtick.color': '#333333',
        'ytick.color': '#333333',
        'text.color': '#333333',
        'axes.unicode_minus': False,
    })
    
    # 尝试设置中文字体
    try:
        if FONT_PATH.exists():
            fm.fontManager.addfont(str(FONT_PATH))
            plt.rcParams['font.sans-serif'] = ['SimSun', 'Arial', 'DejaVu Sans']
            plt.rcParams['font.family'] = 'sans-serif'
            print(f"✓ 成功加载中文字体: {FONT_PATH}")
        else:
            plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
            plt.rcParams['font.family'] = 'sans-serif'
            print("⚠ 中文字体文件不存在，使用英文字体")
    except Exception as e:
        print(f"⚠ 字体设置失败: {e}")
        plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
        plt.rcParams['font.family'] = 'sans-serif'

# 统一的颜色方案（色盲友好、灰度打印友好）
ACADEMIC_COLORS = {
    'alert': '#4A90E2',      # 清醒状态（蓝色）
    'fatigue': '#E74C3C',    # 疲劳状态（红色）
    'blue': '#0173B2',       # 深蓝
    'orange': '#DE8F05',     # 橙色
    'green': '#029E73',      # 绿色
    'red': '#CC3311',        # 红色
    'purple': '#9C27B0',     # 紫色
    'cyan': '#56B4E9',       # 青色
    'gray': '#666666',       # 灰色
    'light_blue': '#56B4E9', # 浅蓝
    'light_orange': '#F0E442', # 浅橙
}

# 统一的图表尺寸配置
FIGURE_SIZES = {
    'single': (8, 6),           # 单图标准尺寸
    'wide': (12, 6),           # 宽图
    'tall': (8, 10),           # 高图
    'large': (12, 8),          # 大图
    'subplot_2x2': (14, 10),   # 2x2子图
    'subplot_1x2': (12, 5),    # 1x2子图
    'subplot_2x1': (12, 8),    # 2x1子图
    'heatmap': (10, 8),        # 热力图
    'correlation': (8, 8),      # 相关性图
}

# 统一的样式参数
STYLE_PARAMS = {
    'boxplot_width': 0.6,
    'bar_width': 0.8,
    'line_width': 2.0,
    'marker_size': 6,
    'alpha': 0.8,
    'grid_alpha': 0.3,
    'legend_alpha': 0.9,
}

def get_figure_size(plot_type='single'):
    """获取指定类型的图表尺寸"""
    return FIGURE_SIZES.get(plot_type, FIGURE_SIZES['single'])

def get_color(color_name):
    """获取指定名称的颜色"""
    return ACADEMIC_COLORS.get(color_name, ACADEMIC_COLORS['blue'])

def apply_standard_formatting(ax, title=None, xlabel=None, ylabel=None):
    """应用标准格式化到轴对象"""
    if title:
        ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12)
    
    # 设置网格
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 设置刻度标签
    ax.tick_params(labelsize=10)
    
    return ax

def save_figure(fig, filepath, dpi=300, bbox_inches='tight'):
    """统一保存图表"""
    fig.savefig(filepath, dpi=dpi, bbox_inches=bbox_inches, 
                facecolor='white', edgecolor='none')
    print(f"✓ 保存图表: {filepath}")

# 初始化样式
setup_academic_style()
