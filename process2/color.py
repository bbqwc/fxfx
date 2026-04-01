


import os
import numpy as np
import cv2 as cv
import cv2
import joblib
import json
from matplotlib import pyplot as plt
import sklearn.svm as svm
from sklearn.model_selection import cross_val_score, GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, confusion_matrix
from sklearn.utils import shuffle
import glob
import sklearn
import pandas as pd
from gx_spectral.visualization import drawer
from gx_spectral import preprocess as gx_preprocess
from scipy.signal import savgol_filter

import spectral
import open3d as o3d
import matplotlib
matplotlib.use('Qt5Agg')

print(sklearn.__version__)
print()

from scipy import interpolate
import numpy as np

# 加载CIE标准数据（需提前准备）
# cie_data = np.loadtxt('cie_1931.csv', delimiter=',')  # 波长, x_bar, y_bar, z_bar
# cie_wavelengths = cie_data[:, 0]
# x_bar = cie_data[:, 1]
# y_bar = cie_data[:, 2]
# z_bar = cie_data[:, 3]

# # 插值使光谱数据与CIE函数波长对齐
# f_x = interpolate.interp1d(cie_wavelengths, x_bar, bounds_error=False, fill_value=0)
# f_y = interpolate.interp1d(cie_wavelengths, y_bar, bounds_error=False, fill_value=0)
# f_z = interpolate.interp1d(cie_wavelengths, z_bar, bounds_error=False, fill_value=0)

# # 计算XYZ（假设使用D65光源）
# d65 = np.loadtxt('d65_illuminant.csv')  # 波长, 强度
# d65_interp = interpolate.interp1d(d65[:,0], d65[:,1], bounds_error=False, fill_value=0)

# k = 100 / np.sum(y_bar * d65_interp(cie_wavelengths))  # 归一化系数
# X = k * np.sum(reflectance * f_x(wavelengths) * d65_interp(wavelengths))
# Y = k * np.sum(reflectance * f_y(wavelengths) * d65_interp(wavelengths))
# Z = k * np.sum(reflectance * f_z(wavelengths) * d65_interp(wavelengths))
import numpy as np
import colour
from colour import MSDS_CMFS, SDS_ILLUMINANTS

import numpy as np
from scipy import interpolate

def interpolate_spectrum(wavelengths, reflectance, new_wavelengths=np.arange(400,701,1), method='linear'):
    """
    光谱数据插值到目标波长
    :param wavelengths: 原始波长数组
    :param reflectance: 原始反射率数组
    :param new_wavelengths: 目标整数波长数组（如np.arange(400,701,1)）
    :param method: 插值方法 ('linear', 'cubic', 'nearest')
    :return: 插值后的反射率数组
    """
    # 处理边界值（避免外插）
    valid_range = (new_wavelengths >= wavelengths.min()) & (new_wavelengths <= wavelengths.max())
    new_wavelengths = new_wavelengths[valid_range]
    
    # 创建插值函数
    interp_func = interpolate.interp1d(
        wavelengths,
        reflectance,
        kind=method,
        bounds_error=False,
        fill_value=(reflectance[0], reflectance[-1])  # 边界外使用最近值
    )
    
    return new_wavelengths, interp_func(new_wavelengths)
spec = np.linspace(400, 700, 100)
reflectance = np.random.rand(len(spec))
new_wavelengths = np.arange(400, 701, 1)
pos, val = interpolate_spectrum(spec, reflectance, new_wavelengths)
plt.figure()
plt.plot(spec, reflectance, color='r')
plt.plot(pos, val, color='b')


def spectrum_to_srgb(wavelengths, reflectance, illuminant="D65"):
    """
    将反射光谱转换为sRGB颜色
    :param wavelengths: 波长数组（nm），如np.arange(400, 701, 10)
    :param reflectance: 对应波长的反射率数组（0-1）
    :param illuminant: 光源类型（默认为D65）
    :return: sRGB颜色值（0-1范围）
    """
    # 1. 加载CIE 1931标准观察者和光源数据
    cmfs = MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
    illuminant = SDS_ILLUMINANTS[illuminant]

    # 2. 创建光谱分布对象
    sd = colour.SpectralDistribution(
        dict(zip(wavelengths, reflectance)),
        name="Sample Reflectance"
    )

    # 3. 计算三刺激值XYZ
    XYZ = colour.sd_to_XYZ(
        sd,
        cmfs,
        illuminant,
        shape=colour.SpectralShape(360, 780, 1)  # 插值范围
    ) / 100  # 归一化到[0,1]

    # 4. XYZ转sRGB
    RGB = colour.XYZ_to_sRGB(
        XYZ,
        illuminant=illuminant,
        apply_cctf_encoding=True  # 自动应用伽马校正
    )

    return np.clip(RGB, 0, 1)  # 确保值在[0,1]范围内

import numpy as np
import colour
from colour import MSDS_CMFS, SDS_ILLUMINANTS
from scipy import interpolate

import numpy as np
import colour
from colour import MSDS_CMFS, SDS_ILLUMINANTS
from scipy import interpolate

def spectrum_to_rgb(wavelengths, reflectance, illuminant="D65", method='linear'):
    """
    将反射光谱转换为sRGB颜色（100%可运行版）
    
    参数:
        wavelengths : numpy.ndarray
            波长数组（单位：nm），如np.arange(400, 701, 5)
        reflectance : numpy.ndarray
            对应波长的反射率（0-1范围）
        illuminant : str, 可选
            光源类型（默认"D65"）
        method : str, 可选
            插值方法（'linear', 'cubic', 'nearest'）
    
    返回:
        numpy.ndarray: sRGB值（0-1范围）
    """
    # --- 1. 数据验证 ---
    assert len(wavelengths) == len(reflectance), "波长和反射率长度必须相同"
    assert np.all(reflectance >= 0), "反射率不能为负数"
    
    # --- 2. 加载标准数据（修正点1：使用新版API）---
    cmfs = MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
    illuminant = SDS_ILLUMINANTS[illuminant] if isinstance(illuminant, str) else illuminant
    
    # --- 3. 波长插值对齐 ---
    # CIE标准观察者函数的波长范围
    cie_wavelengths = cmfs.domain
    
    
    # 插值到CIE的波长范围
    interp_func = interpolate.interp1d(
        wavelengths,
        reflectance,
        kind=method,
        bounds_error=False,
        fill_value=0.0
    )
    refl_interp = interp_func(cie_wavelengths)
    
    # --- 4. 创建光谱分布对象（修正点2：使用正确构造函数）---
    sd = colour.SpectralDistribution(
        dict(zip(cie_wavelengths, refl_interp)),
        name="Interpolated Spectrum",
        strict_name=True  # 确保波长严格匹配
    )
    
    # --- 5. 计算三刺激值XYZ ---
    XYZ = colour.sd_to_XYZ(
        sd,
        cmfs,
        illuminant,
        shape=colour.SpectralShape(360, 830, 1)
    ) / 100
    
    # --- 6. XYZ转sRGB（修正点3：使用新版转换函数）---
    RGB = colour.XYZ_to_sRGB(
        XYZ,
        apply_cctf_encoding=True
    )
    
    return np.clip(RGB, 0, 1)

# 示例使用（测试数据）
if __name__ == "__main__":
    # 安装必要库（如果尚未安装）
    try:
        import colour
    except ImportError:
        print("正在安装colour-science库...")
        import subprocess
        subprocess.run(["pip", "install", "colour-science>=0.4.2"])
        import colour
        from colour import MSDS_CMFS, SDS_ILLUMINANTS
    
    # 创建测试光谱（植被反射曲线）
    wavelengths = np.arange(400, 701, 5)
    reflectance = np.where(
        (wavelengths >= 500) & (wavelengths <= 600),
        0.8 - 0.3 * np.exp(-(wavelengths - 550)**2 / 1000),
        0.1 + 0.05 * np.sin(wavelengths * 0.05)
    )
    
    # 计算RGB
    rgb = spectrum_to_rgb(wavelengths, reflectance)
    print(f"转换结果 (sRGB): {np.round(rgb, 4)}")
    
    # 可视化
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    plt.plot(wavelengths, reflectance, 'g-', label='反射光谱')
    plt.title(f"光谱→sRGB: {np.round(rgb, 3)}")
    plt.xlabel("波长 (nm)")
    plt.ylabel("反射率")
    plt.legend()
    plt.show()
