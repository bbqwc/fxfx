# 云冈项目处理算法库


[![Python Version](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

云冈项目的三维高光谱相关处理算法，包括视场配准、光谱校正、点云融合等

## 功能特性

- 3D相机-高光谱相机视场配准
- 三维高光谱校正
- 点云-高光谱数据融合

## 流程说明
1.分别用三维相机和光谱相机采集多组不同角度、距离的标定板数据，三维相机采集点云数据，光谱相机采集高光谱图像；

2.基于多组标定板的数据，通过标定程序完成三维相机与光谱相机的内外参数标定，从而能够实现点云与高光谱的配准；

3.拍摄多组不同距离下的标准白板数据；

4.将不同距离下的白板数据配准后的三维高光谱进行拼接，形成全局白板三维点云高光谱；

5.拍摄实际样品；

6.对样品的点云和高光谱进行配准；

7.基于白板数据，对样品进行三维反射率校正；

8.客户提供全局点云数据；

9.人工将拍摄的样品局部点云拼接到全局点云中，形成映射关系；

10.基于映射关系，将校正后的样品三维高光谱数据融合到全局点云中；






## 安装

### 通过 pip 安装

```bash
pip install 你的包名

项目名/
├── application/             # 应用端程序
│   ├── demo.py/             # 三维点云可视化演示程序
├── process2/                # 核心算法库
│   ├── registration.py      # 点云与高光谱相机视场配准
│   ├── normalization.py     # 高光谱反射率校正
│   ├── fusion.py            # 点云与高光谱数据融合
├── tests/                   # 测试代码
├── docs/                    # 文档
├── examples/                # 示例代码
└── README.md                # 本文件

```

## 其他
### 三维白板高光谱数据
本地网盘：http://192.168.0.16:5212/s/21ux

# fxfx
