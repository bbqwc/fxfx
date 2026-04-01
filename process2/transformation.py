

import time
from scipy.spatial import KDTree
from color import spectrum_to_srgb, spectrum_to_rgb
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
# from gx_spectral.visualization import drawer
# from gx_spectral import preprocess as gx_preprocess
from scipy.signal import savgol_filter

import spectral
import open3d as o3d
import matplotlib

print(sklearn.__version__)
print()

# 波长坐标
wavelengths = np.array([387.014893, 389.312164, 391.606842, 393.898926, 396.188446, 398.475403, 400.759888, 403.041870, 405.321381, 407.598480, 409.873138, 412.145386, 414.415283, 416.682831, 418.948029, 421.210968, 423.471588, 425.729980, 427.986115, 429.856934, 432.064880, 434.592041,
                        436.957367, 439.223145, 441.467560, 443.748779, 446.052704, 448.307098, 450.491760, 452.695526, 454.928497, 457.153137, 459.341949, 461.537720, 463.765045, 466.024536, 468.249847, 470.467560, 472.680969, 474.909546, 477.133728, 479.338531, 481.526855, 483.728912, 485.960541, 488.213501, 490.450256, 492.675781, 494.889038,
                        497.106445, 499.322540, 501.511871, 503.687836, 505.840973, 507.994385, 510.142151, 512.307617, 514.478882, 516.663757, 518.824341, 520.988098, 523.147827, 525.332886, 527.516724, 529.698486, 531.852539, 534.007141, 536.167297, 538.351257, 540.553467, 542.751221, 544.952271, 547.151855,
                        549.326599, 551.502136, 553.666504, 555.814697, 557.959900, 560.092651, 562.223755, 564.355957, 566.498352, 568.648010, 570.780151, 572.897644, 575.034668, 577.180908, 579.337402, 581.493164, 583.629150, 585.759583, 587.908081, 590.052917, 592.205444, 594.371887, 596.550354, 598.728149,
                        600.888306, 603.033752, 605.164673, 607.300598, 609.424866, 611.531860, 613.634827, 615.768188, 617.893188, 619.996582, 622.118896, 624.257629, 626.390198, 628.515442, 630.645386, 632.759766, 634.886902, 637.015259, 639.133911, 641.268433, 643.401184, 645.538025, 647.702759, 649.877686,
                        652.020996, 654.157471, 656.270081, 658.384888, 660.491272, 662.583313, 664.691223, 666.800171, 668.914429, 671.019348, 673.105469, 675.217896, 677.338501, 679.450317, 681.559998, 683.660034, 685.756470, 687.865662, 689.987854, 692.107361, 694.239197, 696.378540, 698.513733, 700.650818,
                        702.767822, 704.933044, 707.057190, 709.150757, 711.233887, 713.305664, 715.392334, 717.486938, 719.583374, 721.678772, 723.777893, 725.868652, 727.975342, 730.085327, 732.193787, 734.295471, 736.396179, 738.487000, 740.598755, 742.725220, 744.853516, 746.999390, 749.156311, 751.286499,
                        753.426331, 755.567505, 757.672180, 759.749451, 761.827271, 763.912598, 765.982971, 768.051208, 770.130310, 772.222778, 774.322449, 776.411499, 778.496704, 780.601196, 782.699951, 784.798218, 786.880554, 788.958130, 791.059082, 793.177246, 795.326111, 797.447021, 799.580383, 801.710022,
                        803.826904, 805.919739, 807.983765, 810.058105, 812.145508, 814.200134, 816.265198, 818.339966, 820.415283, 822.497681, 824.568420, 826.651062, 828.746460, 830.836548, 832.918396, 834.993835, 837.066223, 839.159729, 841.279968, 843.405518, 845.532410, 847.661682, 849.787048, 851.892578,
                        853.966370, 856.059021, 858.136597, 860.198425, 862.255737, 864.322693, 866.394043, 868.456604, 870.531433, 872.615723, 874.686584, 876.752319, 878.813171, 880.895447, 882.976990, 885.041321, 887.133728, 889.251892, 891.370178, 893.495728, 895.629883, 897.727661, 899.820251, 901.877563,
                        903.963257, 906.011902, 908.053833, 910.104492, 912.185242, 914.261963, 916.328003, 918.380371, 920.436523, 922.513489, 924.548889, 926.607300, 928.671204, 930.752197, 932.815796, 934.924927, 937.025391, 939.160522, 941.255798, 943.384766, 945.452698, 947.495789, 949.576355, 951.625427,
                        953.679993, 955.720032, 957.755188, 959.824036, 961.867493, 963.927673, 966.021667, 968.083374, 970.126160, 972.178345, 974.224243, 976.282104, 978.358276, 980.469238, 982.595093, 984.735840, 986.813354, 988.893982, 991.009827, 993.030945, 995.104065, 997.091614, 999.137329, 1001.158997,
                        1003.239502, 1005.193481, 1007.243835, 1009.293335, 1011.341919, 1013.389648, 1015.436462, 1017.482422, 1019.527405, 1021.571411, 1023.614502
                        ])

selection_points = []
tree = None
target_tree = None

def find_nearest_point_kdtree(query_point, point_cloud, type='hyper'):
    """
    使用KDTree查找最近点

    参数和返回值同上
    """
    if type == 'hyper':
        global tree
        if tree is None:
            t0 = time.time()
            tree = KDTree(point_cloud)
            print(f'KDTree built in {time.time() - t0:.2f} seconds')
        query_tree = tree
    else:
        global target_tree
        if target_tree is None:
            t0 = time.time()
            target_tree = KDTree(point_cloud)
            print(f'KDTree built in {time.time() - t0:.2f} seconds')
        query_tree = target_tree
    min_distance, nearest_index = query_tree.query(query_point)
    nearest_point = point_cloud[nearest_index]

    return nearest_point, min_distance, nearest_index



def voxel_downsample(points, voxel_size):
    """
    体素网格降采样
    :param points: 原始点云
    :param voxel_size: 体素大小
    :return: 降采样后的点云
    """
    # 计算每个点所在的体素
    voxels = np.floor(points / voxel_size)

    # 找到唯一体素
    unique_voxels, indices = np.unique(voxels, axis=0, return_index=True)

    # 取每个体素中的第一个点作为代表
    return indices


DOWN_VOXEL_SIZE = 1  # 下采样体素大小,可以根据需要调整


def combine_and_downsample_pchs(root_path):
    """合并多个点云高光谱数据,并进行下采样
    @param root_path: 数据集根目录
    @param downsample_rate: 下采样率,默认10
    @return: 多维数组,每行为一个点,格式为:[x, y, z, r, g, b, 
        dist(配准距离), hr, hg, hb(高光谱生成的rgb颜色), spec1, spec2, ..., specN(每个点的光谱)]
    """
    sub_pcs = sorted(glob.glob(os.path.join(root_path, '*', '*.ply')))
    sub_hs = sorted(glob.glob(os.path.join(root_path, '*', 'norm_specs.npy')))
    # 先对每个局部点云和高光谱进行降采样
    down_pts = None
    down_colors = None
    down_hs = None
    for i, (pc_f, hs_f) in enumerate(zip(sub_pcs, sub_hs)):
        print(f'Processing {i+1}/{len(sub_pcs)}: {os.path.basename(pc_f)}')
        # name = os.path.basename(pc_f).split('.')[0]
        # if not (name.startswith('05-04') or name.startswith('08-04')):
        #     continue
        pcd = o3d.io.read_point_cloud(pc_f)
        pts = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)
        hs = np.load(hs_f)
        if down_pts is None:
            down_pts = pts
            down_colors = colors
            down_hs = hs
        else:
            down_pts = np.concatenate((down_pts, pts), axis=0)
            down_colors = np.concatenate((down_colors, colors), axis=0)
            down_hs = np.concatenate((down_hs, hs), axis=0)
        idx = voxel_downsample(
            down_pts, voxel_size=DOWN_VOXEL_SIZE)  # 体素大小可以根据需要调整
        print(
            f'Original points: {len(down_pts)}, Downsampled points: {len(down_pts[idx])}')
        down_pts = down_pts[idx]
        down_colors = down_colors[idx]
        down_hs = down_hs[idx]
    return down_pts, down_colors, down_hs


DIST_THRESHHOLD = 10
def gen_pchs(root_path):
    """生成点云高光谱数据
    @param root_path: 数据集根目录
    @return: 多维数组,每行为一个点,格式为:[x, y, z, r, g, b, 
        dist(配准距离), hr, hg, hb(高光谱生成的rgb颜色), spec1, spec2, ..., specN(每个点的光谱)]
    """
    pc_f = glob.glob(rf'{root_path}/*.ply')
    if len(pc_f) != 1:
        raise Exception(f'point cloud file not found in {root_path}')
    pcd = o3d.io.read_point_cloud(pc_f[0])
    print(f'Loaded point cloud from {pc_f[0]}')
    print(f'Point cloud has {len(pcd.points)} points')
    down_pcd = pcd.voxel_down_sample(
        voxel_size=DOWN_VOXEL_SIZE)  # 体素大小可以根据需要调整
    print(f'Downsampled point cloud has {len(down_pcd.points)} points')
    down_pt, down_colors, down_hs = combine_and_downsample_pchs(root_path)

    np.save(os.path.join(root_path, 'down_pt_raw.npy'), down_pt)
    np.save(os.path.join(root_path, 'down_color_raw.npy'), down_colors)
    np.save(os.path.join(root_path, 'down_hs_raw.npy'), down_hs)
    # np.save(os.path.join(root_path, 'down_hs_norm_raw.npy'), down_hs)
    # down_pt = np.load(os.path.join(root_path, 'down_pt_raw.npy'))
    # down_colors = np.load(os.path.join(root_path, 'down_color_raw.npy'))
    # down_hs = np.load(os.path.join(root_path, 'down_hs_norm_raw.npy'))

    pchs = np.empty((len(down_pcd.points), 10 + 300))  # 10个额外的属性,300个光谱波段
    import time
    t0 = time.time()
    points = np.asarray(down_pcd.points)
    colors = np.asarray(down_pcd.colors)
    for i, pt in enumerate(points):
        if i % 5000 == 0:
            print(f'...Processing point {i/len(points)*100}%')
            print(time.time() - t0)
            t0 = time.time()
        pchs[i, :3] = pt  # x, y, z
        pchs[i, 3:6] = colors[i]
        nearest_point, dist, nearest_index = find_nearest_point_kdtree(
            pt, down_pt)
        near_spec = down_hs[nearest_index]
        pchs[i, 6] = dist
        # 光谱数据转为RGB颜色
        # pchs[i, 7:10] = near_spec[[104,83,53]] # hr, hg, hb
        factor = 0.5
        if dist > DIST_THRESHHOLD:
            # 使用BT.601系数计算亮度
            r1, g1, b1 = colors[i]
            lum1 = 0.299 * r1 + 0.587 * g1 + 0.114 * b1
            # 在目标点云中寻找最接近的具有高光谱的点
            _, _, dst_index = find_nearest_point_kdtree(nearest_point, points, 'destination')
            r2, g2, b2 = colors[dst_index]
            lum2 = 0.299 * r2 + 0.587 * g2 + 0.114 * b2
            factor = 0.5*lum1 / lum2
        rgb = spectrum_to_rgb(wavelengths, near_spec*factor)
        pchs[i, 7:10] = rgb
        pchs[i, 10:] = near_spec
    pchs = np.array(pchs)
    return pchs


def test(root):
    pchs = gen_pchs(root)
    print('----------------')
    print(pchs.shape)
    np.save(os.path.join(root, 'result.tdhs'), pchs)
    print('end')

if __name__ == '__main__':
    data_root = 'regis_result\第7窟顶部大宫格'
    test(data_root)
