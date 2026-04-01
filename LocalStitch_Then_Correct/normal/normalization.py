import time
from scipy.spatial import KDTree
import numpy as np
import os
from scipy.optimize import curve_fit
import glob
from pathlib import Path

ref_data_path = Path(__file__).absolute().parent.parent

ref_dists = np.load(ref_data_path / 'ref_dists.npy')
ref_points0 = np.load(ref_data_path/'ref_points.npy', allow_pickle=True)
ref_specs0 = np.load(ref_data_path / 'ref_specs.npy', allow_pickle=True)
ref_points = np.concatenate(ref_points0, axis=0)
ref_specs = np.concatenate(ref_specs0, axis=0)


print(ref_points.shape, ref_specs.shape)
print(ref_dists.shape, ref_points0.shape, ref_specs0.shape)

total = np.sum([len(p) for p in ref_points0])
print('总点数:', total)

DOWN_VOXEL_SIZE = 2  # 下采样体素大小,可以根据需要调整
# 点云数据可视化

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

def find_nearest_pt_spec(obj_pts, ref_pts, ref_specs, return_index=False):
    # 基于全部的白板数据，找到最接近的点
    tree = KDTree(ref_pts)
    t0 = time.time()
    dist, idx = tree.query(obj_pts)
    print(f'find_nearest_pt_spec time: {time.time() - t0:.4f}s')
    print(dist.shape, idx.shape)
    print(ref_pts[idx].shape)
    if return_index:
        return ref_specs[idx], dist, idx
    else:
        return ref_specs[idx], dist

# 对于白板缺失的区域，以m幂数衰减分布进行预估
def power_decay(x, a, b, c):
    return a * x**(-b) + c

def _fetch_decay(ref_dists, ref_specs, ref_tree):
    # 用于估算强度衰减的分布, 这里取各个距离下的(0,0)点的光谱进行估计
    decay_sps = []
    for d in ref_dists:
        _, idx = ref_tree.query((0, 0, d))
        decay_sps.append(ref_specs[idx])
    decay_sps = np.array(decay_sps)

    x = ref_dists
    # 取中间波段
    y = decay_sps[:, 150]
    params, _ = curve_fit(power_decay, x, y, p0=[100, 1, 0])
    return params

ref_tree = KDTree(ref_points[:, :3])
decay_params = _fetch_decay(ref_dists, ref_specs, ref_tree)

# 对三维点云数据进行反射校正
def find_closest_ref_v4(sample_xyz, sample_normal):
    result_ref, result_dist, index = find_nearest_pt_spec(sample_xyz, ref_points[:, :3], ref_specs, return_index=True)
    z = sample_xyz[:, 2]
    result_ref = np.array(result_ref, dtype=np.float32)
    for i in range(len(result_ref)):
        # if i % 5000 == 0:
        #     print(f'Processing {i/total*100}%...')
        near_pt = ref_points[index[i]]

        if result_dist[i] > 10:
            # 如果近邻点的距离超过阈值，则进行强度衰减的估计
            factor = power_decay(z[i], *decay_params) / power_decay(near_pt[2], *decay_params)
            # factor = 1
            result_ref[i] *= factor
            # result_dist[i] = abs(z[i] - near_pt[2])
            result_dist[i] = np.sqrt(np.sum(np.square(sample_xyz[i]- near_pt[:3])))

    return result_ref, result_dist

from pathlib import Path
divide_param = 1
def spectral_correction(data_root):
    fs1 = sorted([x for x in data_root.glob("*/3d_data.npy")])
    fs2 = sorted([x for x in data_root.glob("*/hyper_data.npy")])
    for i, (f1,f2) in enumerate(zip(fs1[:], fs2[:])):
        file_path = f1.with_name('norm_specs.npy')
        file_path2 = f1.with_name('done_norm_specs.npy')
        dist_path = f1.with_name('fit_dist.npy')
        split_dir = f1.parent / "split"

        if (os.path.exists(file_path) or os.path.exists(file_path2)) and os.path.exists(dist_path):
            if not split_dir.exists():
                os.mkdir(f1.parent / "split")
            continue

        print(f"第{i+1}个：========================================")
        print(f1, f2)
        pts = np.load(f1)
        specs = np.load(f2)
        ref, dist = find_closest_ref_v4(pts[:, :3], pts[:, 3:6])
        
        norm_specs = np.divide(specs, ref, where=ref>divide_param, dtype=np.float32)
        
        print(specs.shape, ref.shape, norm_specs.shape)
        print('save path', file_path)
        np.save(file_path, norm_specs)
        np.save(dist_path, dist)
        if not split_dir.exists():
            os.mkdir(f1.parent / "split")

if __name__ == "__main__":
    data_root = Path("/mnt/disk0/重点处理区域数据/img_data/第7窟顶部大宫格/")
    spectral_correction(data_root)
