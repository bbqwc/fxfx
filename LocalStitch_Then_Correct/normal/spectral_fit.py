import gc
import numpy as np
from tqdm import tqdm
import sklearn
from spectral_fit_util import front_fit, process_spec2, back_fix
from pathlib import Path
from scipy.signal import savgol_filter
from numpy.lib.stride_tricks import sliding_window_view
import re
from merge_result import merge_hs_to_result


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

factor = 0.5


def parallel_moving_quantile(data, window_size, quantile):
    if data.ndim == 1:
        data = data.reshape(1, -1)

    n_rows, n_points = data.shape

    # 计算实际窗口长度（确保对称）
    window_length = window_size // 2 * 2 + 1
    pad_left = window_size // 2
    pad_right = window_size // 2

    # 填充数组边界（每行独立填充）
    padded_data = np.pad(data.astype(float),
                         ((0, 0), (pad_left, pad_right)),
                         mode='constant',
                         constant_values=np.nan)

    # 创建滑动窗口视图 - 三维数组 [n_rows, n_windows, window_length]
    windows = sliding_window_view(
        padded_data, window_shape=window_length, axis=1)

    # 向量化计算分位数（忽略NaN）
    return np.nanquantile(windows, quantile, axis=2)


def envelope_quantile(x, y, window_size=50, quantile=0.75):
    envelope = parallel_moving_quantile(y, window_size, quantile)

    envelope_smoothed = savgol_filter(
        envelope, min(51, len(x)//10), polyorder=3)
    return envelope_smoothed


def spectral_fit(data_root, save_root):

    hs_path_list = [x for x in data_root.glob("hs_*")]
    hs_path_list = sorted(hs_path_list, key=lambda x: int(
        re.search(r'hs_(\d+)\.npy', x.name).group(1)))
    for j in range(len(hs_path_list)):
        idx = re.search(r'hs_(\d+)\.npy', hs_path_list[j].name).group(1)
        save_path = data_root / f"result{idx}.tdhs.npy"
        if save_path.exists():
            continue
        print(hs_path_list[j])
        specs = np.load(hs_path_list[j], mmap_mode='r')[:]
        pchs = np.zeros((specs.shape[0], 300))  # 10个额外的属性,300个光谱波段
        import time
        t0 = time.time()
        near_specs = front_fit(specs)
        del specs
        params = np.array(None)
        print(f"初步拟合完成，耗时 {time.time()-t0:.2f} 秒，开始逐条精细处理...")
        t0 = time.time()
        # for i in tqdm(range(len(pchs))):
        #     near_spec = near_specs[i]*0.5
        #     prefect_spec, params = process_spec2(
        #         wavelengths, near_spec, i, params)
        #     pchs[i, :] = prefect_spec
        near_spec = near_specs*0.5
        prefect_spec, params = process_spec2(
            wavelengths, near_spec, 0, params)
        pchs[:, :] = prefect_spec
        spec_max = np.max(pchs[:, :], axis=1)
        max_index = np.where(spec_max>1)[0]
        para = 0.99 / spec_max[max_index]
        for i, ind in enumerate(max_index):
            pchs[ind] = pchs[ind]*para[i]
        pchs[:, :] = back_fix(pchs[:, :])
        pchs[:, :] = savgol_filter(pchs[:, :], 50, 3)
        print(f"光谱处理完成，耗时 {time.time()-t0:.2f} 秒，开始保存...")
        # pchs[:,10:] = envelope_quantile(wavelengths, pchs[:,10:])
        pchs = np.array(pchs)
        np.save(save_path, pchs)
        print(f"成功保存：{save_path}")
        del pchs, near_specs
        gc.collect()

    merge_hs_to_result(data_root, save_root)
    print("=============================================================")
    print(f"{data_root} 计算完成")
    print("=============================================================")
    return data_root


if __name__ == '__main__':
    data_root = Path(
        '/mnt/disk0/重点处理区域数据/img_data/第7窟顶部大宫格/06-07-01_20250723104917/split')
    save_root = Path("/mnt/disk0/重点处理区域数据/img_result/第7窟顶部大宫格")

    spectral_fit(data_root, save_root)
