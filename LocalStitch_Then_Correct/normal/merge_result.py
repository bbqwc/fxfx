from pathlib import Path
import numpy as np
import os
import json
from tqdm import tqdm
import mmap
import shutil
import re
import cv2
from spectral.io import envi

dtype_map = {
    'float64': np.float64,
    'float32': np.float32,
    'int64': np.int64,
    'int32': np.int32,
    'uint8': np.uint8,
    # 添加其他需要支持的数据类型
}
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


def save_and_move_result(data_root, save_root):
    result_root = [x for x in data_root.glob("0*/split") if x.is_dir()]
    for r_r in result_root:
        save_r = save_root / r_r.parent.name
        if not save_r.exists():
            save_r.mkdir(parents=True)
        r_path = [x for x in r_r.glob("result*.npy")]
        r_path = sorted(r_path, key=lambda x: int(
            re.search(r'result(\d+)\.npy', x.name).group(1)))

        # 读取splited 结果
        pc = []
        save_path = save_r / "norm_specs.npy"
        if save_r.exists():
            continue
        for r_p in r_path:
            pc.append(np.load(r_p))
        pc = np.vstack(pc)

        # 合并保存
        np.save(save_path, pc)
        shutil.copy(r_r/"3d_data.npy", save_r / "3d_data.npy")
        shutil.copy(r_r/"index.npy", save_r / "index.npy")

    return save_path


def shape_recover(index_data, hyper_data, shape):
    '''
    Parameters
    ----------
    index_data : numpy array
        index.npy
    hyper_data : numpy array
        hyper_data.npy
    xyz_data : numpy array
        3D_data.npy

    Returns
    -------
    hyper_data:(N,204)-->(512,512,204)
    3D_data:(N,3)-->(512,512,3)
    '''
    hyper_output = np.zeros((shape[0], shape[1], 300), dtype=np.float32)
    for i in range(len(index_data[:, 0])):
        hyper_output[int(index_data[i, 1]), int(
            index_data[i, 0]), :] = hyper_data[i, :]
    return hyper_output

def lightning_fast_fill(image):
    """
    闪电速度填充 - 直接使用卷积均值
    """
    import cv2
    
    result = image.copy()
    # 对每个通道分别处理
    channel_zero_mask = (image[:, :, 100]== 0)
    channel_zero_mask = np.squeeze(channel_zero_mask)
    for ch in range(image.shape[2]):
        channel = image[:, :, ch].astype(np.float32)
        channel = np.squeeze(channel)
        
        # 创建当前通道的零值掩码
        
        # if not np.any(channel_zero_mask):
        #     continue
        
        # 使用均值滤波（快速）
        # mean_filtered = cv2.blur(channel, (7, 7))
        # mean_filtered = cv2.max(channel, (7, 7))
        kernel = np.ones((3, 3), np.uint8)
        mean_filtered = cv2.dilate(channel, kernel)
        
        # 只替换零值位置
        result[channel_zero_mask, ch] = mean_filtered[channel_zero_mask]
    
    return result

def merge_hs_to_result(data_root, save_root):
    result_root = [x for x in data_root.glob("*/split") if x.is_dir()]
    for r_r in result_root:
        save_r = save_root / r_r.parent.name
        save_path = save_r / "norm_hyper_image.hdr"
        if save_path.exists():
            print(rf'数据已存在，跳过, {save_path}')
            continue
        hs_path = [x for x in r_r.glob("result*")]
        hs_path = sorted(hs_path, key=lambda x: int(
            re.search(r'result(\d+)\.tdhs.npy', x.name).group(1)))
        hs = []
        for h_p in hs_path:
            hs.append(np.load(h_p))
        hs = np.vstack(hs, dtype=np.float32)
        np.save(save_r / "final_norm_specs.npy", hs)
        # np.save(save_path, hs)
        im_f = r_r.parent.glob('hyper*.png')
        im_f = next(im_f)
        shape = cv2.imread(str(im_f)).shape
        hsi = shape_recover(np.load(r_r.parent/"index.npy"), hs, shape)
        hsi = lightning_fast_fill(hsi)
        envi.save_image(
            # fr'{file_dir}\hyper-norm-expand2.hdr',  # Output file name (including extension)
            save_path,
            hsi,  # NumPy array containing the image data
            # Data type of the image (e.g., uint8, uint16, float32)
            dtype=np.float32,
            force=True,  # Overwrite existing files if they exist
            ext='spe',  # File extension for the image file
            interleave='bil',  # Interleave format (bil, bip, or bsq)
            byteorder=0,  # Byte order (1 for little-endian, 1 for big-endian)
            metadata={'wavelength': wavelengths, 'description': 'GX saved image',
                      'default bands': '{104,84,53}'}  # Optional metadata dictionary
        )
        shutil.rmtree(r_r)

        # shutil.copy(r_r.parent/"3d_data.npy", save_r / "3d_data.npy")
        # shutil.copy(r_r.parent/"index.npy", save_r / "index.npy")


def merge_result(data_root, save_root):

    sub_bin_path, sub_json_path = save_and_move_result(data_root, save_root)
    # sub_bin_path = [x for x in data_root.glob("0*/split/total_result.bin")]
    # sub_json_path = [x for x in data_root.glob("0*/split/filehead1.json")]

    if not save_root.exists():
        save_root.mkdir(parents=True)
    save_path = save_root / "rawdata1.bin"
    json_path = save_root / "filehead1.bin"

    with open(save_path, 'wb') as out_f:
        for file in sub_bin_path:
            with open(file, 'r+b') as in_f:
                # 创建内存映射而非读取整个文件
                mm = mmap.mmap(in_f.fileno(), 0, access=mmap.ACCESS_READ)
                out_f.write(mm)
                mm.close()
    lenth = 0
    width = 0
    for sub_json in sub_json_path:
        with open(sub_json, "r", encoding="UTF-8") as f:
            head = json.load(f)
            lenth += head["SplitLenth"]
            width += head["SplitWidth"]
    file_json = {
        "SplitLenth": lenth,
        "SplitWidth": width,
        "dtype": head["dtype"]
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(file_json, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    data_root = Path('/mnt/disk0/重点处理区域数据/img_data/第7窟顶部大宫格')
    save_root = Path('/mnt/disk0/重点处理区域数据/img_result/第7窟顶部大宫格')
    merge_hs_to_result(data_root, save_root)
