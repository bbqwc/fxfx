from normalization import spectral_correction
from transformation import gen_pchs
import numpy as np
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from pathlib import Path
import time 
from batch import batch
from merge_result import merge_result


def process_file(args):
    root = args
    try:
        save_ = gen_pchs(root)
        
        return save_
    except Exception as e:
        print(f"处理文件 {root} 时出错: {e}")
        return None

def parallel_process_files(root_list, num_processes=None):
    # 设置进程数
    if num_processes is None:
        num_processes = min(6, len(root_list))
    
    print(f"开始并行处理 {len(root_list)} 个文件, 使用 {num_processes} 个进程...")

    args_list = [root for root in root_list]
    
    # 创建进程池
    with Pool(processes=num_processes) as pool:
        # 使用tqdm显示进度
        results = list(tqdm(
            pool.imap_unordered(process_file, args_list),
            total=len(args_list),
            desc="处理文件")
        )
    
    # 统计处理结果
    processed_files = [r for r in results if r is not None]
    print(f"处理完成! 成功处理 {len(processed_files)}/{len(processed_files)} 个文件")
    if len(processed_files) == len(root_list):
        return 1 
    else:
        return 0

if __name__ == "__main__":
    
    t0 = time.time()
    data_root = Path('/mnt/disk0/重点处理区域数据/pchs_data/第7窟F3后室西壁佛龛拼接')
    # 光谱矫正
    spectral_correction(data_root)

    # 文件分块，保存到局部点云的split文件夹内
    batch(data_root)
    sub_pcs = sorted([x for x in data_root.glob("*/done_精*.ply")])
    sub_hs = sorted([x for x in data_root.glob("*/norm_specs.npy")])

    print(f"dir lenth:{len(sub_hs)}")
    assert len(sub_pcs) == len(sub_pcs)
    root_list = [x for x in data_root.glob("0*/split")]
    assert len(root_list)==len(sub_pcs)

    # 多进程运行光谱拟合
    result = parallel_process_files(root_list)
    if result==1:
        save_root = Path("/mnt/disk0/重点处理区域数据/pchs_result/第7窟F3后室西壁佛龛拼接")
        merge_result(data_root, save_root)
    print(f"{time.time()-t0}")