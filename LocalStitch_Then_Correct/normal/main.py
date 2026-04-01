from normalization import spectral_correction
from spectral_fit import spectral_fit
import numpy as np
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from pathlib import Path
import time 
from batch import batch
from merge_result import merge_hs_to_result
import argparse


def process_file(args):
    root, save_root = args
    try:
        save_ = spectral_fit(root, save_root)
        
        return save_
    except Exception as e:
        print(f"处理文件 {root} 时出错: {e}")
        raise e
        return None

def parallel_process_files(root_list, save_root, num_processes=None):
    # 设置进程数
    if num_processes is None:
        num_processes = min(6, len(root_list))
    
    print(f"开始并行处理 {len(root_list)} 个文件, 使用 {num_processes} 个进程...")

    args_list = [(root, save_root) for root in root_list]
    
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

import os
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='处理两个参数')
    parser.add_argument('arg1', type=str, help='数据路径')
    parser.add_argument('arg2', type=str, help='保存路径')
    args = parser.parse_args()

    t0 = time.time()
    data_root0 = Path(args.arg1)
    save_root = Path(args.arg2)
    # data_root = Path(r'C:\Users\hongweibin\Desktop\test')
    names = os.listdir(data_root0)
    for n in names:
        print('---------------', n, '-------------------')
        if not os.path.exists(save_root / n):
            os.mkdir(save_root/ n)
        data_root= data_root0 / n
        spectral_correction(data_root)
        batch(data_root)
        root_list = sorted([x for x in data_root.glob("*/split") if x.is_dir()])
        result = parallel_process_files(root_list, save_root/n)
        merge_hs_to_result(data_root, save_root/n)
        print(f"{time.time()-t0}")