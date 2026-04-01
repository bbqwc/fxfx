from pathlib import Path
import numpy as np
import os
import json
from tqdm import tqdm
import mmap
from read_bin import read_sub_bin

dtype_map = {
                'float64': np.float64,
                'float32': np.float32,
                'int64': np.int64,
                'int32': np.int32,
                'uint8': np.uint8,
                # 添加其他需要支持的数据类型
            }

def sub_to_bin(data_root):
    result_root = [x for x in data_root.glob("0*/split") if x.is_dir()]
    for r_r in result_root:
        r_path = [x for x in r_r.glob("result*.npy")]
        pc = []
        r_save = r_r / "total_result.bin"
        if r_save.exists():
            continue
        for r_p in r_path:
            pc.append(np.load(r_p))
        pc = np.vstack(pc).T
        pc.tofile(r_save)
        shape = pc.shape
        json_path = r_r / "filehead1.json"
        sub_json = {
                    "SplitLenth" : shape[0],
                    "SplitWidth": shape[1],
                    "dtype": str(pc.dtype)
                    }
        with open(json_path, "w", encoding="UTF-8") as f:
            json.dump(sub_json, f)
    sub_bin_path = [x for x in data_root.glob("0*/split/total_result.bin")]
    sub_json_path = [x for x in data_root.glob("0*/split/filehead1.json")]
    return sub_bin_path, sub_json_path

def merge_result(data_root, save_root):
    sub_bin_path, sub_json_path = sub_to_bin(data_root)
    # sub_bin_path = [x for x in data_root.glob("0*/split/total_result.bin")]
    # sub_json_path = [x for x in data_root.glob("0*/split/filehead1.json")]

    if not save_root.exists():
        os.mkdir(save_root)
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
                "SplitLenth" : lenth,
                "SplitWidth": width,
                "dtype": head["dtype"]
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(file_json, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    data_root = Path('/mnt/disk0/重点处理区域数据/test/第8窟重点佛龛/pchs')
    save_root = Path('/mnt/disk0/重点处理区域数据/test/第8窟重点佛龛/pchs')

    merge_result(data_root, save_root)
