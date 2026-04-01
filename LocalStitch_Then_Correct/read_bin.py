import numpy as np
import json


dtype_map = {
                'float64': np.float64,
                'float32': np.float32,
                'int64': np.int64,
                'int32': np.int32,
                'uint8': np.uint8,
                # 添加其他需要支持的数据类型
            }

def read_sub_bin(bin_path, json_path):
    mem_list = []
    with open(json_path, 'r') as file:
        head = json.load(file)
    d_type = dtype_map[head['dtype']]
    mem_list.append(np.memmap(bin_path, dtype=d_type, mode='r', 
                                    shape=(head['SplitLenth'], head['SplitWidth'])))
    return mem_list

def read_global_bin(file_path):
    json_path = [x for x in file_path.glob("metadata.json")][0]
    with open(json_path, 'r') as file:
        meta_json = json.load(file)
    mem_list = []
    path = sorted([x for x in file_path.glob("rawdata*.bin") if x.is_file()])
    json_path = sorted([x for x in file_path.glob("filehead*.json")])
    for i, p in enumerate(path):
        with open(json_path[i], 'r') as file:
            head = json.load(file)
        d_type = dtype_map[head['dtype']]
        mem_list.append(np.memmap(p, dtype=d_type, mode='r', 
                                        shape=(head['SplitLenth'], head['SplitWidth'])))
    return mem_list
    
