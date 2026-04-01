import numpy as np
from pathlib import Path
import open3d as o3d
import os


def batch_file(specs, hs_path):
    """
    局部点云分块，避免内存溢出
    """
    try:
        lenth = 300000
        
        save_root = hs_path.parent / "split"
        for i in range(0, specs.shape[0], lenth):
            hs_save_path = save_root / f"hs_{i}.npy"
            if not hs_save_path.exists():
                np.save(hs_save_path ,specs[i:i+lenth])
        return True
    except Exception as e:
        print(f"处理 {hs_path} 时出错: {e}")
        return False
    

def batch(root):
    path = sorted([x for x in root.glob("*") if x.is_dir])
    
    for p in path:
        hs_path = sorted([x for x in p.glob("norm_specs.npy")])

        if len(hs_path) == 0:
            continue
        if hs_path[0].with_name("done_" + hs_path[0].name).exists():
            print(f"{hs_path[0]} 已处理，跳过")
            continue
        hs = np.load(hs_path[0])
        
        result = batch_file(hs, hs_path[0])
        if result:
            os.rename(hs_path[0],hs_path[0].with_name("done_" + hs_path[0].name))

if __name__ == "__main__":
    root = Path("/mnt/disk0/重点处理区域数据/img_data/第7窟顶部大宫格")
    batch(root)