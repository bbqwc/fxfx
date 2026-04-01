import numpy as np
from pathlib import Path
import open3d as o3d
import os


def batch_file(pc, specs, pcs_path):
    """
    局部点云分块，避免内存溢出
    """
    try:
        lenth = 10000
        
        save_root = pcs_path.parent / "split"
        for i in range(0, pc.shape[0], lenth):
            pcs_save_path = save_root / f"pc_{i}.npy"
            if not pcs_save_path.exists():
                np.save(pcs_save_path, pc[i:i+lenth])

            hs_save_path = save_root / f"hs_{i}.npy"
            if not hs_save_path.exists():
                np.save(hs_save_path ,specs[i:i+lenth])
        return True
    except Exception as e:
        print(f"处理 {pcs_path} 时出错: {e}")
        return False
    

def batch(root):
    path = sorted([x for x in root.glob("0*") if x.is_dir])
    
    for p in path:
        pcd_path = sorted([x for x in p.glob("精*.ply")])
        if len(pcd_path)==0:
            continue
        pcd = o3d.io.read_point_cloud(pcd_path[0])
        pc = np.hstack((np.array(pcd.points), np.array(pcd.colors)))
        hs_path = sorted([x for x in p.glob("norm_specs.npy")])

        hs = np.load(hs_path[0])
        assert pc.shape[0] == hs.shape[0]
        
        result = batch_file(pc, hs, pcd_path[0])
        print(f"处理 {pcd_path[0]} 完成")
        if result:
            new_path = pcd_path[0]
            name = "done_" + new_path.name
            os.rename(new_path, new_path.parent / name)
            


# root = Path("/mnt/disk0/重点处理区域数据/img_data/第7窟顶部大宫格")
# batch(root)