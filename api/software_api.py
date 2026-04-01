import numpy as np
from pathlib import Path
from skimage import exposure
import json
import open3d as o3d
import cv2

"""
根据点云索引找到对应的光谱
"""

class PCHS():
    """
    memmap是行读取的，所以要将点云转置保存和读取。
    """
    def __init__(self, file_path):
        self.file_path = Path(file_path)

        json_path = [x for x in self.file_path.glob("metadata.json")][0]
        with open(json_path, 'r') as file:
            self.json = json.load(file)
        self.split_size = self.json['SplitSize']
        self.disease = self.json['DiseaseLabel']
        self.light = self.json["Column"]['light']
        self.spectral_start = self.json["Column"]['spectral'][0]
        self.spectral_end = self.json["Column"]['spectral'][1]
        self.disease_label_index = self.json["Column"]['disease'][0]
        self.paint_label_index = self.json["Column"]['colorlabel'][0]
        self.default_bands = self.json["Default_bands"]
        self.pigment = self.json["Pigment"]
        self.wavelengths= self.json['wavelengths']
        # self.paint_type = self.json["Paint_type"]
        self.Paint_type = {
                "赭石颜料" : 1,
                "铅丹颜料" : 2,
                "土红颜料" : 3,
                "巴黎绿颜料" : 4,
                "石绿颜料" : 5,
                "炭黑颜料" : 6,
                "云母黑颜料" : 7,
                "自动颜料分析" : -1
                }
        
        self.Paint_values = {
                1 : [1,0,0],
                2 : [0.5,0,0],
                3 : [0.5,0.5,0],
                4: [0,1,0],
                5 : [0,0.5,0],
                6 : [0,0.5,0.5],
                7 : [0,0,1]
                }
        
        self.dtype_map = {
                'float64': np.float64,
                'float32': np.float32,
                'int64': np.int64,
                'int32': np.int32,
                'uint8': np.uint8,
                # 添加其他需要支持的数据类型
            }
        
        self.mem_list = []
        self.path = sorted([x for x in self.file_path.glob("rawdata*.bin") if x.is_file()])
        self.json_path = sorted([x for x in self.file_path.glob("filehead*.json")])
        for i, p in enumerate(self.path):
            with open(self.json_path[i], 'r') as file:
                head = json.load(file)
            d_type = self.dtype_map[head['dtype']]
            self.mem_list.append(np.memmap(p, dtype=d_type, mode='r', 
                                           shape=(312, head['SplitWidth'])))

    def get_paint_type(self, paint_type):
        return self.Paint_type[paint_type]

    def json_read(self, path):
        with open(path, 'r') as file:
            head = json.load(file)
        return head

    def load_pcd(self):
        pcd = []
        for l in self.mem_list:
            pcd.append(l[:6, :])
        self.pcd = np.vstack(pcd).T
        return self.pcd

    def load_pcd_pseudo(self):
        band = self.default_bands+self.spectral_start
        pcd = []
        spectral = []
        for l in self.mem_list:
            pcd.append(l[:, :3])
            spectral.append(l[band, :])
        pcd = np.vstack(pcd).T
        band_data = np.vstack(spectral).T
        normalized_band = (band_data - np.min(band_data)) / (np.max(band_data) - np.min(band_data)+1e-6)
        eq_band1 = exposure.equalize_hist(normalized_band[..., 0])
        eq_band2 = exposure.equalize_hist(normalized_band[..., 1])
        eq_band3 = exposure.equalize_hist(normalized_band[..., 2])
        enhanced_pseudo_color_image = np.hstack((eq_band1[:, np.newaxis], eq_band2[:, np.newaxis], eq_band3[:, np.newaxis]))

        self.pcd = np.hstack((pcd, enhanced_pseudo_color_image))
        return self.pcd
    
    def mem_find_spec(self, point_index):
        count = 0
        for i, p in enumerate(self.json_path):
            sub_json = self.json_read(p)
            n = sub_json["SplitWidth"]
            if count+n > point_index:
                index = i
                offset = point_index - count
                count += n
                break
            count += n
        if count < point_index:
            raise RuntimeError("索引超过数据总长范围！") 
        return index, offset

    def fetch_spectrum(self, point_num):
        index, offset = self.mem_find_spec(point_num)
        spectral = np.array(self.mem_list[index][self.spectral_start:self.spectral_end, offset])
        spectral = spectral.T
        return np.array(self.json["wavelengths"]).reshape((1,-1)), spectral[np.newaxis,:]

    def fetch_band_color(self, band_num):
        spectral = []
        band_num = np.array(band_num)+self.spectral_start
        for l in self.mem_list:
            spectral.append(l[band_num, :])
        band_data = np.vstack(spectral).T
        normalized_band = (band_data - np.min(band_data)) / (np.max(band_data) - np.min(band_data)+1e-5)

        eq_band1 = cv2.equalizeHist(np.array(normalized_band[:,0]*255).astype(np.uint8))
        eq_band1 = np.array(eq_band1/255).astype(np.float64)

        # eq_band1 = exposure.equalize_hist(normalized_band)
        gray_colors = np.repeat(eq_band1, 3).reshape((-1,3))
        return np.hstack((self.pcd[:,:3], gray_colors))

    def fetch_pseudo_color(self, band_num_list):
        band_num_list = np.array(band_num_list)+self.spectral_start
        spectral = []
        for l in self.mem_list:
            spectral.append(l[band_num_list, :])
        band_data = np.vstack(spectral).T

        normalized_band = (band_data - np.min(band_data)) / (np.max(band_data) - np.min(band_data)+1e-6)
        # eq_band1 = exposure.equalize_hist(normalized_band[..., 0])
        # eq_band2 = exposure.equalize_hist(normalized_band[..., 1])
        # eq_band3 = exposure.equalize_hist(normalized_band[..., 2])
        eq_band1 = cv2.equalizeHist(np.array(normalized_band[:,0]*255).astype(np.uint8))
        eq_band2 = cv2.equalizeHist(np.array(normalized_band[:,1]*255).astype(np.uint8))
        eq_band3 = cv2.equalizeHist(np.array(normalized_band[:,2]*255).astype(np.uint8))

        enhanced_pseudo_color_image = np.hstack((eq_band1, eq_band2, eq_band3))
        
        return np.hstack((self.pcd[:,:3], np.array(enhanced_pseudo_color_image/255).astype(np.float32)))
    
    def fetch_real_color(self, Light_type):
        start, end = self.light[Light_type]
        r_color = []
        for l in self.mem_list:
            r_color.append(l[start:end, :])
        r_color = np.vstack(r_color).T
        return  np.hstack((self.pcd[:,:3], r_color))

    def fetch_paint_type(self, paint_type, colors):
        labels = []
        for l in self.mem_list:
            labels.append(np.array(l[self.paint_label_index, :]))
        labels = np.vstack(labels)

        label = self.get_paint_type(paint_type)
        if label == -1 :
            for key,val in self.Paint_values.items():
                index = np.where(labels==key)[1]
                colors[index] = val
            return colors

        index = np.where(labels==label)[1]
        colors[index] = self.Paint_values[label]
        return colors

    def fetch_disease_info(self, Disease_type):
        label = self.disease[Disease_type]

        disease_label = []
        for l in self.mem_list:
            disease_label.append(np.array(l[self.paint_label_index, :]))
        disease_label = np.vstack(disease_label)

        disease_result = np.zeros_like(disease_label)
        index = np.where(disease_label==label)
        disease_result[index] = 1
        return disease_result

    def calc_disease_index(self, Disease_type):
        return 1
    
def vis(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:,:3].copy())
    pcd.colors = o3d.utility.Vector3dVector(points[:,3:].copy())
    o3d.visualization.draw_geometries([pcd])

if __name__ == "__main__":
    import time
    t0 = time.time()
    f = PCHS(r"Z:\重点处理区域数据\data\第8窟重点佛龛_result\global")
    points = f.load_pcd()
    vp = f.fetch_paint_type("赭石颜料", f.pcd[:,3:6])
    f.fetch_pseudo_color([10,20,30])
    g_xyz = f.fetch_band_color(1)

    pseudo_xyz = f.fetch_pseudo_color([1,10,200])
    print(time.time()-t0)
    r_color_xyz = f.fetch_real_color("A")
    color_label = f.fetch_paint_type("R")
    disease = f.fetch_disease_info("crack")
    i = f.calc_disease_index("crack")
    pass