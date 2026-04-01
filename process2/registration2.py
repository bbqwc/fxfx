# -*- coding: utf-8 -*-
"""
Created on Thu Feb 20 16:02:22 2025

@author: 15891
"""

import cv2 as cv
import numpy as np
from pathlib import Path
import open3d as o3d
from spectral.io import envi
import os
from PIL import Image
import gc


class Registration:
    
    """
   这个类的功能为配准三维点云以及高光谱数据。输入点云路径、高光谱路径、输出路径、内参外参路径，输出配准好的三维高光谱数据

   Attributes:
       point_cloud_path(str) : 点云路径（点云格式：“pcd”）\n
       hyper_path(str) : 高光谱数据路径（将所有的高光谱数据文件夹放在一个大的文件夹下）\n
       output_path(str) : 输出路径（数据输出为npy格式，训练数据输出6个npy文件，采集数据则是2个）\n
       camera_parameters_path(str) : 内参外参路径\n
   
   Methods:
       run():运行这个模块
   """
    
    def __init__(self , point_cloud_path , hyper_path , output_path , camera_parameters_path):
        self.path_3d = Path(point_cloud_path)
        self.path_hyper = Path(hyper_path)
        self.path_output = Path(output_path)
        self.path_camera_index = Path(camera_parameters_path)
        
    
    def correct_distortion_3d(self , array_3d, camera_matrix, dist_coeffs):

        slices = np.moveaxis(array_3d, 2, 0)

        corrected_slices = [cv.undistort(slice, camera_matrix, dist_coeffs) for slice in slices]

        corrected_array = np.moveaxis(np.array(corrected_slices), 0, 2)
        return corrected_array

    def find_hdr_files(self , directory , file_end):
        hdr_files = []
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(file_end):
                    hdr_files.append(os.path.join(root, file))
        return hdr_files

    def read_data(self , head_set , file_set):
        hdr_data = []
        hdr = envi.open(head_set,file_set).load()[30:2170, :, :]
        hdr = self.correct_distortion_3d(hdr, self.mtx_hyper, self.dist)
        hdr = np.rot90(hdr, k=-1, axes=(0, 1))
        hdr = hdr[:, ::-1, :]
        #hdr = hdr[:,:,10:80]
        hdr_data.append(hdr)
        return hdr_data

    def PCD_filter(self , pcd):
        num_points = 3
        radius = 5
        sor_pcd, ind = pcd.remove_radius_outlier(num_points, radius)
        
        return sor_pcd , ind
    
    def run(self):
        file_path = self.path_camera_index / "hyper_mtx.txt"
        self.mtx_hyper = np.loadtxt(str(file_path), delimiter=',')
        file_path = self.path_camera_index / "hyper_dist.txt"
        dist = np.loadtxt(str(file_path), delimiter=',')
        self.dist = dist.reshape(1,5)
        file_path = self.path_camera_index / "hyper_rgb_T.txt"
        T = np.loadtxt(str(file_path), delimiter=',')
        self.T = T.reshape(3,1)
        file_path = self.path_camera_index / "hyper_rgb_R.txt"
        self.R = np.loadtxt(str(file_path) , delimiter=',')
        
        # file_name_3d = self.find_hdr_files(self.path_3d, '.pcd')
        file_name_3d = self.find_hdr_files(self.path_3d, '.ply')
        file_name_hdr = self.find_hdr_files(self.path_hyper , '.hdr')
        # file_name_raw = self.find_hdr_files(self.path_hyper , '.raw')
        file_name_raw = self.find_hdr_files(self.path_hyper , '.spe')
        print(file_name_3d, file_name_hdr)
        print(len(file_name_hdr), len(file_name_3d))
        
        # for i in range(len(file_name_hdr)):
        #     file_name = file_name_hdr[i]
        #     file_name = Path(file_name)
        #     if re.match(r"(\d+)",str(file_name.name)):
        #         pass
        #     else:
        #         file_name_hdr[i] = 0
                
        # for i in range(len(file_name_raw)):   
        #     file_name = file_name_raw[i]
        #     file_name = Path(file_name)
        #     if re.match(r"(\d+)",str(file_name.name)):
        #         pass
        #     else:
        #         file_name_raw[i] = 0
        file_name_hdr = [x for x in file_name_hdr if x != 0]
        file_name_raw = [x for x in file_name_raw if x != 0]

        # 打乱hdr的顺序
        # shuffled_hdr = file_name_hdr[:]
        # random.shuffle(shuffled_hdr)

        # # 记录hdr的打乱顺序
        # shuffle_index = [file_name_hdr.index(x) for x in shuffled_hdr]

        # # 使raw按照hdr的打乱顺序重新排列
        # file_name_raw = [file_name_raw[i] for i in shuffle_index]
        # # 排列3D数据
        # file_name_3d = [file_name_3d[i] for i in shuffle_index]
        # file_name_hdr = shuffled_hdr
        # # 排列暗电流
        # dark_hdr = [dark_hdr[i] for i in shuffle_index]
        # dark_raw = [dark_raw[i] for i in shuffle_index]

        #采集的数据
        #序号
        file_name_hdr = sorted(file_name_hdr)
        file_name_raw = sorted(file_name_raw)
        file_name_3d = sorted(file_name_3d)

        """
            测试01-03-00-R_20250816141349
        """
        # print("佛龛，t=0，有仿射变换")
        # file_name_hdr = ["/mnt/disk0/重点处理区域数据/第8窟重点佛龛/原始高光谱数据/F6/00-01-00_20250806211457/20250806211457.hdr"]
        # file_name_raw = ["/mnt/disk0/重点处理区域数据/第8窟重点佛龛/原始高光谱数据/F6/00-01-00_20250806211457/20250806211457.spe"]
        # file_name_3d = ["/mnt/disk0/重点处理区域数据/第8窟重点佛龛/原始高光谱数据/F6/00-01-00_20250806211457/3D/pointcloud/9187421/RGBDPoints_9187421.ply"]

        # print("F5佛龛，t=0，有仿射变换")
        # file_name_hdr = ["/mnt/disk0/重点处理区域数据/第8窟重点佛龛/原始高光谱数据/F5/01-03-00-R_20250816141349/20250816141349.hdr"]
        # file_name_raw = ["/mnt/disk0/重点处理区域数据/第8窟重点佛龛/原始高光谱数据/F5/01-03-00-R_20250816141349/20250816141349.spe"]
        # file_name_3d = ["/mnt/disk0/重点处理区域数据/第8窟重点佛龛/原始高光谱数据/F5/01-03-00-R_20250816141349/3D/pointcloud/14493607/RGBDPoints_14493607.ply"]

        # 顶部大宫格
        # print("顶部大宫格，有仿射变换的.T=0")
        # file_name_hdr = ["/mnt/disk0/重点处理区域数据/第7窟顶部大宫格/原始高光谱数据/06-07-01_20250723104917/20250723104917.hdr"]
        # file_name_raw = ["/mnt/disk0/重点处理区域数据/第7窟顶部大宫格/原始高光谱数据/06-07-01_20250723104917/20250723104917.spe"]
        # file_name_3d = ["/mnt/disk0/重点处理区域数据/第7窟顶部大宫格/原始高光谱数据/06-07-01_20250723104917/3D/pointcloud/7247432/RGBDPoints_7247432.ply"]

        # 佛龛, 13号采集的数据
        # file_name_hdr = ["/mnt/disk0/重点处理区域数据/第8窟重点佛龛/原始高光谱数据/F6/02-00-00-L_20250813125955/20250813125955.hdr"]
        # file_name_raw = ["/mnt/disk0/重点处理区域数据/第7窟顶部大宫格/原始高光谱数据/06-07-01_20250723104917/20250813125955.spe"]
        # file_name_3d = ["/mnt/disk0/重点处理区域数据/第8窟重点佛龛/原始高光谱数据/F6/02-00-00-L_20250813125955/3D/pointcloud/366450/RGBDPoints_366450.ply"]

        # 西室佛龛
        # print("西室佛龛，没有平移, 新的仿射变换")
        for i in range(len(file_name_hdr)):
            
            index_hyper = np.float32(np.empty((0,3)))
            output_data_x = np.float32(np.empty((0,6)))
            output_data_y = np.uint16(np.empty((0,300)))
            print('*************')
            print(file_name_hdr[i], file_name_raw[i], file_name_3d[i])
            tar = file_name_hdr[i].split(os.sep)[-2]
            hyper_data = self.read_data(file_name_hdr[i], file_name_raw[i])
            hyper_data = np.array(hyper_data)
            print(hyper_data.shape)
            hyper_data = np.squeeze(hyper_data)
            
            # hyper_data = hyper_data
            
            xyz_data = o3d.io.read_point_cloud(file_name_3d[i])
            rgb_data = np.array(np.asarray(xyz_data.colors)).astype(np.float16)
            xyz_data = np.asarray(xyz_data.points)
            print(xyz_data.shape)
            
            # 配准
            xyz = xyz_data.transpose(1,0)
            T = self.T
            T = T + np.array([[0], [0], [0]])
            hyper = np.dot(self.R , xyz) + T 
            index = hyper / hyper[2,:]
            hyper = hyper.T
            xyz = xyz.transpose(1,0)

            """self.mtx_hyper为相机内参矩阵，经过内参变换后的index，
            保存点云​透视投影到该图像平面上的像素坐标(px, py)。
            """
            index = np.int32(np.dot(self.mtx_hyper, index).T)
            
            # 仿射映射
            R_ =  np.array([[ 9.70768932e-01, -6.28245656e-03,  6.34296619e+01],
                            [ 1.91212620e-02,  9.49335289e-01,  2.97212427e+01],
                            [ 8.84181414e-06,  5.05399748e-07,  1.00000000e+00]])

            # 西室仿射映射
            # R_ =  np.array([[ 9.63193212e-01,-8.17778206e-03,-1.73568319e+00],
            #                 [ 2.17632852e-03,9.50701430e-01,9.67999282e+00],
            #                 [ 6.23704986e-07,-1.94409195e-06,1.00000000e+00]])
            
            xy_homogeneous = np.hstack((index[:, :2], np.ones((index.shape[0], 1))))
            transformed = np.dot(R_, xy_homogeneous.T).T
            transformed[:, 0] = transformed[:, 0] / transformed[:, 2]
            transformed[:, 1] = transformed[:, 1] / transformed[:, 2]
            transformed_xy = transformed[:, :2]  # 只取x,y坐标
            index_transformed = np.hstack((transformed_xy, xyz[:, 2][:, np.newaxis]))

            # 不进行仿射映射就进行这步
            # index_transformed = index

            hyper_data_shape = (1920, 2140, 3)
            abnormal_index = (index_transformed[:, 0] < 0) | (index_transformed[:, 1] < 0) | \
                (index_transformed[:, 0] >= hyper_data.shape[1]) | (index_transformed[:, 1] >= hyper_data.shape[0])
            index_transformed = index_transformed[~abnormal_index]
            hyper = hyper[~abnormal_index]
            xyz = xyz[~abnormal_index]
            rgb = rgb_data[~abnormal_index]

            y_coords = index_transformed[:, 0].astype(np.int32)
            x_coords = index_transformed[:, 1].astype(np.int32)
            print('coords -------------')
            # print(y_coords, x_coords)
            hyper_output2 = hyper_data[x_coords, y_coords, :]
            print(hyper_output2.shape)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(hyper[:,:3])
            pcd.colors = o3d.utility.Vector3dVector(rgb)
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=1, max_nn=16))
            pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))

            # pcd , index_3d = self.PCD_filter(pcd)
            # print(index_3d)
            xyz_unique = np.asarray(pcd.points)
            
            # hyper_output2 = hyper_output2[index_3d]
            # rgb = rgb[index_3d]

            normals_unique = np.asarray(pcd.normals)
            output_data_3D = np.float32(np.concatenate([xyz_unique , normals_unique] , axis = 1))
            
            index_transformed[:,2] = 0
            # index_transformed = index_transformed[index_3d]
            
            output_data_x = np.concatenate([output_data_x , output_data_3D] , axis = 0)
            output_data_y = np.concatenate([output_data_y , np.uint16(hyper_output2)] , axis = 0)
            index_hyper = np.concatenate([index_hyper , np.uint16(index_transformed)] , axis = 0)
            
            print(output_data_y.shape, tar)
            print(hyper_output2.shape)
            output_path = Path(self.path_output) / tar
            print('output path...', output_path)
            if not os.path.exists(output_path):
                os.mkdir(output_path)
            
            # rgb图像
            rgb_output = np.zeros_like(hyper_data[:, :, (104,83,53)], dtype=float)
            for j in range(len(index_hyper[:,0])):
                rgb_output[int(index_hyper[j,1]),int(index_hyper[j,0]),:] = rgb[j,:]
            rgb_img = np.array((rgb_output*255), dtype=np.uint8)
            rgb_img = Image.fromarray(rgb_img)
            rgb_img.save(output_path / '3d_depth.png')
            # 伪彩图像
            hyper_img = hyper_data[:, :, (104,83,53)]
            image = Image.fromarray(np.array(hyper_img).astype(np.uint8))
            image.save(output_path / "hyper_imgage.png")

            o3d.io.write_point_cloud(output_path/f'{tar}.ply', pcd)
            np.save(output_path / f'3d_data.npy', output_data_x)
            np.save(output_path / f'hyper_data.npy', output_data_y)
            np.save(output_path / f'index.npy', index_hyper)

            del hyper_data, pcd, xyz_data, output_data_x, output_data_y, index_hyper, xyz_unique
            gc.collect()


input_3D_data_path = rf'/mnt/disk0/重点处理区域数据/第7窟F3后室西壁佛龛拼接'
input_hyper_data_path = input_3D_data_path
# input_hyper_data_path = rf'E:\高光谱数据\1-原始数据\第7窟\09-后室拱门\顶部'
# input_hyper_data_path = rf'\\192.168.0.14\backup\云冈\高光谱数据\1-原始数据\第7窟\09-后室拱门\东壁\2F'


output_data_path = fr'/mnt/disk0/重点处理区域数据/data/第7窟F3后室西壁佛龛拼接'
input_calibration_data_path = fr'/home/chenweiyi/yungang/yungang-algorithm/equipment/system_parameters_real'
Registration(input_3D_data_path,input_hyper_data_path,output_data_path,input_calibration_data_path).run()
# for nn in [25, 27, 28]:
#     input_3D_data_path = fr'E:\光信数据\云冈项目\F2\202505{nn}'
#     input_hyper_data_path = fr'E:\光信数据\云冈项目\F2\202505{nn}'
#     Registration(input_3D_data_path,input_hyper_data_path,output_data_path,input_calibration_data_path).run()
