# -*- coding: utf-8 -*-
"""
Created on Thu Apr 17 10:12:59 2025

@author: 15891
"""

import numpy as np
import os
from spectral.io import envi
import re
from pathlib import Path 
import cv2 

def shape_recover(index_data , hyper_data , xyz_data):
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
    # hyper_output = np.zeros((512,512,204))
    # xyz_output = np.zeros((512,512,3))
    # normal_output = np.zeros((512,512,3))
    # hyper_output = np.zeros((1920,2480,300))
    # xyz_output = np.zeros((1920,2480,3))
    # normal_output = np.zeros((1920,2480,3))
    hyper_output = np.zeros((1920,2200, 300), dtype=np.float32)
    xyz_output = np.zeros((1920,2200,3), dtype=np.float32)
    normal_output = np.zeros((1920,2200,3), dtype=np.float32)
    # hyper_output = np.zeros((1920,2140, 300))
    # xyz_output = np.zeros((1920,2140,3))
    # normal_output = np.zeros((1920,2140,3))
    
    normal_data = xyz_data[:,3:]
    xyz_data = xyz_data[:,0:3]
    
    for i in range(len(index_data[:,0])):
        hyper_output[int(index_data[i,1]),int(index_data[i,0]),:] = hyper_data[i,:] 
        xyz_output[int(index_data[i,1]),int(index_data[i,0]),:] = xyz_data[i,:]
        normal_output[int(index_data[i,1]),int(index_data[i,0]),:] = normal_data[i,:]
    
    return hyper_output , xyz_output, normal_output

def find_hdr_files(directory , file_end):
        hdr_files = []
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(file_end):
                    hdr_files.append(os.path.join(root, file))
        hdr_files = sorted(hdr_files)
        return hdr_files

def read_data(head_set , file_set):
        hdr_data = []
        hdr = envi.open(head_set,file_set).load()
        hdr = np.rot90(hdr, k=-1, axes=(0, 1))
        hdr = hdr[:, ::-1, :]
        hdr_data.append(hdr)
        return hdr_data


def inpaint_zeros_opencv(image):
    """
    使用OpenCV的inpaint方法填充零值区域
    """
    # 创建掩码，标记零值区域
    mask = (image == 0).astype(np.uint8)
    
    # 对于多通道图像，需要合并通道掩码
    if len(image.shape) == 3:
        mask = np.max(mask, axis=2)
    
    # 使用OpenCV的inpaint函数
    # INPAINT_TELEA 或 INPAINT_NS
    result = cv2.inpaint(image, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    
    return result, mask

#文件夹路径
tar = 'whiteboard'
# tar = 'whiteball'
# tar = 'whitegirl'
tar = '第七窟-后室西壁-F2'
folder_path_root = os.getcwd()+ f'/regis_result/{tar}/'
folder_path_root = r'D:\hongweibin\code\guangxin\yungang-algorithm\regis_result\第7窟顶部大宫格'
folder_path_root = r'D:\hongweibin\code\guangxin\yungang-weiyi\yungang-algorithm\regis_result\配准测试'
folder_path_root = r'regis_result\配准测试\result'
# folder_path_root = r'D:\hongweibin\code\guangxin\yungang-algorithm\regis_result\光谱校正效果'
output_root = os.path.join(os.getcwd(), 'regis_raw', tar)
# output_root = folder_path_root
# output_root = r'D:\hongweibin\code\guangxin\yungang-algorithm\regis_result\顶部大宫格-高光谱输出'
# output_root = r'D:\hongweibin\code\guangxin\yungang-algorithm\regis_result\顶部大宫格-高光谱输出'
output_root = r'D:\hongweibin\code\guangxin\yungang-algorithm\regis_result\光谱校正效果'
output_root = folder_path_root
names = os.listdir(folder_path_root)
import time
t0 = time.time()
for i, name in enumerate(names):
    print('------', name, '------')
    # if not name.startswith('09-06'):
    #     continue
    
    output_folder = os.path.join(output_root, name)
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    data_path = os.path.join(folder_path_root, name, "3d_data.npy")
    # data_path2 = os.path.join(folder_path_root,name, "hyper_data.npy")
    data_path2 = os.path.join(folder_path_root,name, "norm_specs.npy")
    index_path = os.path.join(folder_path_root,name, "index.npy")

    #读取
    index = np.load(index_path)
    xyz = np.load(data_path)
    hyper = np.load(data_path2)

    list_1 = []
    list_2 = []
    # file_hyper = f'/Volumes/One Touch/4.15_采集数据/specim/specim_{tar}'


    from collections import Counter
    print(index.shape, Counter(index[:,2]))
    print(i)
    i = 0
    # continue
    mask = (index[:,2] == 0)
    #格式转换
    print(index.shape)
    index_tmp = np.zeros_like(index[mask])
    xyz_tmp = np.zeros_like(xyz)
    hyper_tmp = np.zeros_like(hyper , dtype=float)

    index_tmp[mask , :] = index[mask,:] 
    index_tmp[~mask , :] = np.nan
    xyz_tmp[mask , :] = xyz[mask,:] 
    xyz_tmp[~mask , :] = np.nan 

    hyper_tmp[mask , :] = hyper[mask , :]
    hyper_tmp[~mask , :] = np.nan

    index_tmp = index_tmp[~np.any(np.isnan(index_tmp),axis=1)]
    xyz_tmp = xyz_tmp[~np.any(np.isnan(xyz_tmp),axis=1)]
    hyper_tmp = hyper_tmp[~np.any(np.isnan(hyper_tmp),axis=1)]

    hyper_output , xyz_output, normal_output = shape_recover(index_tmp, hyper_tmp, xyz_tmp)

    #输出
    '''
    hyper_output:(512,512,204)
    xyz_output:(512,512,6);(512,512,0:3)-->X,Y,Z;(512,512,3:6)-->Nx,Ny,Nz,法向量坐标
    '''
    output_data_name = "norm_" + str(i).zfill(4) + ".npy"

    output_data_path = os.path.join(output_folder, output_data_name)
    im = hyper_output[:,:,50]
    im = (im - im.min())/(im.max()-im.min())
    im = np.uint8(im*255)
    im = inpaint_zeros_opencv(im)[0]
    cv2.imwrite(output_data_path.replace('npy', 'png'), im)
    np.save(output_data_path, hyper_output)

    # output_data_name = "3D_" + str(i).zfill(4) + ".npy"
    # output_data_path = os.path.join(output_folder, output_data_name)
    # np.save(output_data_path, xyz_output)

    # output_data_name = "normal_" + str(i).zfill(4) + ".npy"

    # output_data_path = os.path.join(output_folder, output_data_name)
    # np.save(output_data_path, normal_output)
    # list_1.append(hyper_output[:,:,50])
    # break

print(f'耗时：{round((time.time()- t0))} s')