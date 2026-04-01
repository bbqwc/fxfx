import cv2 as cv
import numpy as np
from pathlib import Path
from spectral.io import envi
import os
from PIL import Image
import glob

class FPP_system_calibration:
    
    """
   这个类的功能为标定结构光系统，输入路径，输出系统的内参外参。\n
   注意:输出的内参外参储存在该py文件目录下的"system_parameters"下

   Attributes:
       input_projector_fig(str) : 投影仪投射棋盘格的文件夹路径（图片格式：“BMP”）\n
       input_camera_fig(str) : 相机拍摄棋盘格的文件夹路径（图片格式：“BMP”）\n
       input_checkerboard_fig(str) : 投影棋盘格的路径（图片格式：“png”）\n
   
   Methods:
       run():运行这个模块
   """
    
    def __init__(self , input_camera_fig , input_projector_fig , input_checkerboard_fig):
        self.path1 = Path(input_camera_fig)
        self.path2 = Path(input_projector_fig)
        self.projected_img_path = Path(input_checkerboard_fig)
        self.corner_c = (11,8)
        self.corner_p = (16,9)
        self.length_c = 20
        self.length_p = 20
        
    def image_input(self , input_folder_path):
        file_types = ('*.jpg', '*.png' , '*.bmp')
        all_files = []

        input_folder_path = Path(input_folder_path)
        print(input_folder_path)
        
        for file_type in file_types:
            all_files.extend(input_folder_path.glob(file_type))

        all_files_sorted = sorted(all_files, key=lambda x: x.stem)
        print('----------')
        print(all_files_sorted)
        
        for input_file_path in all_files_sorted:
            # picture = cv.imread(str(input_file_path), cv.IMREAD_GRAYSCALE)
            picture = cv.imdecode(np.fromfile(input_file_path, dtype=np.uint8), cv.IMREAD_GRAYSCALE)
            resolution_x = picture.shape[1]
            resolution_y = picture.shape[0]
            break
        
        output_picture = np.zeros((0, resolution_y, resolution_x))
        output_picture = np.float16(output_picture)
            
        for input_file_path in all_files_sorted:
            picture = np.float32(cv.imread(str(input_file_path), cv.IMREAD_GRAYSCALE))
            output_picture = np.append(output_picture, [picture], axis=0) 
            
        return output_picture, resolution_x, resolution_y
    
    def image_input2(self , all_files_sorted):
        for input_file_path in all_files_sorted:
            # picture = cv.imread(str(input_file_path), cv.IMREAD_GRAYSCALE)
            picture = cv.imdecode(np.fromfile(input_file_path, dtype=np.uint8), cv.IMREAD_GRAYSCALE)
            resolution_x = picture.shape[1]
            resolution_y = picture.shape[0]
            break
        output_picture = np.zeros((0, resolution_y, resolution_x))
        output_picture = np.float16(output_picture)

        for input_file_path in all_files_sorted:
            picture = np.float32(np.array(Image.open(input_file_path)))
            # img = np.mean(picture, axis=2).astype(np.float32)
            output_picture = np.append(output_picture, [picture[:resolution_y, :resolution_x, 0]], axis=0)
            
        return output_picture, resolution_x, resolution_y

    def illuminate(self , gray , gray_inverse , picture_num):
        b = pow(10,-6)
        L_gobal = np.zeros_like(gray)
        L_direct = np.zeros_like(gray_inverse)
        
        L_pos = np.maximum(gray[picture_num,:,:] , gray_inverse[picture_num,:,:])
        L_neg = np.minimum(gray[picture_num,:,:] , gray_inverse[picture_num,:,:])
        
        L_direct[picture_num,:,:] = (L_pos - L_neg) / (1-b)
        L_gobal[picture_num,:,:] = 2*(L_pos - L_direct[picture_num,:,:]) / (1+b)
        
        L_gobal = L_gobal[picture_num,:,:]
        L_direct = L_direct[picture_num,:,:]
        
        return L_gobal , L_direct

    def threshold(self , picture_list , picture_list_inverse , picture_num, L_gobal , L_direct):
        m = 5
        threshold_gray = np.zeros_like(picture_list)
        threshold_gray.fill(2)
        
        gray_mean = picture_list_inverse
        for i in range(0,picture_num):
            threshold_gray[i,:,:] = np.where(L_direct[i,:,:] <= m , 2 , threshold_gray[i,:,:])
            
            situation1 = np.minimum(L_gobal[i,:,:] , picture_list[i,:,:])
            threshold_gray[i,:,:] = np.where((L_direct[i,:,:] >= situation1) & (situation1 >= gray_mean[i,:,:]) , 1 , threshold_gray[i,:,:])
            threshold_gray[i,:,:] = np.where((L_direct[i,:,:] >= situation1) & (situation1 < gray_mean[i,:,:]) , 0 , threshold_gray[i,:,:])
            
            situation2 = np.minimum(L_direct[i,:,:] , gray_mean[i,:,:])
            threshold_gray[i,:,:] = np.where((picture_list[i,:,:] < situation2) & (situation2 > L_gobal[i,:,:]) , 0 , threshold_gray[i,:,:])
            
            situation3 = np.minimum(L_gobal[i,:,:] , gray_mean[i,:,:])
            threshold_gray[i,:,:] = np.where((picture_list[i,:,:] >= situation3) & (situation3 < L_direct[i,:,:]) , 1 , threshold_gray[i,:,:])
            
            kernel = np.ones((3,3), np.uint8)
            threshold_gray[i,:,:] = cv.erode(threshold_gray[i,:,:] , kernel)
            kernel = np.ones((3,3) , np.uint8)
            threshold_gray[i,:,:] = cv.morphologyEx(threshold_gray[i,:,:] , cv.MORPH_OPEN, kernel)
            
            threshold_gray[i,:,:] = np.where(threshold_gray[i,:,:] == 1 , 2,threshold_gray[i,:,:])
            threshold_gray[i,:,:] = 255/2 * threshold_gray[i,:,:]
            
        return threshold_gray

    def chessbroad_point(self , input_picture , chessboard_size , picture_number , chessboard_length):
        objpoints = []
        imgpoints = [] 
        
        objp = np.zeros((1, chessboard_size[0]*chessboard_size[1], 3), np.float32)
        objp[0,:,:2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        objp = objp * chessboard_length
        false_list = []
        
        criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 1000, 1e-6)

        for i in range(picture_number):
            print('**********')
            print(i)
            print(chessboard_size)
            ret, corners = cv.findChessboardCorners(cv.convertScaleAbs(input_picture[i,:,:]), chessboard_size, 
                                                    flags=cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_EXHAUSTIVE )
            
            if ret == True:
                objpoints.append(objp)
                corners2 = cv.cornerSubPix(input_picture[i,:,:].astype('float32') , corners , (9,9) , (-1,-1) , criteria)
                imgpoints.append(corners2)
                
            else:
               print(f"未检出棋盘格:{i}_False")
               false_list.append(i)
        
        return objpoints , imgpoints , false_list

    def camera_calibration(self , objpoints , imgpoints , picture_size , output_folder_path , output_name1 , keep_or_not):
        ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, picture_size,None,None,criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 1000, 1e-6))
        T = tvecs[0]
        rvecs_np = np.array(rvecs)
        rvecs_np = rvecs_np.squeeze() 
        rotation_matrices = []

        for rvec in rvecs_np:
            rvec = rvec.reshape((3,))
            R, _ = cv.Rodrigues(rvec)
            rotation_matrices.append(R)
            
        if keep_or_not == True:
            output_name = output_name1 + "_mtx.txt"
            output_path = output_folder_path / output_name
            np.savetxt(str(output_path) , mtx , fmt='%f', delimiter=',')
            
            output_name = output_name1 + "_dist.txt"
            output_path = output_folder_path / output_name
            np.savetxt(str(output_path) , dist , fmt='%f', delimiter=',')
            
            output_name = output_name1 + "_T.txt"
            output_path = output_folder_path / output_name
            np.savetxt(str(output_path) , T , fmt='%f', delimiter=',')

            output_name = output_name1 + "_R.txt"
            output_path = output_folder_path / output_name
            np.savetxt(str(output_path) , R , fmt='%f', delimiter=',')
        else:
            pass
        
        return ret , mtx , dist , rotation_matrices , T

    def homography(self , pts1 , pts2):    
        H, mask = cv.findHomography(pts1, pts2, cv.RANSAC, 5.0)
      
        return H
    
    def run(self):
        current_dir = Path(__file__).resolve().parent
        new_folder_path = current_dir / "system_parameters"
        self.output_path = new_folder_path
        
        if not new_folder_path.exists():
            new_folder_path.mkdir()
        
        camera_img , resx , resy = self.image_input(self.path1)
        camera_num = len(camera_img)
        
        projector_img ,_ , _= self.image_input(self.path2)
        projector_num = len(projector_img)
        projector1 = np.zeros((int(projector_num/2) ,resy,resx))
        projector1 = np.float32(projector1)
        projector2 = projector1.copy()
        for i in range(projector_num):
            if (i+1)%2 == 1:
                projector2[int(i/2),:,:] = projector_img[i,:,:]
            else:
                projector1[int(i/2),:,:] = projector_img[i,:,:]
        del projector_img
        
        L_gobal = np.zeros_like(projector1)
        L_direct = L_gobal.copy()
        for i in range(int(projector_num/2)):
            L_gobal[i,:,:] , L_direct[i,:,:] = self.illuminate(projector1, projector2, i)
        
        threshold_checkerboard = self.threshold(projector1 , projector2 , int(projector_num/2) ,L_gobal, L_direct)
        cv.imshow('threshold', threshold_checkerboard)
        cv.waitKey(0)
        del L_gobal,L_direct,projector1,projector2
        
        objpoints_c , imgpoints_c , _ = self.chessbroad_point(camera_img, self.corner_c, camera_num, self.length_c)
        ret_c , mtx_c , dist_c ,R_c , T_c = self.camera_calibration(
            objpoints_c, imgpoints_c, (resx,resy), self.output_path, "calibrated_c_" , True
            )
        
        undistorted_camera = camera_img.copy()
        for i in range(len(camera_img)):
            undistorted_camera[i,:,:] = cv.undistort(camera_img[i,:,:], mtx_c, dist_c)
        del camera_img
        
        _ , new_imgpoints_c , _ = self.chessbroad_point(undistorted_camera, self.corner_c, camera_num, self.length_c)
        del undistorted_camera
        
        undistorted_projector = threshold_checkerboard.copy()
        for i in range(len(threshold_checkerboard)):
            undistorted_projector[i,:,:] = cv.undistort(threshold_checkerboard[i,:,:], mtx_c, dist_c)
        del threshold_checkerboard
        
        new_objpoints_p , new_imgpoints_p , false_imgpoints = self.chessbroad_point(
            undistorted_projector, self.corner_p, int(projector_num/2), self.length_p
            )
        new_imgpoints_test = new_imgpoints_p.copy()
        del undistorted_projector
        
        H = []
        i = 0
        new_imgpoints_c = [new_imgpoints_c[i] for i, _ in enumerate(new_imgpoints_c) if i not in false_imgpoints]
        objpoints_c = [objpoints_c[i] for i, _ in enumerate(objpoints_c) if i not in false_imgpoints]
        R_c = [R_c[i] for i, _ in enumerate(R_c) if i not in false_imgpoints]
        
        for i in range(camera_num-len(false_imgpoints)):
            temp1 = new_imgpoints_c[i]
            temp2 = objpoints_c[i]
            H_temp = self.homography(temp1, temp2)
            H.append(H_temp)
            temp3 = new_imgpoints_p[i]
            objpoints_temp = cv.perspectiveTransform(temp3 , H_temp)
        
            #重排数组形状
            zeros_array = np.zeros((self.corner_p[0]*self.corner_p[1], 1, 1))
            objpoints_reshape = np.concatenate((objpoints_temp, zeros_array), axis=2)
            objpoints_reshape = objpoints_reshape.reshape((1, self.corner_p[0]*self.corner_p[1], 3))
            objpoints_reshape = np.float32(objpoints_reshape)
            new_objpoints_p[i] = objpoints_reshape

        #提取投影图案的角点信息
        projected_img = np.zeros((0,1080,1920))
        img = np.float32(cv.imread(str(self.projected_img_path), cv.IMREAD_GRAYSCALE))
        projected_img = np.append(projected_img , [img] , axis=0)
        _ , imgpoints_p , _ = self.chessbroad_point(projected_img, self.corner_p, 1, self.length_p)

        for i in range(len(new_imgpoints_p)):
            new_imgpoints_p[i] = imgpoints_p[0]

        ret_p , mtx_p , dist_p ,R_p , T_p = self.camera_calibration(
            new_objpoints_p, new_imgpoints_p, (1920,1080), self.output_path, "calibrated_p_" , True
            )

        ret, cameraMatrix1, distCoeffs1, cameraMatrix2, distCoeffs2, R, T, E, F = cv.stereoCalibrate(
            new_objpoints_p, new_imgpoints_test, new_imgpoints_p, mtx_c, dist_c, mtx_p, dist_p,
            (1920,1080), flags=cv.CALIB_FIX_INTRINSIC)
        
        output_name = "stereo_R.txt"
        output_path1 = self.output_path / output_name
        np.savetxt(str(output_path1) , R , fmt='%f', delimiter=',')
         
        output_name = "stereo_T.txt"
        output_path1 = self.output_path / output_name
        np.savetxt(str(output_path1) , T , fmt='%f', delimiter=',')
        
        print(f"相机重投影误差：{ret_c};最好小于0.1")
        print(f"投影仪重投影误差：{ret_p};最好小于0.1")
        print(f"系统重投影误差：{ret}")

class Hyperspectral_camera_calibration:
    
    """
   这个类的功能为标定高光谱相机与工业相机，输入路径，输出系统的内参外参。\n
   注意:这个类的功能为标定结构光系统，输入路径，输出系统的内参外参。输出的内参外参储存在该py文件目录下的"system_parameters"下

   Attributes:
       hyper_img_path(str) : 高光谱数据的文件夹路径\n
       camera_img_path(str) : 相机拍摄的棋盘格文件夹路径（图片格式：“BMP”）\n
       
   
   Methods:
       run():运行这个模块
   """
    
    def __init__(self , hyper_img_path , camera_img_path):
        self.hyper_path = Path(hyper_img_path)
        self.camera_path = Path(camera_img_path)
        self.corner_size = (11,8)
        # self.length = 20
        self.length = len(os.listdir(hyper_img_path))
        
    def find_hdr_files(self , directory, file_end):
        hdr_files = []
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(file_end):
                    hdr_files.append(os.path.join(root, file))
        return hdr_files
    
    def read_data(self , head_set,file_set):
        hdr_data = []
        for i in range(len(head_set)):
            hdr = envi.open(head_set[i],file_set[i])
            hdr_data.append(hdr)
        return hdr_data

    def read_band(self , band_index , folder_path):
        output_data = []
        for folder in glob.glob(fr'{folder_path}/*'):
            print(folder)
            #print("文件夹路径:", folder)
            # hdr_files = self.find_hdr_files(folder,'.hdr')
            # dat_files = self.find_hdr_files(folder,'.spe')
            # hdr_file = []
            # dat_file = []
            # hdr_file.append(hdr_files[0])
            # dat_file.append(dat_files[0])
            # hdr_data = self.read_data(hdr_file , dat_file)
            # hdr_data_tmp = hdr_data[0]
            # sliced = hdr_data_tmp[:,:,band_index]
            # sliced = np.squeeze(sliced)
            # name = os.path.basename(folder)
            # print(name)
            # new_root = '/Users/gordon/data/光谱成像案例/石窟/250429/hyper-one/'
            # new_root = r'E:\yungang\20250429\20250429\3D-RGB'
            # new_root = r''
            # dat_files = self.find_hdr_files(new_root, name+'.png')
            # dat_files = self.find_hdr_files(folder, 'b.png')
            dat_files = self.find_hdr_files(folder, 'IR_640x576.png')

            # print(dat_files)
            # sliced = cv.imread(dat_files[0], 0)
            sliced = cv.imdecode(np.fromfile(dat_files[0], dtype=np.uint8), cv.IMREAD_GRAYSCALE)
            print(sliced.shape)
            # print(sliced.shape)

            max_sliced = np.max(sliced)
            min_sliced = np.min(sliced)
            # sliced = (sliced - min_sliced) / (max_sliced-min_sliced) *255
            output_data.append(sliced.T)
            # break
        return output_data
    
    def read_band2(self , band_index , folder_path_list):
        output_data = []
        data_path = []
        for folder in folder_path_list:
            print(folder)
            
            # print(dat_files)
            # sliced = cv.imread(dat_files[0], 0)
            sliced = cv.imdecode(np.fromfile(folder, dtype=np.uint8), cv.IMREAD_GRAYSCALE)

            # head_set, file_set = folder
            # sliced = envi.open(head_set,file_set).load()[:, :, 0]
            # print(sliced.shape)

            max_sliced = np.max(sliced)
            min_sliced = np.min(sliced)
            # sliced = (sliced - min_sliced) / (max_sliced-min_sliced) *255
            data = sliced[10:1370,:].T
            print(data.shape)
            output_data.append(data)
            data_path.append(folder)
            # break
        return output_data, data_path
    
    def run(self):
        current_dir = Path(__file__).resolve().parent
        new_folder_path = current_dir / "system_parameters_real"
        self.output_path = new_folder_path
        
        if not new_folder_path.exists():
            new_folder_path.mkdir()
        
        hyper_root = Path(self.hyper_path)
        path1 = [x for x in hyper_root.glob("*/*.tiff")]

        # hdr = [x for x in hyper_root.glob("*/*.hdr")]
        # spe = [x for x in hyper_root.glob("*/*.spe")]
        # path1 = zip(hdr, spe)
        print('----------')
        print(path1)
        hdr_data2, data_path = self.read_band2(50, path1)
        hyper_picture = np.array(hdr_data2)
        
        objpoints , imgpoints , false_list_hyper = FPP_system_calibration.chessbroad_point(
            self , hyper_picture, self.corner_size, len(hyper_picture[:,0,0]), self.length
            )

        print('----------')
        print(len(objpoints), len(imgpoints))
        ret_hyper , mtx_hyper , dist , R , T = FPP_system_calibration.camera_calibration(
            # self , objpoints, imgpoints, (512,512), self.output_path, "hyper" , True
            self , objpoints, imgpoints, (1920,1360), self.output_path, "hyper" , True
            )
        
        path_rgb = Path(self.camera_path)
        path = [x for x in path_rgb.glob("*/pointcloud/*/color_*.png")]
        print('----------')
        print(path)
        rgb , resx ,resy = FPP_system_calibration.image_input2(self , path)
        objpoints1 , imgpoints1 , false_list_rgb  = FPP_system_calibration.chessbroad_point(
            self , rgb, self.corner_size, len(hyper_picture[:,0,0]), self.length
            )

        ret_rgb , mtx_rgb , dist1 , R1 , T1 = FPP_system_calibration.camera_calibration(
            self , objpoints1, imgpoints1, (resx,resy), self.output_path, "rgb" , False
            )
        valid_indices = []
        hyper_idx = 0
        rgb_idx = 0

        # 由于两个相机的false_list可能不同，需要找出共同的成功检测图片
        for i in range(len(hyper_picture[:,0,0])):
            if i not in false_list_hyper and i not in false_list_rgb:
                valid_indices.append(i)

        # objpoints_common = [objpoints[i] for i in valid_indices]
        # imgpoints_hyper_common = [imgpoints[i] for i in valid_indices]
        imgpoints_rgb_common = [imgpoints1[i] for i in valid_indices]

        ret, cameraMatrix1, distCoeffs1, cameraMatrix2, distCoeffs2, R, T, E, F = cv.stereoCalibrate(
            objpoints , imgpoints_rgb_common , imgpoints , mtx_rgb , dist1 , mtx_hyper, dist,
            (resx,resy), flags=cv.CALIB_FIX_INTRINSIC)
        
        output_name = "hyper_rgb_T.txt"
        output_path = self.output_path / output_name
        np.savetxt(str(output_path) , T , fmt='%f', delimiter=',')

        output_name = "hyper_rgb_R.txt"
        output_path = self.output_path / output_name
        np.savetxt(str(output_path) , R , fmt='%f', delimiter=',')
        
        print(f"相机重投影误差：{ret_rgb};最好小于0.1")
        print(f"高光谱重投影误差：{ret_hyper};最好小于0.1")
        print(f"系统重投影误差：{ret}")
        
if __name__ == "__main__":
    # f1 = '/Volumes/My Passport/云冈石窟项目/hyper-3D标定/bining1'
    f1 = '/Volumes/One Touch/石窟项目/hyper-3D标定/bining1/hyper'
    f1 = '/Volumes/My Passport/云冈石窟项目/20250429三维校准测试/20250429/hyper'
    f1 = r'E:\云冈石窟项目\20250429三维校准测试\20250429\hyper'
    f1 = r'E:\yungang\20250429\20250429\hyper'
    f1 = r'D:\BaiduNetdiskDownload\yungang\calib-0517\test-Binning=1'
    f1 = r'G:\可移动文物\20251027\棋盘格标定板'
    # f2 = '/Volumes/One Touch/石窟项目/hyper-3D标定/3d-bining1'
    f2 = '/Volumes/One Touch/石窟项目/hyper-3D标定/bining1/rgb'
    f2 = '/Users/gordon/data/光谱成像案例/石窟/250429/rgb'
    f2 = r'E:\云冈石窟项目\20250429三维校准测试\20250429\3D-RGB'
    f2 = r'E:\yungang\20250429\20250429\3D-RGB'
    # f2 = r'D:\BaiduNetdiskDownload\yungang\calib-0517\process_binning1'
    f2 = r'G:\可移动文物\20251027\棋盘格标定板'
    # cali = FPP_system_calibration(f1, f2) 
    cali = Hyperspectral_camera_calibration(f1, f2)
    cali.run()
    pass
