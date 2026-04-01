import numpy as np

class HsiFlattener:
    """多光谱图像展平与重建的简化工具"""
    
    @staticmethod
    def flatten(image):
        """展平多光谱图像"""
        original_shape = image.shape
        flattened = image.reshape(-1, image.shape[-1])
        return flattened, original_shape
    
    @staticmethod
    def reconstruct(flattened_pixels, original_shape):
        """重建多光谱图像"""
        return flattened_pixels.reshape(original_shape)
    
    @staticmethod
    def flatten_with_coords(image):
        """展平并保留坐标"""
        if image.ndim == 3:
            height, width, bands = image.shape
        else:
            height, width = image.shape
            bands = 1
            image = image.reshape(height, width, 1)
        
        # 生成坐标
        coords = np.array([(i, j) for i in range(height) for j in range(width)])
        
        # 展平图像
        flattened = image.reshape(-1, bands)
        
        return flattened, coords, image.shape