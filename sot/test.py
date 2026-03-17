import torch
import numpy as np
import cv2

print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"当前 GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA 版本: {torch.version.cuda}")
print(f"OpenCV 版本: {cv2.__version__}")
print(f"Numpy 版本: {np.__version__}")
