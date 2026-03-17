import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn.functional as F
import numpy as np
import cv2

class GlobalReID:
    def __init__(self, device="cuda"):
        self.device = device
        # 加载轻量级预训练模型 (ResNet18)
        self.model = models.resnet18(pretrained=True)
        # 去掉分类层，只保留特征提取 (Output: 512维向量)
        self.model.fc = nn.Identity()
        self.model.to(device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        self.target_feature = None
        self.similarity_threshold = 0.35  # 相似度阈值，低于此值认为未找到

    def extract_feature(self, img_numpy):
        """
        输入: Numpy image (H, W, 3) BGR or RGB
        输出: Normalized feature vector (1, 512)
        """
        # 确保是 RGB
        if img_numpy.shape[2] == 3:
            img_numpy = cv2.cvtColor(img_numpy, cv2.COLOR_BGR2RGB)

        img_tensor = self.transform(img_numpy).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feature = self.model(img_tensor)
            # 归一化，方便计算余弦相似度
            feature = F.normalize(feature, p=2, dim=1)

        return feature

    def init_target(self, img_crop):
        """第一帧初始化时调用，记录目标的特征"""
        self.target_feature = self.extract_feature(img_crop)
        print("Global ReID: Target feature initialized.")

    def search_best_candidate(self, candidate_imgs):
        """
        输入: 候选图片列表 [img1, img2, ...]
        输出: 最佳匹配的索引, 最大相似度
        """
        if self.target_feature is None:
            return -1, 0.0

        max_score = -1.0
        best_idx = -1

        for idx, img in enumerate(candidate_imgs):
            # 跳过纯黑或无效图片
            if img is None or np.mean(img) < 10:
                continue

            curr_feat = self.extract_feature(img)
            # 计算余弦相似度
            score = torch.mm(self.target_feature, curr_feat.t()).item()

            if score > max_score:
                max_score = score
                best_idx = idx

        return best_idx, max_score