import os
import torch
import numpy as np
from PIL import Image
# 假设 BaseTracker 在你的项目路径下
# from .BaseTracker import BaseTracker
from EfficientTAM.efficient_track_anything.build_efficienttam import build_efficienttam_video_predictor


class EfficientTAMTracker:
    """Efficient-Track-Anything 抽象接口实现"""

    def __init__(self, model_cfg, checkpoint, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        # 1. 构建模型
        self.predictor = build_efficienttam_video_predictor(model_cfg, checkpoint, device=self.device)

        # 2. 状态维护
        self.inference_state = None
        self.obj_id = 1  # 默认追踪 ID

        # 3. 性能优化配置
        if "cuda" in str(self.device):
            # 使用 bfloat16 以获得更快的推理速度 (取决于显卡支持)
            self.autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16)
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        else:
            self.autocast_ctx = torch.inference_mode()  # CPU 模式下的占位符

    def init_video(self, video_path):
        """
        SAM2/Efficient-TAM 需要预先初始化视频路径或帧列表
        video_path: 包含 JPEG 序列的文件夹路径
        """
        if self.inference_state is not None:
            self.predictor.reset_state(self.inference_state)
        self.inference_state = self.predictor.init_state(video_path=video_path)

    def init(self, frame_idx, obj_id, points=None, labels=None, box=None):
        """
        在特定帧通过点或框初始化目标
        points: np.array [[x, y], ...]
        labels: np.array [1, 0, ...] (1为正点，0为负点)
        box: np.array [x1, y1, x2, y2]
        """
        self.obj_id = obj_id

        with self.autocast_ctx:
            _, out_obj_ids, out_mask_logits = self.predictor.add_new_points_or_box(
                inference_state=self.inference_state,
                frame_idx=frame_idx,
                obj_id=self.obj_id,
                points=points,
                labels=labels,
                box=box,
            )

        # 返回当前帧生成的掩码 (Binary Mask)
        mask = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze()
        return mask

    def track(self):
        """
        开始全视频传播。
        由于 SAM2 的机制是基于 Generator 的传播，
        这里返回一个生成器，逐帧吐出结果。
        """
        with self.autocast_ctx:
            for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(self.inference_state):
                # 转换 logit 为 binary mask
                # {obj_id: mask_ndarray}
                masks = {
                    out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
                    for i, out_obj_id in enumerate(out_obj_ids)
                }
                yield out_frame_idx, masks

    def reset(self):
        """重置推理状态"""
        if self.inference_state:
            self.predictor.reset_state(self.inference_state)