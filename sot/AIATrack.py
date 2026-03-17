import os
import sys
import numpy as np
import torch

from .BaseTracker import BaseTracker

from sot.AiATrack.lib.test.tracker.aiatrack  import AIATRACK as AIATrackRaw
from sot.AiATrack.lib.test.parameter.aiatrack import parameters  # 取决于 AiATrack 项目实际接口


class AiATrackTracker(BaseTracker):
    """
    适配 AiATrack 的 SOT Tracker，使其接口与 SiamXTracker 一致：
      - init(img, target_pos, target_sz)
      - track(img) -> (target_pos, target_sz)
    """

    def __init__(self,
                 checkpoint_path: str,
                 dataset_name: str = "lasot",
                 cfg_name: str = "baseline"):
        super().__init__()

        # 1. 构造 AiATrack 的 params 对象
        params = parameters("baseline")  # cfg_name 一般是 baseline
        params.checkpoint = checkpoint_path
        # 这里 params.search_size / search_factor 一般在 cfg 里已有

        # 2. 创建原始 AIATRACK 实例
        self.raw = AIATrackRaw(params, dataset_name=dataset_name)

        # 3. 保存当前 bbox 状态（x1,y1,w,h）
        self.state = None


    def init(self, rgb, target_pos, target_sz):
        """
        rgb: HxWx3, RGB
        target_pos: (cx, cy)
        target_sz:  (w, h)
        """
        cx, cy = target_pos
        w, h = target_sz

        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        init_bbox = [x1, y1, w, h]

        info = {"init_bbox": init_bbox}
        self.raw.initialize(rgb, info)
        self.state = init_bbox


    def track(self, rgb):
        """
        rgb: HxWx3, RGB
        return:
            target_pos: (cx, cy)
            target_sz:  (w, h)
        """
        out = self.raw.track(rgb)
        bbox = out["target_bbox"]  # [x1,y1,w,h]
        x1, y1, w, h = bbox

        cx = x1 + w / 2.0
        cy = y1 + h / 2.0

        self.state = bbox

        return np.array([cx, cy], dtype=np.float32), np.array([w, h], dtype=np.float32)
