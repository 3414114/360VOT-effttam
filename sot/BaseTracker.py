import abc
import numpy as np

class BaseTracker(abc.ABC):
    """统一抽象接口：任何 tracker 都必须实现"""

    @abc.abstractmethod
    def init(self, img_rgb, target_pos, target_sz):
        """初始化模板特征等"""
        pass

    @abc.abstractmethod
    def track(self, img_rgb):
        """输入下一帧，返回新的 (target_pos,target_sz)"""
        pass

    def bfov_dict_to_mask_simple(self,bfov_dict, H, W):
        """
        直接根据 BFoV 的经纬度 + FOV 角度，在 ERP 图上生成一个矩形近似 mask。
        这个公式已经和你的 bbox 对上了，可以认为是“BFoV 在 ERP 上的投影包围框”。

        bfov_dict: {"clon","clat","fov_h","fov_v","rotation"}
        H, W: 原始全景图的高和宽
        """
        clon = float(bfov_dict["clon"])  # 经度 [-180, 180]
        clat = float(bfov_dict["clat"])  # 纬度 [-90, 90]
        fov_h = float(bfov_dict["fov_h"])  # 水平视场角（度）
        fov_v = float(bfov_dict["fov_v"])  # 垂直视场角（度）

        # ERP 标准映射（和 360VOT 提供的 bbox 对过）
        # 经度：-180~180 → x: 0~W
        cx = (clon + 180.0) / 360.0 * W
        # 纬度： 90~ -90 → y: 0~H   （上方是北极）
        cy = (90.0 - clat) / 180.0 * H

        # 角度 → 像素尺寸
        w = fov_h / 360.0 * W
        h = fov_v / 180.0 * H

        x1 = int(round(cx - w / 2.0))
        y1 = int(round(cy - h / 2.0))
        x2 = int(round(cx + w / 2.0))
        y2 = int(round(cy + h / 2.0))

        # 边界裁剪
        x1 = max(0, min(x1, W - 1))
        y1 = max(0, min(y1, H - 1))
        x2 = max(0, min(x2, W))
        y2 = max(0, min(y2, H))

        mask = np.zeros((H, W), dtype=np.uint8)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1

        return mask

