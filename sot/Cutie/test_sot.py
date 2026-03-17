import os
import sys
import json
import cv2
import torch
from tqdm import tqdm
from utils import Bfov
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, PROJECT_ROOT)

from framework_torch import OmniFrameworkTorch

import numpy as np

import os
import matplotlib.pyplot as plt
from PIL import Image
from utils import Bfov
import torch

from torchvision.transforms.functional import to_tensor
from cutie.inference.inference_core import InferenceCore
from cutie.utils.get_default_model import get_default_model


class CutieAdapter:
    def __init__(self, model_path=None):
        # Cutie 默认会自动下载权重，model_path 这里留空即可兼容你的旧接口
        self.cutie = get_default_model()
        self.processor = InferenceCore(self.cutie, cfg=self.cutie.cfg)
        # 设置最大处理尺寸，防止显存爆炸（根据需要调整，-1为原图）
        self.processor.max_internal_size = 480

    @torch.inference_mode()
    def track_first_frame(self, image, mask):
        """
        初始化首帧
        image: numpy array (H, W, 3), uint8, 0-255
        mask: numpy array (H, W), uint8, 0/1
        """
        # 关键：每次初始化新序列时，必须清空 Cutie 的记忆！
        self.processor.clear_memory()

        # 1. 图像转 Tensor (3, H, W), float 0-1
        image_ten = to_tensor(image).cuda().float()

        # 2. Mask 转 Tensor
        # Cutie 需要 mask 包含 object id。这里假设单目标，ID=1
        mask_ten = torch.from_numpy(mask).cuda().float()

        # 3. 指定 Object ID
        objects = [1]

        # 4. 传入 Cutie
        self.processor.step(image_ten, mask_ten, objects=objects)

    @torch.inference_mode()
    def track_next_frame(self, image):
        """
        跟踪下一帧
        image: numpy array (H, W, 3), uint8
        return: mask numpy array (H, W), uint8 0/1
        """
        # 1. 图像转 Tensor
        image_ten = to_tensor(image).cuda().float()

        # 2. 推理
        output_prob = self.processor.step(image_ten)

        # 3. 概率转 Mask
        # output_prob_to_mask 会返回 (H, W) 的 tensor，值为 object_id
        mask_ten = self.processor.output_prob_to_mask(output_prob)

        # 4. 转回 Numpy uint8
        pred_mask = mask_ten.cpu().numpy().astype(np.uint8)

        return pred_mask


# 1. 初始化 Tracker
tracker = CutieAdapter()
def bfov_obj_to_mask_simple(bfov_obj, H, W):
    """
    直接根据 BFoV 的经纬度 + FOV 角度，在 ERP 图上生成一个矩形近似 mask。
    这个公式已经和你的 bbox 对上了，可以认为是“BFoV 在 ERP 上的投影包围框”。

    bfov_dict: {"clon","clat","fov_h","fov_v","rotation"}
    H, W: 原始全景图的高和宽
    """
    clon = float(bfov_obj.clon)  # 经度 [-180, 180]
    clat = float(bfov_obj.clat)  # 纬度 [-90, 90]
    fov_h = float(bfov_obj.fov_h)  # 水平视场角（度）
    fov_v = float(bfov_obj.fov_v)  # 垂直视场角（度）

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
def rgbCombineWithMask(rgb, mask,filePath):
    mask_color = np.zeros_like(rgb)
    mask_color[:, :, 2] = mask  # 红色通道

    # alpha 透明度叠加
    alpha = 0.5
    overlay = cv2.addWeighted(rgb, 1.0, mask_color, alpha, 0)

    cv2.imwrite(filePath, overlay)




class _360Tracker:
    def __init__(self, device="cuda",debug_mode=False,seq_name="0001",data_root="360votData",is_360=True):
        self.device = device
        self.fw = None  # OmniFrameworkTorch
        self.sot = None  # base tracker
        self.gen = None  # sot propagate generator
        self.before_Bfov = None  # 上一张预测的 BFoV
        self.omni = None
        self.last_pano_mask = None  # 上一帧的全景 mask

        print("Loading sot")

        self.srPath = "SearchRegion"
        self.videoDir = os.path.join(data_root,seq_name,"image")
        print("----------",self.videoDir)
        self.markPath = os.path.join("benchmark","360VOT-bfov-results","360-Cutie")
        self.seq_name = seq_name
        self.debug_mode = debug_mode
        if not os.path.exists(self.markPath):
            os.makedirs(self.markPath)
        if not os.path.exists("SearchRegion"):
            os.makedirs("SearchRegion")
        if debug_mode:
            if not  os.path.exists("preMask"):
                os.makedirs("preMask")
            if not  os.path.exists("panoMask"):
                os.makedirs("panoMask")
            if not  os.path.exists("SearchRegionWithMask"):
                os.makedirs("SearchRegionWithMask")
            if not os.path.exists("PanoWithMask"):
                os.makedirs("PanoWithMask")
            if not  os.path.exists("debug_candidates"):
                os.makedirs("debug_candidates")
        self.sot = tracker
        self.kf = None # Kalman filter for BFoV smoothing
        self.is_lost = False
        self.lost_counter = 0



    def _ensure_fw(self, H, W):
        if self.fw is None:
            self.fw = OmniFrameworkTorch(
                ori_width=W,
                ori_height=H,
                out_width=1024,
                out_height=1024,
                save_inter=True,
                device=self.device
            )
            print(f"OmniFrameworkTorch initialized: ori=({H},{W}),out=({1024},{1024})")


    def init_first_frame_mask(self, rgb, mask,bfov=None):
        """
        用全景 mask 初始化（需 bfov 推断）。
        mask_np: numpy uint8, (H,W), 0/255
        """

        H, W = rgb.shape[:2]
        self.ori_H, self.ori_W = H, W
        self._ensure_fw(H, W)



        rgb_sr, msk_sr = self.fw.obtain_search_region(rgb, mask,gt_bfov=bfov)

        # rgb_sr: torch tensor, (3,H,W) 或 (H,W,3) 取决于实现
        if rgb_sr.dim() == 3 and rgb_sr.shape[0] == 3:
            rgb_sr_np = rgb_sr.permute(1, 2, 0).cpu().numpy()
        else:
            rgb_sr_np = rgb_sr.cpu().numpy()

        # 还原到 0~255
        rgb_sr_np = (rgb_sr_np * 255.0).clip(0, 255).astype(np.uint8)

        savePath = os.path.join(self.srPath, "000000.jpg")
        cv2.imwrite(savePath, rgb_sr_np)
        # msk_sr: 0/1，转 numpy
        msk_sr_np = msk_sr.cpu().numpy().astype(np.uint8)  # 0/1


        self.sot.track_first_frame(rgb_sr_np, msk_sr_np)
        if bfov is not None:
            with open(os.path.join(self.markPath, f"{self.seq_name}.txt"), "w") as f:
                f.write(
                    f"{bfov.clon:.18e} "
                    f"{bfov.clat:.18e} "
                    f"{bfov.fov_h:.18e} "
                    f"{bfov.fov_v:.18e} "
                    f"{bfov.rotation:.18e}\n"
                )
            self.before_Bfov = bfov

    def init_no360(self, rgb, mask):
        # 1. 获取并保存原始尺寸 (用于后续还原结果)
        H, W = rgb.shape[:2]
        self.ori_H, self.ori_W = H, W

        # 2. 【核心修改】计算缩放比例，强制短边为 480 像素
        # 相比单纯 /2，这种方式能适应各种分辨率，显存占用最稳
        TARGET_SHORT_SIDE = 480
        scale = TARGET_SHORT_SIDE / min(H, W)

        # 3. 计算新尺寸 (必须是 16 的倍数，XMem 的硬性要求)
        new_H = int(H * scale) // 16 * 16
        new_W = int(W * scale) // 16 * 16

        print(f"Init Resize: {W}x{H} -> {new_W}x{new_H} (Scale: {scale:.3f})")

        # 4. 对 RGB 和 Mask 进行降采样
        # RGB 使用线性插值 (INTER_LINEAR) 保证画质
        # Mask 使用最近邻插值 (INTER_NEAREST) 严防出现小数，保持 0/1 整数标签
        rgb_small = cv2.resize(rgb, (new_W, new_H), interpolation=cv2.INTER_LINEAR)
        mask_small = cv2.resize(mask, (new_W, new_H), interpolation=cv2.INTER_NEAREST)

        # 5. 确保 Tracker 初始化使用的新尺寸
        self._ensure_fw(new_H, new_W)

        # 6. 送入 Tracker 初始化
        self.sot.track_first_frame(rgb_small, mask_small)


    def track_step(self, rgb, frame_idx=None):

        # ---- 裁剪 search region ----
        rgb_sr, _ = self.fw.obtain_search_region(rgb, self.last_pano_mask)

        if rgb_sr.dim() == 3 and rgb_sr.shape[0] == 3:
            rgb_sr_np = rgb_sr.permute(1, 2, 0).cpu().numpy()
        else:
            rgb_sr_np = rgb_sr.cpu().numpy()

        # ⭐⭐ 修正点：从 0~1 还原到 0~255
        rgb_sr_np = (rgb_sr_np * 255.0).clip(0, 255).astype(np.uint8)
        file_name = f"{frame_idx:06d}.jpg"

        savePath = os.path.join(self.srPath, file_name)
        cv2.imwrite(savePath, rgb_sr_np)
        print("Saved search region to:", savePath)
        # ---- 使用 sot 跟踪 ----
        pred_mask = self.sot.track_next_frame(rgb_sr_np)
        mask_255 = (pred_mask * 255).astype(np.uint8)  # 转回 0/255
        #todo 强制等待 GPU 搞定这一帧，防止“贪多嚼不烂”
        torch.cuda.synchronize()
        # === ⭐ 回投至全景 ===
        prd_full_np, valid = self.fw.reproject_search_region(mask_255)
        #save
        bfov=self.fw.cur_prd_bfov

        if bfov is None:
            bfov = self.before_Bfov
        with open(os.path.join(self.markPath,f"{self.seq_name}.txt"), "a") as f:
            f.write(
                f"{bfov.clon:.18e} "
                f"{bfov.clat:.18e} "
                f"{bfov.fov_h:.18e} "
                f"{bfov.fov_v:.18e} "
                f"{bfov.rotation:.18e}\n"
            )


        self.before_Bfov = bfov
        # 若丢失，则提示
        #if not valid:
        #    print(f"[Frame {frame_idx}] ⚠ Lost target → using fallback search region")
        #    self.last_pano_mask = None  # 放弃使用上一次的 mask
        #else:
        #    self.last_pano_mask = prd_full_np
        #    print(f"[Frame {frame_idx}] Valid BFoV updated → search region refined")
        if self.debug_mode:
            full_path = os.path.join("panoMask", file_name)
            cv2.imwrite(full_path, prd_full_np)
            #rgb prd_full_np合成为一张
            panoWithMaskPath = os.path.join("PanoWithMask", file_name)
            rgbCombineWithMask(rgb, prd_full_np,panoWithMaskPath)
            #searchRegionWithMask
            srWithMaskPath = os.path.join("SearchRegionWithMask", file_name)
            rgbCombineWithMask(rgb_sr_np, mask_255,srWithMaskPath)




def votDataMask(seq_name="0001",data_root="360votData",debug_mode=False):
    first_name = "000000.jpg"
    image_dir = os.path.join(THIS_DIR, data_root, f"{seq_name}/image")
    # 读取首帧
    first_img_path = os.path.join(image_dir, first_name)
    imageNums = len(os.listdir(image_dir))
    first_img = cv2.imread(first_img_path)
    if first_img is None:
        raise FileNotFoundError(first_img_path)
    #bgr 2 rgb

    json_path = os.path.join(THIS_DIR,data_root,f"{seq_name}/label.json")
    with open(json_path, "r") as f:
        anno = json.load(f)
    bbox_info = anno[first_name]["bbox"]
    cx = bbox_info["cx"]
    cy = bbox_info["cy"]
    w  = bbox_info["w"]
    h  = bbox_info["h"]
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    #对x做循环逻辑，全景

    bbox = np.array([x1, y1, x2, y2])
    bfov = anno[first_name]["rbfov"]
    bfov_obj = Bfov(
        lon=bfov["clon"],
        lat=bfov["clat"],
        fov_h=bfov["fov_h"],
        fov_v=bfov["fov_v"],
        rotation=bfov["rotation"],
    )
    # 初始化 tracker
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tracker = _360Tracker(device=device,debug_mode=debug_mode,seq_name=seq_name,data_root=data_root)
    #tracker.init_first_frame_bbox(first_img, bbox,bfov=bfov)
    tracker.init_first_frame_mask(first_img, bfov_obj_to_mask_simple(bfov_obj, first_img.shape[0], first_img.shape[1]),bfov=bfov_obj)
    for i in tqdm(range(1, imageNums), desc=f"  - Frame", leave=False):
        name = f"{i:06d}.jpg"
        img_path = os.path.join(image_dir, name)
        img = cv2.imread(img_path)
        if img is None:
            # tqdm.write 可以防止打印内容破坏进度条结构
            tqdm.write(f"Skip: {img_path}")
            continue
        else:
            tracker.track_step(img, frame_idx=i)


if __name__ == "__main__":
    data_root = "../EfficientTAM/my_data/360vot"
    # 过滤掉非文件夹文件，确保只处理序列目录
    seq_list = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
    seq_list.sort()

    # 使用 tqdm 包裹序列列表
    # desc: 进度条左侧的描述文字
    pbar = tqdm(seq_list, desc="Total Progress")
    #seq_name = "0002"
    #votDataBox(seq_name=seq_name,data_root=data_root,debug_mode=False)
    seq_name = "0006"
    votDataMask(seq_name=seq_name,data_root=data_root)

    # 构建对象
    # bfov = Bfov(
    #     lon=val_lon,
    #     lat=val_lat,
    #     fov_h=val_fov_h,
    #     fov_v=val_fov_v,
    #     rotation=0.0
    # )
    # img_path = os.path.join(data_root, seq_name, "image", "000202.jpg")
    # ori_H, ori_W = cv2.imread(img_path).shape[:2]
    # last_pano_mask = bfov_obj_to_mask_simple(bfov, ori_H, ori_W)
    # cv2.imwrite("test_bfov_mask.jpg", last_pano_mask)
    # for seq_name in pbar:
    #     # 如果在benchmark目录下已经存在结果文件，则跳过该序列
    #     result_path = os.path.join("benchmark","360VOT-bfov-results","360-Cutie",f"{seq_name}.txt")
    #     if os.path.exists(result_path):
    #         tqdm.write(f"Skip existing result for sequence: {seq_name}")
    #         continue
    #     votDataMask(seq_name=seq_name, data_root=data_root,debug_mode=False)