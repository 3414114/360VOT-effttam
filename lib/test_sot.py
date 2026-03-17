import os
import sys
import json
import cv2
import torch

from utils import Bfov
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, PROJECT_ROOT)

from framework_torch import OmniFrameworkTorch
import numpy as np
from sot.SiamXTracker import SiamXTracker

def cxywh_to_xyxy(cx, cy, w, h, W, H):
    x1 = max(0, min(int(round(cx - w / 2.0)), W - 1))
    y1 = max(0, min(int(round(cy - h / 2.0)), H - 1))
    x2 = max(0, min(int(round(cx + w / 2.0)), W))
    y2 = max(0, min(int(round(cy + h / 2.0)), H))
    return x1, y1, x2, y2

def xyxy_to_cxywh(x1, y1, x2, y2):
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1)
    h = (y2 - y1)
    return cx, cy, w, h

def mask_to_cxywh(mask_np):
    ys, xs = np.where(mask_np > 0)
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    return xyxy_to_cxywh(x1, y1, x2, y2)

def xyxy_to_mask(x1, y1, x2, y2, H, W, device):
    mask = torch.zeros((H, W), dtype=torch.uint8, device=device)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return mask

def bfov_obj_to_dict(bfov_obj):
    if bfov_obj is None:
        return None

    def to_float(x):
        if hasattr(x, "item"):   # torch.Tensor
            return float(x.item())
        return float(x)

    return {
        "clon":     to_float(bfov_obj.clon),
        "clat":     to_float(bfov_obj.clat),
        "fov_h":    to_float(bfov_obj.fov_h),
        "fov_v":    to_float(bfov_obj.fov_v),
        "rotation": to_float(bfov_obj.rotation),
    }

def bfov_dict_to_mask_simple(bfov_dict, H, W):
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



class _360Tracker:
    def __init__(self, resume_path="./SiamX.pth", device="cuda"):
        self.device = device
        self.fw = None  # OmniFrameworkTorch
        self.net = None  # SiamX 网络
        self.sot = None  # base tracker
        self.state = None  # SiamX 内部 SOT 状态
        self.last_pano_mask = None  # torch.uint8, (H,W), 0/1
        # 1. 加载 SiamX
        print("Loading SiamX net:", resume_path)
        self.sot = SiamXTracker(resume=resume_path)

    def _ensure_fw(self, H, W):
        if self.fw is None:
            self.fw = OmniFrameworkTorch(
                ori_width=W,
                ori_height=H,
                out_width=255,
                out_height=255,
                save_inter=True,
                device=self.device
            )
            print(f"OmniFrameworkTorch initialized: ori=({H},{W}),out=(255,255)")
            # 建议在 framework_torch 里把 out_width/out_height 改成 255×255，
            # 更贴近 SiamX 的训练尺度。
    def init_first_frame_mask(self, rgb, mask_np):
        """
        用全景 mask 初始化（需 bfov 推断）。
        mask_np: numpy uint8, (H,W), 0/255
        """
        H, W = rgb.shape[:2]
        self.ori_H, self.ori_W = H, W
        self._ensure_fw(H, W)
        pano_mask_np = (mask_np > 0).astype(np.uint8)
        cv2.imwrite("rgb_init.png", rgb)
        cv2.imwrite("pano_mask_init.png", pano_mask_np * 255)
        rgb_sr, msk_sr = self.fw.obtain_search_region(rgb, pano_mask_np)

        # rgb_sr: torch tensor, (3,H,W) 或 (H,W,3) 取决于实现
        if rgb_sr.dim() == 3 and rgb_sr.shape[0] == 3:
            rgb_sr_np = rgb_sr.permute(1, 2, 0).cpu().numpy()
        else:
            rgb_sr_np = rgb_sr.cpu().numpy()

        # 还原到 0~255
        rgb_sr_np = (rgb_sr_np * 255.0).clip(0, 255).astype(np.uint8)
        cv2.imwrite("sr_rgb_sr.png", rgb_sr_np)
        # msk_sr: 0/1，转 numpy
        msk_sr_np = msk_sr.cpu().numpy().astype(np.uint8)  # 0/1

        # 用局部 mask 得到局部 bbox（cxywh）
        cx_l, cy_l, w_l, h_l = mask_to_cxywh(msk_sr_np)

        target_pos = np.array([cx_l, cy_l], dtype=np.float32)
        target_sz  = np.array([w_l, h_l], dtype=np.float32)

        self.sot.init(rgb_sr_np, target_pos, target_sz)

        print("[INIT] init_first_frame_mask OK")
        return rgb_sr_np, msk_sr_np, pano_mask_np
    def init_first_frame_bbox(self, rgb, bbox_xy12):
        """
        直接用 ERP 上的 bbox 初始化（无需 bfov）。
        bbox,x1,y1,x2,y2 格式，像素坐标系。
        """
        H, W = rgb.shape[:2]
        self.ori_H, self.ori_W = H, W
        self._ensure_fw(H, W)
        x1, y1, x2, y2 = bbox_xy12
        pano_mask_np = xyxy_to_mask(x1, y1, x2, y2, H, W, device=self.device).cpu().numpy().astype(np.uint8)
        cv2.imwrite("rgb_init.png", rgb)
        cv2.imwrite("pano_mask_init.png", pano_mask_np * 255)
        rgb_sr, msk_sr = self.fw.obtain_search_region(rgb, pano_mask_np)

        # rgb_sr: torch tensor, (3,H,W) 或 (H,W,3) 取决于实现
        if rgb_sr.dim() == 3 and rgb_sr.shape[0] == 3:
            rgb_sr_np = rgb_sr.permute(1, 2, 0).cpu().numpy()
        else:
            rgb_sr_np = rgb_sr.cpu().numpy()

        # 还原到 0~255
        rgb_sr_np = (rgb_sr_np * 255.0).clip(0, 255).astype(np.uint8)
        cv2.imwrite("sr_rgb_sr.png", rgb_sr_np)
        # msk_sr: 0/1，转 numpy
        msk_sr_np = msk_sr.cpu().numpy().astype(np.uint8)  # 0/1

        # 用局部 mask 得到局部 bbox（cxywh）
        cx_l, cy_l, w_l, h_l = mask_to_cxywh(msk_sr_np)

        target_pos = np.array([cx_l, cy_l], dtype=np.float32)
        target_sz  = np.array([w_l, h_l], dtype=np.float32)

        self.sot.init(rgb_sr_np, target_pos, target_sz)

        print("[INIT] init_first_frame_bbox OK:", bbox_xy12)
        return rgb_sr_np, msk_sr_np, pano_mask_np

    # --------- 第一步：首帧初始化 ----------
    def init_first_frame(self, rgb, bfov_dict):
        H, W = rgb.shape[:2]
        self.ori_H, self.ori_W = H, W
        self._ensure_fw(H, W)

        print("[INIT] bfov:", bfov_dict)
        self.init_fov_h = bfov_dict["fov_h"]
        self.init_fov_v = bfov_dict["fov_v"]
        pano_mask_np = bfov_dict_to_mask_simple(bfov_dict, H, W)
        bfov = Bfov(
            lon=bfov_dict["clon"],
            lat=bfov_dict["clat"],
            fov_h=bfov_dict["fov_h"],
            fov_v=bfov_dict["fov_v"],
            rotation=bfov_dict["rotation"]
        )
        rgb_sr, msk_sr = self.fw.obtain_search_region(rgb, pano_mask_np)

        if rgb_sr.dim() == 3 and rgb_sr.shape[0] == 3:
            rgb_sr_np = rgb_sr.permute(1, 2, 0).cpu().numpy()
        else:
            rgb_sr_np = rgb_sr.cpu().numpy()

        # ⭐⭐ 修正点：从 0~1 还原到 0~255
        rgb_sr_np = (rgb_sr_np * 255.0).clip(0, 255).astype(np.uint8)
        msk_sr_np = msk_sr.cpu().numpy().astype(np.uint8) * 255  # 0/1 → 0/255

        # 从局部 mask 计算 bbox（如果你用 cx_l, cy_l, w_l, h_l 也是 OK）
        ys, xs = np.where(msk_sr_np > 0)
        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        cx_l = (x1 + x2) / 2.0
        cy_l = (y1 + y2) / 2.0
        w_l = (x2 - x1)
        h_l = (y2 - y1)

        target_pos = np.array([cx_l, cy_l], dtype=np.float32)
        target_sz = np.array([w_l, h_l], dtype=np.float32)

        self.sot.init(rgb_sr_np, target_pos, target_sz)

        print("[INIT] SOT initialized with projected local bbox")
        print("[INIT] Fixed SR for tracking")

        return rgb_sr_np, msk_sr_np, pano_mask_np

    # --------- 第二步：单帧跟踪 + 返回中间状态 ----------
    def track_step(self, rgb, frame_idx=None):

        # ---- 裁剪 search region ----
        rgb_sr, _ = self.fw.obtain_search_region(
            rgb,
           None
        )

        if rgb_sr.dim() == 3 and rgb_sr.shape[0] == 3:
            rgb_sr_np = rgb_sr.permute(1, 2, 0).cpu().numpy()
        else:
            rgb_sr_np = rgb_sr.cpu().numpy()

        # ⭐⭐ 修正点：从 0~1 还原到 0~255
        rgb_sr_np = (rgb_sr_np * 255.0).clip(0, 255).astype(np.uint8)
        Ws, Hs = rgb_sr_np.shape[1], rgb_sr_np.shape[0]
        # ---- SOT 跟踪 ----
        target_pos, target_sz = self.sot.track(rgb_sr_np)

        cx, cy = target_pos
        w_pred, h_pred = target_sz

        x1 = cx - w_pred / 2.0
        y1 = cy - h_pred / 2.0
        x2 = cx + w_pred / 2.0
        y2 = cy + h_pred / 2.0

        # 4. 为了做 mask，需要整数索引 + 边界裁剪
        x1_i = max(0, min(int(round(x1)), Ws - 1))
        y1_i = max(0, min(int(round(y1)), Hs - 1))
        x2_i = max(0, min(int(round(x2)), Ws))
        y2_i = max(0, min(int(round(y2)), Hs))

        mask_sr = torch.zeros((Hs, Ws), dtype=torch.uint8, device=self.device)
        if x2_i > x1_i and y2_i > y1_i:
            mask_sr[y1_i:y2_i, x1_i:x2_i] = 1
        else:
            print(f"[Frame {frame_idx}] ⚠ bbox invalid, masking skipped")


        # numpy 版局部 mask（0/255）方便保存 & 下游传回 framework
        local_mask_np = (mask_sr.cpu().numpy().astype(np.uint8) * 255)


        # === ⭐ 回投至全景 ===
        prd_full_np, valid = self.fw.reproject_search_region(local_mask_np)

        # 若丢失，则提示
        #if not valid:
        #    print(f"[Frame {frame_idx}] ⚠ Lost target → using fallback search region")
        #    self.last_pano_mask = None  # 放弃使用上一次的 mask
        #else:
        #    self.last_pano_mask = prd_full_np
        #    print(f"[Frame {frame_idx}] Valid BFoV updated → search region refined")
        print("[Frame {}] Reprojected mask, valid={}".format(frame_idx, valid))
        bfov_obj = self.fw.cur_prd_bfov
        if bfov_obj is None:
            print(f"[Frame {frame_idx}] ⚠ bfov_obj is None!")
            bfov_obj = Bfov(
                lon=0.0,
                lat=0.0,
                fov_h=0.0,
                fov_v=0.0,
                rotation=0.0
            )
        #self.last_pano_mask = bfov_dict_to_mask_simple(bfov_dict, self.ori_H, self.ori_W)
        # === 下一帧输入给 obtain_search_region 的 mask 就是这个 prd_full_np ===
        return rgb_sr_np, local_mask_np, prd_full_np, bfov_obj

#if __name__ == "__main__":
def votData():
    seq_name = "0039"
    json_path = os.path.join(THIS_DIR, f"{seq_name}/label.json")
    image_dir = os.path.join(THIS_DIR, f"{seq_name}/image")
    resume = os.path.join(THIS_DIR, "SiamX.pth")

    # 输出目录
    out_root = os.path.join(THIS_DIR, f"debug_output_{seq_name}_none")
    os.makedirs(out_root, exist_ok=True)
    os.makedirs(os.path.join(out_root, "local_rgb"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "local_mask"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "pano_mask"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "final"), exist_ok=True)

    # 加载标注
    with open(json_path, "r") as f:
        box_info = json.load(f)

    frame_names = sorted(box_info.keys())
    first_name = frame_names[0]
    bfov = box_info[first_name]["bfov"]
    bbox = box_info[first_name]["bbox"]

    # 读取首帧
    first_img_path = os.path.join(image_dir, first_name)
    first_img = cv2.imread(first_img_path)
    if first_img is None:
        raise FileNotFoundError(first_img_path)

    # 初始化 tracker
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tracker = _360Tracker(resume, device=device)

    # -------- Step1: 初始化 + 保存首帧中间结果 --------
    # local_rgb, local_mask, pano_mask = tracker.init_first_frame(first_img, bfov)
    x1, y1, x2, y2 = cxywh_to_xyxy(bbox["cx"], bbox["cy"], bbox["w"], bbox["h"], first_img.shape[1], first_img.shape[0])
    local_rgb, local_mask, pano_mask = tracker.init_first_frame_bbox(first_img, (x1, y1, x2, y2))
    cv2.imwrite(os.path.join(out_root, "local_rgb", first_name), local_rgb)
    cv2.imwrite(os.path.join(out_root, "local_mask", first_name), local_mask)
    cv2.imwrite(os.path.join(out_root, "pano_mask", first_name), pano_mask * 255)

    print("Saved init frame:", first_name)

    # ====== 创建 BFoV 输出文件 ======
    output_txt = os.path.join(out_root, f"{seq_name}.txt")
    f_out = open(output_txt, "w")

    # ====== 写入首帧 BFoV ======
    line = f"{bfov['clon']} {bfov['clat']} {bfov['fov_h']} {bfov['fov_v']} {bfov['rotation']}\n"
    f_out.write(line)

    # ====== 帧循环 ======
    for idx, name in enumerate(frame_names[1:]):
        img_path = os.path.join(image_dir, name)
        img = cv2.imread(img_path)
        if img is None:
            print("Skip:", img_path)
            continue

        local_rgb, local_mask, prd_full, bfov_obj = tracker.track_step(img, frame_idx=idx)
        bfov_dict = bfov_obj_to_dict(bfov_obj)
        # 保存中间图像
        cv2.imwrite(os.path.join(out_root, "local_rgb", name), local_rgb)
        cv2.imwrite(os.path.join(out_root, "local_mask", name), local_mask)
        cv2.imwrite(os.path.join(out_root, "pano_mask", name), prd_full)

        # ====== 写入当前帧的 BFoV ======
        line = f"{bfov_dict['clon']} {bfov_dict['clat']} {bfov_dict['fov_h']} {bfov_dict['fov_v']} {bfov_dict['rotation']}\n"
        f_out.write(line)

    # ====== 关闭文件 ======
    f_out.close()
    print("Saved BFoV txt:", output_txt)


if __name__ == "__main__":

    seq_name = "tmp"
    json_path = os.path.join(THIS_DIR, f"{seq_name}/bboxes.json")
    image_dir = os.path.join(THIS_DIR, f"{seq_name}/image")
    resume = os.path.join(THIS_DIR, "SiamX.pth")
    mask_path = os.path.join(THIS_DIR, f"{seq_name}/masks/000000.png")
    # 输出目录
    out_root = os.path.join(THIS_DIR, f"debug_output_{seq_name}_mid")
    os.makedirs(out_root, exist_ok=True)
    os.makedirs(os.path.join(out_root, "local_rgb"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "local_mask"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "pano_mask"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "final"), exist_ok=True)


    frame_names = sorted([
        f for f in os.listdir(image_dir)
        if f.endswith(".jpg") or f.endswith(".png")
    ])

    assert len(frame_names) > 0, "No images found"
    first_name = frame_names[0]


    # 读取首帧
    first_img_path = os.path.join(image_dir, first_name)
    first_img = cv2.imread(first_img_path)
    if first_img is None:
        raise FileNotFoundError(first_img_path)
    first_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    # 初始化 tracker
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tracker = _360Tracker(resume, device=device)

    # -------- Step1: 初始化 + 保存首帧中间结果 --------
    #local_rgb, local_mask, pano_mask = tracker.init_first_frame(first_img, bfov)
    #x1,y1,x2,y2 = cxywh_to_xyxy(bbox["cx"], bbox["cy"], bbox["w"], bbox["h"], first_img.shape[1], first_img.shape[0])
    #local_rgb, local_mask, pano_mask = tracker.init_first_frame_bbox(first_img, (x1,y1,x2,y2))
    local_rgb, local_mask, pano_mask = tracker.init_first_frame_mask(first_img, first_mask)
    cv2.imwrite(os.path.join(out_root, "local_rgb", first_name), local_rgb)
    cv2.imwrite(os.path.join(out_root, "local_mask", first_name), local_mask)
    cv2.imwrite(os.path.join(out_root, "pano_mask", first_name), pano_mask * 255)

    print("Saved init frame:", first_name)

    # ====== 创建 BFoV 输出文件 ======
    output_txt = os.path.join(out_root, f"{seq_name}.txt")
    f_out = open(output_txt, "w")
    # ====== 写入首帧 Bbox ======
    line =  "0\n"
    f_out.write(line)
    # ====== 帧循环 ======
    for idx, name in enumerate(frame_names[1:]):
        img_path = os.path.join(image_dir, name)
        img = cv2.imread(img_path)
        if img is None:
            print("Skip:", img_path)
            continue

        local_rgb, local_mask, prd_full, bfov_obj = tracker.track_step(img, frame_idx=idx)
        bfov_dict = bfov_obj_to_dict(bfov_obj)
        # 保存中间图像
        cv2.imwrite(os.path.join(out_root, "local_rgb", name), local_rgb)
        cv2.imwrite(os.path.join(out_root, "local_mask", name), local_mask)
        cv2.imwrite(os.path.join(out_root, "pano_mask", name), prd_full )

        # ====== 写入当前帧的 BFoV ======
        line = f"{bfov_dict['clon']} {bfov_dict['clat']} {bfov_dict['fov_h']} {bfov_dict['fov_v']} {bfov_dict['rotation']}\n"
        f_out.write(line)

    # ====== 关闭文件 ======
    f_out.close()
    print("Saved BFoV txt:", output_txt)
