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
from efficient_track_anything.build_efficienttam import (
    build_efficienttam_video_predictor,
    build_efficienttam
)

from efficient_track_anything.efficienttam_image_predictor import (
    EfficientTAMImagePredictor,
)
from KalmanTracker import  PanoKalmanTracker
import os
import matplotlib.pyplot as plt
from PIL import Image
from example_image import show_masks
from utils import Bfov
from GlobalReID import GlobalReID
#todo new Adapter
import torch.nn as nn  # 记得加这个


# =========================================================
# 【新增部分 1】定义 Adapter 类 (必须与训练代码一致)
# =========================================================
class AdapterBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim)
        )
        # 推理时其实不需要重新初始化为0，因为我们会加载权重，但保持一致是个好习惯

    def forward(self, x):
        # x: [HW, B, C] 或 [B, HW, C] 均可，Linear 只作用于最后一维
        return x + self.layer(x)


# =========================================================
# 【新增部分 2】定义注入包装器
# =========================================================
class MemoryAttentionWithAdapter(nn.Module):
    def __init__(self, original_module, adapter_module):
        super().__init__()
        self.original_module = original_module
        self.adapter_module = adapter_module

    def forward(self, *args, **kwargs):
        # 1. 执行原模型的 Attention
        x = self.original_module(*args, **kwargs)

        # 2. 【关键】将结果通过 Adapter 进行"矫正"
        # EfficientTAM 的 MemoryAttention 输出形状通常是 (HW, B, C)
        # Adapter 的 Linear 层是维度无关的，直接处理即可
        x_adapted = self.adapter_module(x)

        return x_adapted
checkpoint = "checkpoints/efficienttam_s_2.pt"
model_cfg = "configs/efficienttam/efficienttam_s_2.yaml"
device = "cuda" if torch.cuda.is_available() else "cpu"
efficienttam = build_efficienttam(model_cfg, checkpoint, device=device)



# 2. 修正 PromptEncoder 尺寸 (防止 32 vs 64 报错)
expected_size = (32, 32)
if efficienttam.sam_prompt_encoder.image_embedding_size != expected_size:
    print(f"Fixing PromptEncoder size to {expected_size}")
    efficienttam.sam_prompt_encoder.image_embedding_size = expected_size
    efficienttam.sam_prompt_encoder.input_image_size = (512, 512)

# ---------------------------------------------------------
# 3. 加载并挂载 Adapter (微调生效的关键！)
# ---------------------------------------------------------
ADAPTER_PATH = "checkpoints/adapter_epoch_3.pth"  # 替换为你训练好的路径

if os.path.exists(ADAPTER_PATH):
    print(f"Injecting Adapter from {ADAPTER_PATH}...")

    # a. 实例化 Adapter
    adapter = AdapterBlock(input_dim=256).to(device)  # input_dim=256 对应 small 模型

    # b. 加载权重
    adapter.load_state_dict(torch.load(ADAPTER_PATH, map_location=device))
    adapter.eval()  # 开启推理模式

    # c. 【偷梁换柱】将 Adapter 塞入模型
    # 我们用包装器替换掉原本的 memory_attention 模块
    efficienttam.memory_attention = MemoryAttentionWithAdapter(
        efficienttam.memory_attention,
        adapter
    )
    print("Adapter injected successfully!")
else:
    print(f"Warning: Adapter not found at {ADAPTER_PATH}, running baseline model.")

# ---------------------------------------------------------

# 4. 继续原来的流程
ImagePredictor = EfficientTAMImagePredictor(efficienttam)
#ImagePredictor = EfficientTAMImagePredictor(efficienttam)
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
# --- 辅助绘图函数 ---
def show_mask(mask, ax, obj_id=None, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        cmap = plt.get_cmap("tab10")
        cmap_idx = 0 if obj_id is None else obj_id
        color = np.array([*cmap(cmap_idx)[:3], 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)




def show_points(coords, labels, ax, marker_size=200):
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(
        pos_points[:, 0],
        pos_points[:, 1],
        color="green",
        marker="*",
        s=marker_size,
        edgecolor="white",
        linewidth=1.25,
    )
    ax.scatter(
        neg_points[:, 0],
        neg_points[:, 1],
        color="red",
        marker="*",
        s=marker_size,
        edgecolor="white",
        linewidth=1.25,
    )



class _360Tracker:
    def __init__(self, device="cuda",debug_mode=False,seq_name="0001",data_root="360votData"):
        self.device = device
        self.fw = None  # OmniFrameworkTorch
        self.sot = None  # base tracker
        self.gen = None  # sot propagate generator
        self.before_Bfov = None  # 上一张预测的 BFoV
        self.last_pano_mask = None  # 上一帧的全景 mask

        print("Loading sot")

        self.srPath = "SearchRegion"
        self.videoDir = os.path.join(data_root,seq_name,"image")
        print("----------",self.videoDir)
        self.markPath = os.path.join("benchmark","360VOT-bfov-results","Efftam_v1")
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
        checkpoint = "checkpoints/efficienttam_s_2.pt"
        model_cfg = "configs/efficienttam/efficienttam_s_2.yaml"
        predictor = build_efficienttam_video_predictor(model_cfg, checkpoint, device=device)
        self.sot = predictor
        self.kf = None # Kalman filter for BFoV smoothing
        self.reid = GlobalReID(device=device)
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

    def prepare_reid_from_local(self,local_rgb, local_mask, current_fov, context_factor=2.0):
        """
        输入:
            local_rgb:    局部搜索区的 RGB 图像 (numpy uint8, HxWx3)
            local_mask:   局部搜索区的 Mask (numpy uint8, HxW, 0/1 或 0/255)
            current_fov:  当前这张 local_rgb 对应的视场角 (例如 90度)
            context_factor: 扩充系数 (例如 2.0 表示截取 Mask 长宽的 2倍)

        输出:
            reid_template: 用于 ReID 初始化的图像 (带背景)
            target_fov:    这个模板图对应的视场角 (用于后续全局搜索)
        """
        H, W = local_rgb.shape[:2]

        # 1. 获取 Mask 的包围盒 (Bbox)
        ys, xs = np.where(local_mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            # 异常处理：Mask 是空的，直接返回中心裁剪或整图
            print("Warning: Mask is empty, using center crop.")
            cx, cy = W // 2, H // 2
            w, h = W // 2, H // 2  # 默认切一半
        else:
            x1, x2 = xs.min(), xs.max()
            y1, y2 = ys.min(), ys.max()
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            w, h = x2 - x1, y2 - y1

        # 2. 计算“上下文裁剪框”的大小 (Context Crop Size)
        # 取长宽的最大值，乘以扩充系数
        # 比如物体宽 100px，系数 2.0，我们就切 200px 的正方形，这样保留了周围环境
        crop_size = int(max(w, h) * context_factor)

        # 限制裁剪框不能超过原图大小
        crop_size = min(crop_size, min(H, W))

        # 3. 计算裁剪坐标 (保持以物体为中心)
        x1_new = cx - crop_size // 2
        y1_new = cy - crop_size // 2
        x2_new = x1_new + crop_size
        y2_new = y1_new + crop_size

        # 4. 边界处理 (防止越界)
        # 如果越界，这就平移框，尽量不改变框的大小 (为了保持 FOV 估算准确)
        if x1_new < 0:
            x2_new -= x1_new;
            x1_new = 0
        if y1_new < 0:
            y2_new -= y1_new;
            y1_new = 0
        if x2_new > W:
            x1_new -= (x2_new - W);
            x2_new = W
        if y2_new > H:
            y1_new -= (y2_new - H);
            y2_new = H

        # 双重保险：如果平移后还是越界（原图太小），强制截断
        x1_new = max(0, x1_new);
        y1_new = max(0, y1_new)
        x2_new = min(W, x2_new);
        y2_new = min(H, y2_new)

        # 5. 执行裁剪 (Get the Patch)
        reid_template = local_rgb[y1_new:y2_new, x1_new:x2_new]

        # 6. 关键步骤：计算这个 Patch 对应的 FOV
        # 公式：(裁剪像素 / 总像素) * 总FOV
        # 假设当前局部图是正方形且 FOV 是水平垂直一致的
        actual_crop_w = x2_new - x1_new
        target_fov = (actual_crop_w / W) * current_fov

        # 限制一下最小 FOV，防止太小了之后全局搜索搜不到
        target_fov = max(target_fov, 15.0)

        return reid_template, target_fov

    def init_first_frame_bbox(self, rgb, bbox,bfov=None):
        """
        用全景 mask 初始化（需 bfov 推断）。
        mask_np: numpy uint8, (H,W), 0/255
        """

        H, W = rgb.shape[:2]
        self.ori_H, self.ori_W = H, W
        self._ensure_fw(H, W)

        # 假设 H, W 已定义，bbox 为 [x1, y1, x2, y2]
        pano_mask_np = torch.zeros((H, W), dtype=torch.uint8, device=device)
        x1, y1, x2, y2 = bbox.astype(int)

        # 限制 Y 轴（纬度）不越界，全景图上下是不连通的
        y_start = max(0, y1)
        y_end = min(H, y2)

        # X 轴（经度）循环逻辑
        # 通过 range 遍历，配合取模运算实现环绕填充
        for x in range(x1, x2):
            wrapped_x = x % W  # 例如: -10 % 3840 = 3830
            pano_mask_np[y_start:y_end, wrapped_x] = 1

        rgb_sr, msk_sr = self.fw.obtain_search_region(rgb, pano_mask_np,gt_bfov=bfov)

        self.kf = PanoKalmanTracker(bfov, process_noise=0.1, measurement_noise=10.0)
        # rgb_sr: torch tensor, (3,H,W) 或 (H,W,3) 取决于实现
        if rgb_sr.dim() == 3 and rgb_sr.shape[0] == 3:
            rgb_sr_np = rgb_sr.permute(1, 2, 0).cpu().numpy()
        else:
            rgb_sr_np = rgb_sr.cpu().numpy()

        # 显式检查并转换颜色空间，防止调试干扰
        debug_bgr = cv2.cvtColor(rgb_sr_np, cv2.COLOR_RGB2BGR)

        # 在保存前打印维度信息，确认是否发生了意外的轴交换
        print(f"Debug Shape: {debug_bgr.shape}")

        # 强制保存原始截取结果
        savePath = os.path.join(self.srPath, "init_check.jpg")
        cv2.imwrite(savePath, debug_bgr)

        # 传入当前的 FOV (假设水平垂直一致，或者取水平)
        current_local_fov = bfov.fov_h

        # 1. 获得模板 和 计算出的最佳搜索 FOV
        reid_img, best_fov = self.prepare_reid_from_local(
            local_rgb=rgb_sr_np,
            local_mask=msk_sr.cpu().numpy(),
            current_fov=current_local_fov,
            context_factor=2.0  # 2.0 倍上下文
        )
        self.reid.init_target(reid_img)
        if self.debug_mode:
            cv2.imwrite("debug_candidates/target_template_local_crop.jpg", reid_img)
        # 还原到 0~255
        rgb_sr_np = (rgb_sr_np * 255.0).clip(0, 255).astype(np.uint8)

        savePath = os.path.join(self.srPath, "000000.jpg")
        cv2.imwrite(savePath, rgb_sr_np)
        # msk_sr: 0/1，转 numpy
        msk_sr_np = msk_sr.cpu().numpy().astype(np.uint8)  # 0/1

        inference_state = self.sot.init_state_flow(video_path=self.videoDir,sr_path=self.srPath)
        # 从局部 mask 计算中心点点击
        ys, xs = np.where(msk_sr_np > 0)
        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        box = torch.tensor([x1, y1, x2, y2], dtype=torch.float32)
        _, out_obj_ids, out_mask_logits = self.sot.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=0,  # 帧索引
            obj_id=1,  # 逻辑 id
            box= box
        )
        # 5. 显示第一帧的分割结果确认
        # if self.debug_mode:
        #     plt.figure(figsize=(9, 6))
        #
        #     # 关键步骤：转换色彩通道顺序
        #     rgb_vis = cv2.cvtColor(rgb_sr_np, cv2.COLOR_BGR2RGB)
        #
        #     plt.imshow(rgb_vis)  # 使用转换后的图像
        #     for i, out_obj_id in enumerate(out_obj_ids):
        #         show_mask((out_mask_logits[i] > 0.0).cpu().numpy(), plt.gca(), obj_id=out_obj_id)
        #
        #     plt.savefig("first_frame_debug.png")
        #     plt.close()
            #plt.show()
        self.gen = self.sot.propagate_in_video(inference_state)
        next(self.gen)  # 跳过第一帧输出
        if bfov is not None:
            with open(os.path.join(self.markPath, f"{self.seq_name}.txt"), "w") as f:
                f.write(
                    f"{bfov.clon:.18e} "
                    f"{bfov.clat:.18e} "
                    f"{bfov.fov_h:.18e} "
                    f"{bfov.fov_v:.18e} "
                    f"{bfov.rotation:.18e}\n"
                )

    def _handle_lost_frame(self, frame_idx, rgb):
        """
        丢失时的处理：
        1. 使用 Kalman 预测当前位置
        2. 将预测位置写入结果文件
        3. (关键) 生成预测位置的 Mask 并保存图片，保证视觉输出不中断
        """
        # 1. Kalman 预测
        (prd_clon, prd_clat, prd_fov_h, prd_fov_v) = self.kf.predict()

        # 构造预测的 BFoV 对象
        bfov = Bfov(
            lon=prd_clon,
            lat=prd_clat,
            fov_h=prd_fov_h,
            fov_v=prd_fov_v,
            rotation=0.0
        )

        # 2. 写入 txt 结果 (保证数据不断)
        self._save_result(bfov)

        # 3. 视觉输出 (保证图片不断)
        # 尽管没有 SOT 的精细 mask，我们用预测的 BFoV 生成一个矩形 mask
        H, W = rgb.shape[:2]
        pred_mask = bfov_obj_to_mask_simple(bfov, H, W)

        # 更新 last_pano_mask，这样下一帧 Search Region 就会切这里
        self.last_pano_mask = pred_mask
        self.before_Bfov = bfov

        # 保存 Debug 图片
        if self.debug_mode:
            file_name = f"{frame_idx:06d}.jpg"
            print(f"[Frame {frame_idx}] Lost! Visualizing prediction...")

            # 保存全景 Mask
            full_path = os.path.join("panoMask", file_name)
            cv2.imwrite(full_path, pred_mask * 255)  # 0/1 -> 0/255

            # 保存叠加图 (红色预测框)
            panoWithMaskPath = os.path.join("PanoWithMask", file_name)
            rgbCombineWithMask(rgb, pred_mask * 255, panoWithMaskPath)

    def _save_result(self, bfov):
        with open(os.path.join(self.markPath, f"{self.seq_name}.txt"), "a") as f:
            f.write(f"{bfov.clon:.18e} {bfov.clat:.18e} {bfov.fov_h:.18e} {bfov.fov_v:.18e} {bfov.rotation:.18e}\n")

    def _generate_global_candidates(self, full_rgb, H, W):
        """
        升级版：在全景图上生成多纬度、多经度的候选视口
        """
        candidates = []
        candidate_bfovs = []

        # --- 策略调整 ---
        # 1. 经度步长 45度 (8个方向)
        lon_step = 45
        # 2. 纬度包含 [-45, 0, 45] (覆盖仰视、平视、俯视)
        # 注意：不要搜 +/-90 (极点)，因为那里畸变极大且通常无目标
        lats = [-30, 0, 30]

        for lat in lats:
            for lon in range(-180, 180, lon_step):
                # 构造 BFoV
                # 这里稍微减小一点 FOV (90 -> 75)，让物体在画面中占比大一点，
                # 有助于提高 ReID 的特征匹配分数
                temp_bfov = Bfov(
                    lon=float(lon),
                    lat=float(lat),
                    fov_h=75.0,
                    fov_v=75.0,
                    rotation=0.0
                )

                # 生成临时 mask (全屏即可，fw只用它来定位)
                temp_mask_dummy = torch.zeros((H, W), dtype=torch.uint8, device=self.device)

                # 强制指定 bfov 获取切片
                rgb_sr, _ = self.fw.obtain_search_region(full_rgb, temp_mask_dummy, gt_bfov=temp_bfov)

                # 转 numpy
                if rgb_sr.dim() == 3 and rgb_sr.shape[0] == 3:
                    rgb_sr_np = rgb_sr.permute(1, 2, 0).cpu().numpy()
                else:
                    rgb_sr_np = rgb_sr.cpu().numpy()
                rgb_sr_np = (rgb_sr_np * 255.0).clip(0, 255).astype(np.uint8)

                candidates.append(rgb_sr_np)
                candidate_bfovs.append(temp_bfov)

        return candidates, candidate_bfovs
    def track_step_global_reid(self, rgb, frame_idx=None):
        H, W = rgb.shape[:2]
        file_name = f"{frame_idx:06d}.jpg"

        # ===========================
        # 模式一：丢失搜索模式 (Global Search)
        # ===========================
        if self.is_lost:
            # 1. 生成全局候选
            cand_imgs, cand_bfovs = self._generate_global_candidates(rgb, H, W)

            # 2. ReID 比对 (获取最佳结果用于逻辑判断)
            best_idx, max_score = self.reid.search_best_candidate(cand_imgs)

            # ========================================================
            # --- DEBUG 修改开始: 保存所有候选图 + 每一张的详细分数 ---
            # ========================================================
            if self.debug_mode:
                # 创建一个子文件夹专门放这一帧的候选图，防止几千张图混在一起
                frame_debug_dir = os.path.join("debug_candidates", f"frame_{frame_idx:06d}")
                if not os.path.exists(frame_debug_dir):
                    os.makedirs(frame_debug_dir)

                # 保存“目标模板”以便对比 (可选，如果能访问到 self.reid.target_feature 对应的原图最好，
                # 但这里我们只看候选图)

                print(f"--- [Debug] Saving all candidates for Frame {frame_idx} ---")

                for i, img in enumerate(cand_imgs):
                    # 重新计算一下分数，为了写在文件名上 (虽然有一点计算开销，但调试时值得)
                    feat = self.reid.extract_feature(img)
                    score = torch.mm(self.reid.target_feature, feat.t()).item()

                    # 标记哪个是算法选出来的最佳
                    tag = "_BEST" if i == best_idx else ""

                    # 文件名格式: cand_索引_分数.jpg
                    # 例如: cand_05_score_0.752_BEST.jpg
                    save_path = os.path.join(frame_debug_dir, f"cand_{i:02d}_score_{score:.3f}{tag}.jpg")
                    cv2.imwrite(save_path, img)

                print(f"Saved {len(cand_imgs)} images to {frame_debug_dir}")
            # ========================================================
            # ---------------------------------------

            if score > self.reid.similarity_threshold:
                print(f"[Frame {frame_idx}] TARGET RECOVERED! Score: {score:.3f}")

                # --- 找回成功 ---
                self.is_lost = False
                found_bfov = cand_bfovs[best_idx]

                # 重置 Kalman
                self.kf.state = np.array([found_bfov.clon, found_bfov.clat, 0, 0]).reshape(4, 1)

                # 记录结果
                self._save_result(found_bfov)

                # 生成 Mask 用于显示和下一帧
                recovered_mask = bfov_obj_to_mask_simple(found_bfov, H, W)
                self.last_pano_mask = recovered_mask
                self.before_Bfov = found_bfov

                # 立即保存这一帧的找回结果
                if self.debug_mode:
                    cv2.imwrite(os.path.join("panoMask", file_name), recovered_mask * 255)
                    rgbCombineWithMask(rgb, recovered_mask * 255, os.path.join("PanoWithMask", file_name))

                return  # 这一帧处理结束

            else:
                # --- 依然丢失 ---
                print(f"[Frame {frame_idx}] Still lost. Max score: {score:.3f}")
                # 调用处理函数，写入预测坐标并保存预测图
                self._handle_lost_frame(frame_idx, rgb)
                return

        # ===========================
        # 模式二：正常跟踪模式 (Local Tracking)
        # ===========================

        # 1. 获取 Search Region
        # 注意：如果上一帧是 Kalman 预测生成的 mask，这里就在预测位置切图
        rgb_sr, _ = self.fw.obtain_search_region(rgb, self.last_pano_mask)

        # 转 numpy 用于保存和 ReID 更新
        if rgb_sr.dim() == 3 and rgb_sr.shape[0] == 3:
            rgb_sr_np = rgb_sr.permute(1, 2, 0).cpu().numpy()
        else:
            rgb_sr_np = rgb_sr.cpu().numpy()
        rgb_sr_np = (rgb_sr_np * 255.0).clip(0, 255).astype(np.uint8)

        if self.debug_mode:
            cv2.imwrite(os.path.join(self.srPath, file_name), rgb_sr_np)

        # 2. SOT 推理
        out_frame_idx, out_obj_ids, out_mask_logits = next(self.gen)

        mask_bool = (out_mask_logits[0] > 0.0).cpu().numpy()
        if mask_bool.ndim == 3: mask_bool = mask_bool[0]
        mask_255 = (mask_bool).astype(np.uint8) * 255

        # 3. 丢失检测 (Check 1: Mask 面积)
        mask_area = np.sum(mask_bool)
        if mask_area < 50:
            print(f"[Frame {frame_idx}] Target lost (mask too small). Switch to Global Search.")
            self.is_lost = True
            self._handle_lost_frame(frame_idx, rgb)  # 记录预测值
            return

        # 4. 回投全景
        prd_full_np, valid = self.fw.reproject_search_region(mask_255)

        # 5. 丢失检测 (Check 2: 投影无效)
        if not valid or self.fw.cur_prd_bfov is None:
            print(f"[Frame {frame_idx}] Target lost (reprojection invalid). Switch to Global Search.")
            self.is_lost = True
            self._handle_lost_frame(frame_idx, rgb)
            return

        # ===========================
        # 跟踪成功处理
        # ===========================
        bfov = self.fw.cur_prd_bfov
        self.before_Bfov = bfov
        self.last_pano_mask = None
        self.kf.update(bfov)
        self._save_result(bfov)

        # 可选：在线更新 ReID 特征 (每隔N帧更新一次，适应外观变化)
        # if frame_idx % 30 == 0:
        #     # 从 rgb_sr_np 中根据 mask_255 扣出物体更新 self.reid.target_feature
        #     pass

        # 6. 保存可视化结果
        if self.debug_mode:
            # 保存 Search Region Mask
            cv2.imwrite(os.path.join("preMask", file_name), mask_255)
            # 保存全景 Mask
            cv2.imwrite(os.path.join("panoMask", file_name), prd_full_np)
            # 保存叠加图
            rgbCombineWithMask(rgb, prd_full_np, os.path.join("PanoWithMask", file_name))
            rgbCombineWithMask(rgb_sr_np, mask_255, os.path.join("SearchRegionWithMask", file_name))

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
        out_frame_idx, out_obj_ids, out_mask_logits = next(self.gen)
        for i, out_obj_id in enumerate(out_obj_ids):
            # --- 核心转换逻辑 ---
            # 1. 将 Logits 转为布尔 Mask (B, 1, H, W) -> (H, W)
            print("Processing frame {}, object {}".format(out_frame_idx, out_obj_id))
            mask_bool = (out_mask_logits[i] > 0.0).cpu().numpy()
            if mask_bool.ndim == 3:
                mask_bool = mask_bool[0]

            # 2. 转换为 0/255 的 numpy uint8 格式
            mask_255 = (mask_bool).astype(np.uint8) * 255


            if self.debug_mode:
                mask_path = os.path.join("preMask", file_name)

                # 保存单通道 Mask
                cv2.imwrite(mask_path, mask_255)
                print("Saved preMask to:", mask_path)

        #todo 强制等待 GPU 搞定这一帧，防止“贪多嚼不烂”
        torch.cuda.synchronize()
        # === ⭐ 回投至全景 ===
        prd_full_np, valid = self.fw.reproject_search_region(mask_255)
        #save
        bfov=self.fw.cur_prd_bfov

        if bfov is not None:
            # 1. 正常情况：使用观测值更新卡尔曼滤波器
            # 这样滤波器能学习到当前的速度（v_lon, v_lat）
            self.before_Bfov = bfov  # 依然保存一份副本备用
            self.last_pano_mask = None
            self.kf.update(bfov)
        else:
            # 2. 丢失情况 (bfov is None)
            #print(f"Tracking Lost! Frame: {frame_idx}. Using Kalman Predict...")
            (prd_clon, prd_clat, prd_fov_h, prd_fov_v) = self.kf.predict()

            bfov = Bfov(
                lon=prd_clon,
                lat=prd_clat,
                fov_h=prd_fov_h,
                fov_v=prd_fov_v,
                rotation=0.0,  # 旋转角度无法通过 KF 预测，设为 0
            )
            #self.last_pano_mask = bfov_obj_to_mask_simple(bfov, self.ori_H, self.ori_W)
        if bfov is None:
            raise ValueError("Both current and previous BFoV are None!")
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



def votDataBox(seq_name="0001",data_root="360votData",debug_mode=False):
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
    tracker.init_first_frame_bbox(first_img,bbox=bbox,bfov=bfov_obj)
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
    data_root = "my_data/360vot"
    # 过滤掉非文件夹文件，确保只处理序列目录
    seq_list = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
    seq_list.sort()

    # 使用 tqdm 包裹序列列表
    # desc: 进度条左侧的描述文字
    pbar = tqdm(seq_list, desc="Total Progress")
    #seq_name = "0002"
    #votDataBox(seq_name=seq_name,data_root=data_root,debug_mode=False)
    seq_name = "0001"
    votDataBox(seq_name=seq_name,data_root=data_root,debug_mode=True)
    val_lon = -7.360094938875795378e+01  # -73.60
    val_lat = -1.295426337534165473e+00  # -1.29
    val_fov_h = 1.000000000000000056e-01  # 0.10 (⚠️ 注意这个非常小)
    val_fov_v = 8.344454878774826279e-01  # 0.83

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
    #     result_path = os.path.join("benchmark","360VOT-bfov-results","Efftam_v1",f"{seq_name}.txt")
    #     if os.path.exists(result_path):
    #         tqdm.write(f"Skip existing result for sequence: {seq_name}")
    #         continue
    #     votDataBox(seq_name=seq_name, data_root=data_root,debug_mode=False)
