# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from https://github.com/facebookresearch/sam2/blob/main/notebooks/video_predictor_example.ipynb

import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from efficient_track_anything.build_efficienttam import (
    build_efficienttam_video_predictor,
)
from PIL import Image
import cv2
# 设置随机种子
np.random.seed(5)

# 视频路径配置
video_dir = os.path.join("360votData","0008","image")  # 这里填写你的视频帧目录
#video_dir = os.path.join("SearchRegion")
# 扫描该目录下的所有 JPEG 帧
frame_names = [
    p
    for p in os.listdir(video_dir)
    if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]
]
frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

# 设备配置
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Device: {device}")

if device.type == "cuda":
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

# 构建模型
checkpoint = "checkpoints/efficienttam_s_2.pt"
model_cfg = "configs/efficienttam/efficienttam_s_2.yaml"
predictor = build_efficienttam_video_predictor(model_cfg, checkpoint, device=device)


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


#inference_state = predictor.init_state(video_path=video_dir)
inference_state = predictor.init_state(video_path=video_dir)
prompts = {}

# ==========================================
# 交互式选择部分
# ==========================================

ann_frame_idx = 0
ann_obj_id = 1  # 我们的目标ID

# 1. 打开第一帧图片
image_path = os.path.join(video_dir, frame_names[ann_frame_idx])
first_frame_image = Image.open(image_path)

plt.figure(figsize=(9, 6))
plt.imshow(first_frame_image)
plt.title("Click on the object to track")
print("正在等待用户输入... 请在弹出的图片窗口中点击一个点。")

# 2. 使用 ginput 获取点击坐标
# n=1 表示获取1个点, timeout=-1 表示无限等待直到点击

clicked_points = plt.ginput(n=1, timeout=-1)
plt.close()  # 点击后关闭窗口

if not clicked_points:
    print("未检测到点击，程序结束。")
    exit()

# 3. 处理坐标
selected_x, selected_y = clicked_points[0]
print(f"捕获坐标: x={selected_x:.2f}, y={selected_y:.2f}")

points = np.array([[selected_x, selected_y]], dtype=np.float32)
labels = np.array([1], np.int32)  # 1 代表正向点击 (Positive click)

prompts[ann_obj_id] = points, labels

# 4. 将点输入模型
_, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
    inference_state=inference_state,
    frame_idx=ann_frame_idx,#帧索引
    obj_id=ann_obj_id,#逻辑 id
    points=points,
    labels=labels,
)

"""
import json
json_path = "./360votData/0001/label.json"
with open(json_path, "r") as f:
    anno = json.load(f)
img_name = "000000.jpg"
bbox_info = anno[img_name]["bbox"]
cx = bbox_info["cx"]
cy = bbox_info["cy"]
w  = bbox_info["w"]
h  = bbox_info["h"]

x1 = cx - w / 2.0
y1 = cy - h / 2.0
x2 = cx + w / 2.0
y2 = cy + h / 2.0

box = torch.tensor([x1, y1, x2, y2], dtype=torch.float32)
_, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
    inference_state=inference_state,
    frame_idx=ann_frame_idx,#帧索引
    obj_id=ann_obj_id,#逻辑 id
    box=box,
    clear_old_points=True,  # 必须为 True（box 作为初始 prompt）
)
"""
# --- 新增：保存为 255/0 的 Mask ---
# 创建保存目录
mask_save_dir = "initial_masks"
os.makedirs(mask_save_dir, exist_ok=True)

# 遍历输出的对象结果
for i, out_obj_id in enumerate(out_obj_ids):
    # a. 获取当前对象的 mask (从 logits 转为布尔矩阵)
    # out_mask_logits[i] 形状通常是 [1, H, W]
    mask_bool = (out_mask_logits[i] > 0.0).cpu().numpy()

    if mask_bool.ndim == 3:
        mask_bool = mask_bool[0]  # 取出 H, W 维度

    # b. 转换为 0/255 uint8 格式
    mask_255 = (mask_bool).astype(np.uint8) * 255

    # c. 构造保存路径 (包含帧号和对象ID)
    mask_path = os.path.join(mask_save_dir, f"mask_frame_{ann_frame_idx:06d}_obj_{out_obj_id}.png")

    # d. 使用 cv2 保存 (保存为单通道无损 png)
    cv2.imwrite(mask_path, mask_255)
    print(f"第一帧初始化 Mask 已保存至: {mask_path}")

# 5. 显示第一帧的分割结果确认
plt.figure(figsize=(9, 6))
plt.title(f"Initial Mask - Frame {ann_frame_idx}")
plt.imshow(first_frame_image)

for i, out_obj_id in enumerate(out_obj_ids):
    show_mask((out_mask_logits[i] > 0.0).cpu().numpy(), plt.gca(), obj_id=out_obj_id)
plt.show()  # 显示确认窗口，需手动关闭以继续

# ==========================================
# 视频传播与保存结果
# ==========================================

print("正在进行视频跟踪传播...")

# 运行视频传播
video_segments = {}

gen = predictor.propagate_in_video(inference_state)
for i in range(0, len(frame_names)):
    out_frame_idx, out_obj_ids, out_mask_logits = next(gen)
    video_segments[out_frame_idx] = {
        out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
        for i, out_obj_id in enumerate(out_obj_ids)
    }


print("所有 Mask 保存完成！")
"""
"""
import cv2
import numpy as np
import os
# 创建保存文件夹
output_dir = "videoResult"
os.makedirs(output_dir, exist_ok=True)


def apply_mask_opencv(image, mask, color, alpha=0.5):
    
    # 创建一个颜色层
    mask_visual = np.zeros_like(image, dtype=np.uint8)
    mask_visual[mask] = color

    # 找到掩码的轮廓（可选，增加轮廓线会让视觉效果更好）
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, 2)  # 画出宽度为2的边界线

    # 将颜色层按透明度叠加到原图
    # 公式：result = image * (1 - alpha) + mask_visual * alpha
    out = cv2.addWeighted(image, 1.0, mask_visual, alpha, 0)
    return out


# 预定义一些颜色 (BGR 格式)
COLORS = [
    (255, 0, 0),  # 蓝色
    (0, 255, 0),  # 绿色
    (0, 0, 255),  # 红色
    (0, 255, 255),  # 黄色
    (255, 0, 255),  # 紫色
]

vis_frame_stride = 1

print("开始直接合成图像...")

for out_frame_idx in range(0, len(frame_names), vis_frame_stride):
    # 1. 读取原图 (OpenCV 默认读取为 BGR)
    frame_path = os.path.join(video_dir, frame_names[out_frame_idx])
    frame = cv2.imread(frame_path)

    if frame is None:
        continue

    # 2. 检查是否有掩码并叠加
    if out_frame_idx in video_segments:
        for i, (obj_id, out_mask) in enumerate(video_segments[out_frame_idx].items()):
            # 处理 mask 维度，确保它是 (H, W)
            if out_mask.ndim == 3:
                out_mask = out_mask[0]

            # 选择颜色
            color = COLORS[obj_id % len(COLORS)]

            # 执行合成
            frame = apply_mask_opencv(frame, out_mask, color)

    # 3. 直接保存
    output_filename = os.path.join(output_dir, f"{out_frame_idx:06d}.jpg")
    cv2.imwrite(output_filename, frame)
    print(f"已保存: {output_filename}")

print("完成！")
