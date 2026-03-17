import os
import cv2
import json
import numpy as np
import sys
this_dir = os.path.dirname(__file__)
sys.path.append(os.path.join(this_dir, ".."))
sys.path.append(os.path.join(this_dir, "..", "lib"))
from lib.utils import Bfov
from lib.omni import OmniImage


def load_bfov_from_dict(d):
    """将 dict 转为 Bfov 对象"""
    return Bfov(
        lon=d["clon"],
        lat=d["clat"],
        fov_h=d["fov_h"],
        fov_v=d["fov_v"],
        rotation=d["rotation"]
    )


def load_txt_bfov_line(line):
    """
    一行 txt 转五个值:
    clon, clat, fov_h, fov_v, rotation
    """
    vals = [float(x) for x in line.strip().split()]
    if len(vals) != 5:
        return None
    if vals == [0, 0, 0, 0, 0]:
        return None  # 无效，不画
    return Bfov(
        lon=vals[0],
        lat=vals[1],
        fov_h=vals[2],
        fov_v=vals[3],
        rotation=vals[4]
    )


def load_bfov_from_dict(d):
    return Bfov(
        lon=d["clon"],
        lat=d["clat"],
        fov_h=d["fov_h"],
        fov_v=d["fov_v"],
        rotation=d["rotation"]
    )


def load_bfov_from_txt_line(line):
    vals = [float(x) for x in line.strip().split()]
    if len(vals) != 5:
        return None
    if vals == [0, 0, 0, 0, 0]:
        return None
    return Bfov(
        lon=vals[0],
        lat=vals[1],
        fov_h=vals[2],
        fov_v=vals[3],
        rotation=vals[4]
    )


def read_txt_file(txt_path):
    """读取整个 txt 文件 → list of bfov 或 None"""
    if not os.path.exists(txt_path):
        return []
    bfovs = []
    with open(txt_path, "r") as f:
        for line in f:
            bfovs.append(load_bfov_from_txt_line(line))
    return bfovs


import os
import cv2
import json
import argparse
import sys

# 假设 OmniImage 和其他辅助函数已经在上面定义或引入
# from your_module import OmniImage, read_txt_file, load_bfov_from_dict

if __name__ == "__main__":
    # --------------------------------------------
    # 1. 命令行参数设置
    # --------------------------------------------
    parser = argparse.ArgumentParser(description="Visualize 360VOT Results")
    parser.add_argument("--seq", type=int, default=6, help="Sequence ID (1-120)")
    parser.add_argument("--tracker1", type=str, default="Efftam_v1", help="Name of the first tracker")
    parser.add_argument("--tracker2", type=str, default="AiATrack-360-bfov",
                        help="Name of the second tracker (optional)")
    args = parser.parse_args()

    # --------------------------------------------
    # 2. 路径配置 (根据您提供的参考路径修改)
    # --------------------------------------------
    this_dir = os.path.dirname(os.path.abspath(__file__))

    # 数据集根目录: sot/EfficientTAM/my_data/360vot/
    # 假设脚本在 sot/EfficientTAM/scripts/ 下，或者是项目根目录
    # 这里使用相对路径回退，请根据实际脚本位置微调 "../" 的数量
    project_root = os.path.join(this_dir, "..")

    data_root = os.path.join(project_root, "sot", "EfficientTAM", "my_data", "360vot")
    result_root = os.path.join(project_root, "sot", "EfficientTAM", "benchmark", "360VOT-bfov-results")

    # 检查路径是否存在
    if not os.path.exists(data_root):
        print(f"[Error] Data root not found: {data_root}")
        sys.exit(1)

    # --------------------------------------------
    # 3. 获取序列文件夹名称 (1 -> 0001 或 1 -> biking)
    # --------------------------------------------
    # 获取所有序列文件夹并排序，确保 1-120 的顺序正确
    seq_list = sorted([d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))])

    if args.seq < 1 or args.seq > len(seq_list):
        print(f"[Error] Index {args.seq} out of range (1-{len(seq_list)})")
        sys.exit(1)

    seq_name = seq_list[args.seq - 1]  # 列表索引从0开始
    print(f"[-] Visualizing Sequence {args.seq}: {seq_name}")

    # 构建具体路径
    seq_dir = os.path.join(data_root, seq_name)
    image_dir = os.path.join(seq_dir, "image")
    label_path = os.path.join(seq_dir, "label.json")

    # 构建结果路径 (Result Root + Tracker Name + Seq Name.txt)
    # 注意：结果文件名通常是序列名.txt
    pred_a_path = os.path.join(result_root, args.tracker1, f"{seq_name}.txt")
    pred_b_path = os.path.join(result_root, args.tracker2, f"{seq_name}.txt")

    # --------------------------------------------
    # 4. 加载数据
    # --------------------------------------------
    print(f"Loading GT from: {label_path}")
    if not os.path.exists(label_path):
        print("Label file not found!")
        sys.exit(1)

    with open(label_path, "r") as f:
        label_data = json.load(f)

    # 读取预测结果 A
    pred_a = None
    if os.path.exists(pred_a_path):
        print(f"Loading {args.tracker1} from: {pred_a_path}")
        pred_a = read_txt_file(pred_a_path)
    else:
        print(f"[Warning] {args.tracker1} result not found at {pred_a_path}")

    # 读取预测结果 B
    pred_b = None
    if os.path.exists(pred_b_path):
        print(f"Loading {args.tracker2} from: {pred_b_path}")
        pred_b = read_txt_file(pred_b_path)
    else:
        print(f"[Warning] {args.tracker2} result not found at {pred_b_path}")

    # --------------------------------------------
    # 5. 遍历并绘图
    # --------------------------------------------
    img_list = sorted([x for x in os.listdir(image_dir) if x.endswith(".jpg")])

    # 颜色定义 (BGR)
    colors = {
        "GT": (0, 255, 0),  # 绿色
        "Tracker1": (0, 0, 255),  # 红色 (Xmem)
        "Tracker2": (255, 0, 0),  # 蓝色 (AiATrack)
    }

    # 创建保存目录
    out_dir = os.path.join(this_dir, "vis_comparison", seq_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Saving results to: {out_dir}")

    for img_name in img_list:
        img_idx_str = img_name.split(".")[0]
        img_idx = int(img_idx_str)

        # 如果需要跳过第0帧(通常是初始帧只有GT)
        # if img_idx == 0: continue

        img_path = os.path.join(image_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        omni = OmniImage(img_h=img.shape[0], img_w=img.shape[1])

        # --- 绘制 GT ---
        if img_name in label_data:
            frame_data = label_data[img_name]
            # 根据你的数据结构，可能是 'rbfov' 或 'bfov'
            if "rbfov" in frame_data:
                rbfov_gt = load_bfov_from_dict(frame_data["rbfov"])
                # 简单的过滤非法 GT
                if rbfov_gt.fov_h > 0:
                    img = omni.plot_bfov(img, rbfov_gt, color=colors["GT"])

        # --- 绘制 Tracker 1 (例如 Xmem) ---
        if pred_a and img_idx < len(pred_a) and pred_a[img_idx] is not None:
            img = omni.plot_bfov(img, pred_a[img_idx], color=colors["Tracker1"])
            # 添加文字标签
            cv2.putText(img, args.tracker1, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, colors["Tracker1"], 2)

        # --- 绘制 Tracker 2 (例如 AiATrack) ---
        if pred_b and img_idx < len(pred_b) and pred_b[img_idx] is not None:
            img = omni.plot_bfov(img, pred_b[img_idx], color=colors["Tracker2"])
            cv2.putText(img, args.tracker2, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, colors["Tracker2"], 2)

        # --- 保存 ---
        out_path = os.path.join(out_dir, img_name)
        cv2.imwrite(out_path, img)

    print(f"Done. Check results in {out_dir}")

