import os
import shutil
from pathlib import Path


def copy_labels_with_structure(a, b, src_root, dst_root):
    """
    在 Ubuntu 环境下复制 label.json 并保留子文件夹结构
    """
    src_base = Path(src_root)
    dst_base = Path(dst_root)

    print(f"开始复制任务: 从编号 {a} 到 {b}")

    for i in range(a, b + 1):
        # 格式化为 4 位数字文件夹名
        folder_name = f"{i:04d}"

        # 定义路径
        source_folder = src_base / folder_name
        source_file = source_folder / "label.json"
        target_folder = dst_base / folder_name

        # 检查源文件是否存在
        if source_file.exists():
            # 创建目标目录
            target_folder.mkdir(parents=True, exist_ok=True)

            try:
                # 将 move 改为 copy2
                shutil.copy2(str(source_file), str(target_folder / "label.json"))
                print(f"[成功] 已复制: {folder_name}/label.json")
            except Exception as e:
                print(f"[错误] 复制 {folder_name} 时出错: {e}")
        else:
            if not source_folder.exists():
                print(f"[跳过] 源文件夹不存在: {folder_name}")
            else:
                print(f"[警告] 文件夹 {folder_name} 中未找到 label.json")


if __name__ == "__main__":
    try:
        start_a = int(input("请输入起始数字 a: "))
        end_b = int(input("请输入结束数字 b: "))

        source_directory = "./sot/EfficientTAM/my_data/360vot"
        target_directory = "./sot/EfficientTAM/360votData"

        copy_labels_with_structure(start_a, end_b, source_directory, target_directory)
        print("\n所有任务已完成！")

    except ValueError:
        print("错误：请输入有效的整数数字。")