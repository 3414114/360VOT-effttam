import os


def compare_file_lines(folder1, folder2, start=1, end=120):
    print(f"开始比较 {folder1} 和 {folder2} 下的文件行数...\n")

    mismatch_count = 0
    missing_files = 0

    for i in range(start, end + 1):
        # 格式化文件名，如 0001.txt
        file_name = f"{i:04d}.txt"
        path1 = os.path.join(folder1, file_name)
        path2 = os.path.join(folder2, file_name)

        # 检查文件是否存在
        exists1 = os.path.exists(path1)
        exists2 = os.path.exists(path2)

        if not exists1 or not exists2:
            print(f"[缺失] {file_name}: "
                  f"{'存在' if exists1 else '缺失'} vs {'存在' if exists2 else '缺失'}")
            missing_files += 1
            continue

        # 计算行数
        with open(path1, 'r', encoding='utf-8') as f1, \
                open(path2, 'r', encoding='utf-8') as f2:
            lines1 = sum(1 for _ in f1)
            lines2 = sum(1 for _ in f2)

        # 比较
        if lines1 != lines2:
            print(f"[不一致] {file_name}: 文件夹A({lines1}行) != 文件夹B({lines2}行)")
            mismatch_count += 1

    print("\n" + "=" * 30)
    print(f"检查完成：发现 {mismatch_count} 处行数不匹配，{missing_files} 处文件缺失。")
    if mismatch_count == 0 and missing_files == 0:
        print("所有文件完全一致！")

# 使用示例
# compare_file_lines('path/to/folder1', 'path/to/folder2')
compare_file_lines("./360VOT-bfov-results/Efftam_v1", "./360VOT-bfov-results/Efftam")