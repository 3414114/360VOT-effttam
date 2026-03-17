import os
from collections import defaultdict

# 统计字典：记录每种后缀的数量和总大小
ext_stats = defaultdict(lambda: {'count': 0, 'size': 0})

print("正在扫描文件夹，请稍候...")

# 遍历当前目录
for root, dirs, files in os.walk('.'):
    # 跳过隐藏的 .git 文件夹，避免统计 Git 内部文件
    if '.git' in root:
        continue
        
    for file in files:
        filepath = os.path.join(root, file)
        if not os.path.isfile(filepath):
            continue
            
        # 获取后缀名 (转小写方便统一)
        _, ext = os.path.splitext(file)
        ext = ext.lower() if ext else '<无后缀/系统文件>'
        
        try:
            size = os.path.getsize(filepath)
            ext_stats[ext]['count'] += 1
            ext_stats[ext]['size'] += size
        except OSError:
            pass # 忽略无法读取的文件

# 按总大小从大到小排序
sorted_stats = sorted(ext_stats.items(), key=lambda x: x[1]['size'], reverse=True)

# 打印结果表头
print(f"\n{'后缀名':<15} | {'文件数量':<10} | {'总占用大小'}")
print("-" * 45)

for ext, stats in sorted_stats:
    size_mb = stats['size'] / (1024 * 1024)
    # 如果大于 1024 MB，则显示为 GB
    if size_mb > 1024:
        size_str = f"{size_mb / 1024:.2f} GB"
    else:
        size_str = f"{size_mb:.2f} MB"
        
    print(f"{ext:<15} | {stats['count']:<10} | {size_str}")
