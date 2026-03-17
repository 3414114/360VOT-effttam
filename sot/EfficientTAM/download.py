import os
from huggingface_hub import login, hf_hub_download, list_repo_files

# 1. 登录验证
# 建议：如果之前已经 login 成功过，本地会有缓存，不再需要重复输入
login()

# 2. 设置国内镜像加速（国内服务器强烈建议开启，下载 58GB 会快很多）
#os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 3. 配置下载信息
repo_id = "xuyzshaun/360VOTS"
local_dir = "./my_data"

try:
    print(f"正在获取远程文件列表...")
    # 获取仓库中所有文件
    all_files = list_repo_files(repo_id, repo_type="dataset")

    # 筛选出 360VOT-test 文件夹下的所有 .zip 文件
    test_files = [f for f in all_files if f.startswith("360VOT-test/") and f.endswith(".zip")]

    # 按照文件名排序，确保顺序下载
    test_files.sort()

    total_count = len(test_files)
    print(f"✅ 找到 {total_count} 个测试集压缩包。")

    # 4. 循环下载每一个文件
    for index, file_path in enumerate(test_files, 1):
        print(f"\n[{index}/{total_count}] 正在下载: {file_path}")

        local_file = hf_hub_download(
            repo_id=repo_id,
            filename=file_path,
            repo_type="dataset",
            local_dir=local_dir,
            resume_download=True  # 开启断点续传，如果某个文件下载一半断了，下次运行会接着下
        )

    print(f"\n✨ 全部测试集文件下载完成！保存在: {local_dir}")

except Exception as e:
    print(f"\n❌ 发生错误: {e}")