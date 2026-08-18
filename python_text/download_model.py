# download_model.py
import os
print("当前 HF_ENDPOINT =", os.environ.get("HF_ENDPOINT"))
from huggingface_hub import snapshot_download

# 1. 设置镜像源 (重要!)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 2. 指定模型ID和下载到的本地文件夹
repo_id = "BAAI/bge-large-zh-v1.5"
local_dir = "./models/bge-large-zh-v1.5"  # 会下载到当前目录的 models 文件夹下

# 3. 开始下载
print(f"正在下载模型 {repo_id} 到 {local_dir} ...")
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,  # 确保是真实文件，而不是符号链接
    resume_download=True,          # 支持断点续传
    ignore_patterns=["*.h5", "*.ot", "*.msgpack"], # 忽略一些不需要的文件，可节省时间
)
print("模型下载完成！")
