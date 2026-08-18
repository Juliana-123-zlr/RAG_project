import os
import re

site_packages = r".\venv\Lib\site-packages"  # 如果路径不对，改这里
packages = {}

for item in os.listdir(site_packages):
    if item.endswith(".dist-info"):
        # 提取包名和版本
        parts = item.split("-")
        if len(parts) >= 2:
            name = "-".join(parts[:-1])  # 包名可能带连字符
            ver = parts[-1]
            # 将下划线转回连字符（标准规范）
            name = name.replace("_", "-")
            # 过滤掉系统自带的辅助包
            if not name.startswith("_") and name not in ["pip", "setuptools", "wheel"]:
                packages[name] = ver

with open("requirements.txt", "w", encoding="utf-8") as f:
    for name, ver in sorted(packages.items()):
        f.write(f"{name}=={ver}\n")

print("已生成 requirements.txt")