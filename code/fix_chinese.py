# fix_chinese.py
import os

CONFIG_PATH = r"E:\大作业\code\config.py"

def fix_config():
    if not os.path.exists(CONFIG_PATH):
        print(f"错误：找不到 {CONFIG_PATH}")
        return False

    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 检查是否已经修复过
    for line in lines:
        if "plt.rcParams['font.sans-serif']" in line:
            print("config.py 已经包含字体设置，无需修改。")
            return True

    # 找到合适的位置插入（在 import os 之后，其他 import 之前）
    insert_index = -1
    for i, line in enumerate(lines):
        if line.strip().startswith('import os'):
            insert_index = i + 1
            break

    if insert_index == -1:
        # 没找到 import os，就在文件开头插入
        insert_index = 0

    # 要插入的代码块
    insert_block = [
        "\n",
        "import matplotlib.pyplot as plt\n",
        "# 设置中文字体，防止图片中文字显示为方框\n",
        "plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS']\n",
        "plt.rcParams['axes.unicode_minus'] = False\n",
        "\n",
    ]

    new_lines = lines[:insert_index] + insert_block + lines[insert_index:]
    with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)

    print("✅ config.py 已修复，中文字体现在可以正常显示了！")
    return True

if __name__ == "__main__":
    fix_config()