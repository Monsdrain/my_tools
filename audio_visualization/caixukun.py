
import os
import time

# 定义颜色代码（可选）
COLOR = {
    "RED": "\033[31m",
    "BLUE": "\033[34m",
    "YELLOW": "\033[33m",
    "RESET": "\033[0m"
}

# 定义动画帧
FRAMES = [
    [
        f"{COLOR['YELLOW']}   ╭┈┈╮   {COLOR['RESET']}",
        f"{COLOR['YELLOW']}   O  │   {COLOR['RESET']}",
        f"{COLOR['YELLOW']}   ╰┈┈╯   {COLOR['RESET']}",
        "    /|\\   ",
        "    / \\ " + f"{COLOR['BLUE']}●{COLOR['RESET']}",
        "",
        "鸡你太美！"
    ],
    [
        f"{COLOR['YELLOW']}   ╭┈┈╮   {COLOR['RESET']}",
        f"{COLOR['YELLOW']}   │  O   {COLOR['RESET']}",
        f"{COLOR['YELLOW']}   ╰┈┈╯   {COLOR['RESET']}",
        "    /|\\   ",
        "   / \\" + f"{COLOR['BLUE']}●{COLOR['RESET']} ",
        "",
        "篮球在练习！"
    ],
    [
        f"{COLOR['YELLOW']}   ╭┈┈╮   {COLOR['RESET']}",
        f"{COLOR['YELLOW']}   O  │   {COLOR['RESET']}",
        f"{COLOR['YELLOW']}   ╰┈┈╯   {COLOR['RESET']}",
        "    \\|/   ",
        "     / \\  " + f"{COLOR['BLUE']}●{COLOR['RESET']}",
        "",
        "你干嘛哈哈哎哟~"
    ],
    [
        f"{COLOR['YELLOW']}   ╭┈┈╮   {COLOR['RESET']}",
        f"{COLOR['YELLOW']}   │  O   {COLOR['RESET']}",
        f"{COLOR['YELLOW']}   ╰┈┈╯   {COLOR['RESET']}",
        "    \\|/   ",
        f"{COLOR['BLUE']}●{COLOR['RESET']}" + "   \\ / ",
        "",
        "练习时长两年半！"
    ]
]

def clear():
    """清屏函数"""
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    try:
        while True:
            for frame in FRAMES:
                clear()
                print("\n".join(frame))
                time.sleep(0.3)
    except KeyboardInterrupt:
        clear()
        print("动画已停止")

if __name__ == "__main__":
    main()