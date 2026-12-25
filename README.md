# Aurora Noel · 冬夜圣诞树

使用 Python、NumPy 和 OpenGL 代码生成的实时三维冬夜场景，不需要外部模型或贴图。场景包括针叶圣诞树、彩球和礼物、在树边玩球的橘猫与狸花猫、雪地与远山、冰湖实时倒影、星空与极光，以及飘雪、光粒子、烟花和动态激光。

## 运行

需要 Python 3.10 或更新版本，以及支持 OpenGL 3.3 的显卡和图形桌面。Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m winterland
```

首次启动会生成大量针叶几何并编译着色器，需要等待数秒；期间窗口会显示加载进度条并保持响应，不会卡死。渲染冰湖倒影也会占用显卡资源。

## 操作

- 按住鼠标左键拖动：旋转视角；滚轮：缩放。
- `W` / `↑`、`S` / `↓`：向前、向后平移；`A` / `←`、`D` / `→`：向左、向右平移；`E` / `PageUp`、`Q` / `PageDown`：升高、降低。
- `R`：重置摄像机到初始位置。摄像机的焦点和视点都被限制在冰湖范围内，不能移出湖面区域。
- `O`：显示/隐藏橘猫；`T`：显示/隐藏狸花猫；`C`：同时显示/隐藏两只猫和它们的小球。
- `F12` 或 `P`：按当前窗口分辨率保存截图到 `screenshots` 文件夹。
- `Esc`：退出。

数字键可实时单独开关效果（状态输出到启动程序的终端）：

| 按键 | 效果 | 命令行名称 |
|---|---|---|
| 1 | 星空 | `stars` |
| 2 | 银河及银河内密集星光 | `galaxy` |
| 3 | 月亮及月光晕 | `moon` |
| 4 | 极光 | `aurora` |
| 5 | 灯光光晕 | `glows` |
| 6 | 环绕树的魔法粒子 | `magic` |
| 7 | 飘雪 | `snowfall` |
| 8 | 烟花 | `fireworks` |
| 9 | 激光及其光源光晕 | `lasers` |
| 0 | 冰湖倒影 | `reflection` |

烟花和激光默认关闭，启动后按 `8`、`9` 可随时开启。例如，导出固定动画时间的 3840×2160 壁纸：

```powershell
.\.venv\Scripts\python.exe -m winterland --4k --time 3 --screenshot screenshots\winter-4k.png
```

`--4k` 需要配合 `--screenshot`，使用独立的 3840×2160 离屏缓冲区，不受窗口或显示器分辨率限制；仍需图形桌面和 OpenGL，显卡显存需求较高。默认截图在首帧完成后退出，`--frames N` 可改为渲染 N 帧后退出。`--no-effect` 可重复使用；`--width` 和 `--height` 设置窗口及普通截图分辨率，`--seed N` 设置非负整数随机种子，`--verbose` 输出几何统计。`--help` 显示所有参数。

验证截图和动画（需要图形桌面和 OpenGL）：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
