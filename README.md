# 土豆兄弟自动走位助手 (Brotato Auto-Dodge Bot)

基于 **YOLO11s 9 类神经网络视觉识别 + 24×14 动态风险代价地图 Dijkstra 全局路径规划 + 连续 CPA 微操躲弹 + Win32 硬件扫描码 WASD 控制** 的《土豆兄弟》(Brotato) 桌面端自动走位助手，无需修改游戏文件或安装 Mod。

---

## 核心特性

### 1. 9 类高分辨率神经网络视觉 (`yolo_vision.py` + `tracker.py` + `hud_reader.py`)
- 内置预训练的 `YOLO11s @ 800px` 模型（[models/brotato_yolo11s.pt](models/brotato_yolo11s.pt)），支持 GPU 实时推理，精准区分 9 类实体：
  - `player`（玩家本体，带跨类别防误认抑制与离屏贴墙边界推断）
  - `enemy_chaser` / `enemy_charger`（冲锋怪）/ `enemy_ranged`（吐弹怪）/ `enemy_heavy`（重型怪）
  - `bullet`（敌方红弹）、`spawn`（红叉刷怪点）、`material`（经验材料）、`crate`（宝箱/回血果）
- **稳定弹道直线追踪**：通过 `cv2.phaseCorrelate` 实时补偿角色移动引起的镜头滚动，并对红球轨迹做 45 帧世界坐标系 OLS 线性回归，输出不抖动、不乱转向的直线弹道预测。
- **HUD 实时读取**：自动解析左上角血量比例（低血量危机自动切换保命与回血果寻路策略），并在暂停/菜单界面自动扫描「道具」栏图标识别当前 72 名角色，动态应用专属走位风格。
- **全自动防误触保护**：非战斗界面（暂停/商店/升级/主菜单）自动暂停并松开按键；切屏去刷视频或浏览器时进入待机模式，不截屏、不识别、不按键。

### 2. 双层分层走位规划 (`planner.py` + `steering.py`)
- **宏观层（24×14 动态风险代价地图 + Dijkstra 全局寻路）**：
  - 将四面墙体安全缓冲 + 圆角防钻死角惩罚、按怪种区分的预测足迹（含冲锋怪侧向冲刺走廊）、红球未来 `0~0.75s` 完整飞行管道、红叉刷怪点统一建模到 2D 风险网格。
  - 运行 8 邻域 Dijkstra 最短风险路径搜索，主动绕过 U 形怪墙并从怪群最薄缺口突围，保持顺/逆时针持续绕场节奏（前路被堵带冷却自动掉头），顺路扫荡安全宝箱/回血果与材料堆。
- **微观层（8 方向 Context Steering + 连续 CPA 紧急躲弹）**：
  - 临近弹幕或贴脸怪时自动降权宏观牵引，交给连续最近接近距离（CPA）微操瞬间侧移躲弹，同时保留物理贴墙钳制与 `+500` 贴墙硬阻断，绝不向墙体硬撞。
- **实时路线调试窗 (`visualizer.py`)**：
  - 在 `Live Debug` 窗口中以**青色发光折线 + 目标十字圈**实时可视化 Dijkstra 规划路径，清晰展示 AI 的绕怪意图与目标点。

### 3. 现代暗黑桌面控制台 (`launcher.py` + `controller.py`)
- 基于 CustomTkinter 的暗黑桌面控制面板，一键启停、切换「平衡捡材料 / 极限纯生存」策略、开关调试窗与干跑模式。
- 使用原生 Win32 `SendInput` 硬件扫描码发送 `W/A/S/D`，兼容 Godot 引擎；切屏、暂停或异常退出保证自动释放所有按键不卡键。

---

## 快速开始

### 1. 环境准备

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

> 如使用 NVIDIA 显卡加速 YOLO11s 推理，请按本机 CUDA 版本安装对应 GPU 版 PyTorch（例如 `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`）。

### 2. 启动桌面控制台（推荐）

```powershell
.\.venv\Scripts\python.exe launcher.py
```

### 3. 命令行运行

```powershell
# 干跑模式（仅可视化识别与青色规划路线，不发送按键）
.\.venv\Scripts\python.exe run.py --debug --dry-run

# 正式运行（默认暂停，进波次后按 F8 开启）
.\.venv\Scripts\python.exe run.py --debug
```

### 快捷键

| 热键 | 功能 |
| :--- | :--- |
| **`F8`** | 开启 / 暂停自动走位 |
| **`F7`** | 实时切换策略：`balanced`（平衡捡材料）↔ `survival`（极限纯生存） |
| **`F6`** | 显示 / 隐藏 `Live Debug` 实时调试窗 |
| **`F10`** | 安全退出程序并松开所有按键 |

---

## 项目结构

```text
brotato-dodge-bot/
├── launcher.py                 # CustomTkinter 暗黑桌面控制台
├── run.py                      # CLI 入口
├── config.yaml                 # 视觉、追踪与走位权重配置
├── models/
│   └── brotato_yolo11s.pt      # 预训练 9 类 YOLO11s 权重（800px）
├── assets/
│   ├── potato_bot.ico          # 桌面图标
│   └── character_icons/        # 72 名角色识别模板图标
├── src/brotato_bot/
│   ├── app.py                  # 主循环、热键、焦点与非战斗自动待机
│   ├── yolo_vision.py          # YOLO11s 9 类 GPU 视觉识别引擎
│   ├── vision.py               # OpenCV 回退识别、镜头光流补偿与战斗判定
│   ├── tracker.py              # 多帧世界坐标系 OLS 直线弹道追踪器
│   ├── hud_reader.py           # 血量条读取与 72 角色自动识别
│   ├── planner.py              # 24×14 动态风险代价地图 + Dijkstra 全局寻路
│   ├── steering.py             # 8 方向 Context Steering + CPA 微操融合
│   ├── visualizer.py           # Live Debug 实体、雷达与青色规划路径渲染
│   ├── controller.py           # Win32 SendInput 硬件扫描码键盘控制
│   └── simulator.py            # 离线竞技场仿真压测环境
├── training/                   # 数据集生成、精灵提取与 YOLO 训练脚本
└── tests/                      # 27 项自动化单元测试与端到端仿真回归测试
```

---

## 运行自动化测试

```powershell
.\.venv\Scripts\pytest.exe -v
```
