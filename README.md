# 全高圆柱环境中的路径与轨迹规划

基于[智能移动技术课程框架](https://github.com/sli-zju/Intelligent_Mobile_Robotics_Project/tree/df1f00bc4cf181ea460a6118b5ce0a768843267c) 实现。保留 50 个全高圆柱的生成逻辑、起终点与 0.20 m 安全距离。路径搜索、轨迹插值和验证均自行编写。

## 运行

在带图形界面的 Python 3 环境中进入仓库根目录。依赖为 NumPy 和 Matplotlib，实验使用 NumPy 1.26.4、Matplotlib 3.6.3。如环境缺少依赖，可在独立虚拟环境中运行 `python3 -m pip install numpy "matplotlib>=3.6"`。

```bash
python3 main.py
```

固定使用种子 3。第一幅图显示三维航线和俯视图，第二幅显示三个坐标随时间的变化与路径点。终端打印 6 个节点，路径长度约 23.73069 m，时长约 17.524 s。无图形界面时可用 `MPLBACKEND=Agg python3 main.py` 检查计算，此模式不会弹窗。

## 实验与测试

```bash
python3 -m unittest -v
python3 benchmark.py
```

实验使用种子 0 至 99。随附的 results.csv 为报告原始数据，重跑自动另存为带序号的 CSV。不同机器的计时会有差异。invalid 表示原始地图起点或终点不可行。grid 为 0.5 m 八邻域 A*，simplified 在该路径上增加捷径操作，P12、P24、P48 表示每个参与搜索的圆柱分别使用 12、24、48 个候选点。

- nodes、length、ms、clearance 分别为路径点数、三维长度（m）、规划时间（ms）和折线到圆柱表面的最小距离（m）。
- 仅 P24 统计轨迹。smooth_ms 为生成与验证耗时（ms），duration 为时长（s），arc、min_dist、error 为采样弧长、最小表面间距与最大节点误差（m），vmax、amax 为采样峰值（m/s、m/s²），scale 为最小节点速度缩放系数。

## 实现与限制

- path_planner.py 逐轮加入阻挡当前航线的圆柱，以 A* 在当前可见图上求最短路径，再按水平弧长恢复高度。仅适用全高圆柱。有限候选点可能漏掉窄通道，无法保证连续空间全局最优。
- trajectory_generator.py 使用分段五次 Bézier 曲线，保证位置、速度、加速度连续。利用弦段包络及递归细分检验整段轨迹，必要时减小节点速度。时间分配未施加硬件动力学约束。
- flight_environment.py 提供课程环境和绘图。更换随机种子时若端点无效，程序会报告错误，避免暗中移动端点。
