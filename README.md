# 圆柱环境中的路径与轨迹规划

课程作业 2，基于 [Intelligent_Mobile_Robotics_Project](https://github.com/sli-zju/Intelligent_Mobile_Robotics_Project) 框架。

## 运行

```bash
pip install -r requirements.txt
python3 main.py
```

程序会弹出两幅图：三维路径（附俯视图），以及 x、y、z 随时间变化的曲线。默认使用随机种子 3、50 根圆柱，也可以换地图：

```bash
python3 main.py --seed 7 --obstacles 100
```

圆柱是随机生成的，有时会压住起点或终点（50 根时约一成），这类地图无解，程序会给出提示，换个种子即可。

## 文件

| 文件 | 内容 |
| --- | --- |
| `path_planner.py` | 切线图 + A*，按需加入挡路的圆柱 |
| `trajectory_generator.py` | 弯道最小 jerk 过渡、整段安全检查、限速 |
| `flight_environment.py` | 课程环境，改写了 `plot_cylinders` 的绘图部分 |
| `baselines.py` | 报告中的对比方法 |
| `benchmark.py` | 重跑全部实验，结果写入 `results/` |
| `test_planner.py` | 测试，运行 `python3 -m unittest` |

依赖只有 NumPy 和 Matplotlib。
