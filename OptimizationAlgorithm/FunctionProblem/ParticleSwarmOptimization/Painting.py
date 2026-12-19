import matplotlib
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
import numpy as np

# 让输出的图表能显示中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# 绘制函数三维坐标图
def plot_function(func, x_range, y_range):
    # 生成网格（采样点数固定为50）
    x = np.linspace(x_range[0], x_range[1], 50)
    y = np.linspace(y_range[0], y_range[1], 50)
    X, Y = np.meshgrid(x, y)

    # 计算z轴的值
    Z = np.array([[func(xi, yi) for xi in x] for yi in y])

    # 绘制3D曲面
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none', alpha=0.9)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('f(x,y)')
    ax.set_title('函数三维坐标图')

    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='f(x, y)')
    plt.tight_layout()
    plt.show()


# 绘制最小值点位置
def plot_best_location(func, x_range, y_range, point,point_z):
    # 生成X,Y方向的采样点（各50个，均匀分布）
    x = np.linspace(x_range[0], x_range[1], 50)
    y = np.linspace(y_range[0], y_range[1], 50)

    # 生成二维网格
    X, Y = np.meshgrid(x, y)

    # 逐点计算Z=f(x,y)
    Z = np.array([[func(xi, yi) for xi in x] for yi in y])

    # 创建图形与三维坐标轴
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制三维曲面
    surf = ax.plot_surface(
        X, Y, Z,
        cmap='viridis', edgecolor='none', alpha=0.9
    )

    # 计算指定坐标点的函数值，并在图中用红点标出
    px, py = point[0], point[1]
    pz = point_z
    ax.scatter(px, py, pz, color='red', s=60, depthshade=False, zorder=10)
    ax.text(px, py, pz, f'({px:g}, {py:g}, {pz:.2f})',
            color='red', fontsize=9)

    # 设置坐标轴标签与标题
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('f(x, y)')
    ax.set_title('函数三维坐标图')

    # 添加颜色条
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='f(x, y)')

    # 布局并显示
    plt.tight_layout()
    plt.show()


# 绘制粒子群迭代过程中最小和平均函数值变化曲线
def plot_best_change(min,average):
    x=list(range(len(min)))
    y1=min
    y2=average

    # 绘制适应度值的最大值和平均值的变化曲线
    plt.plot(x,y1,label='max',marker='o')
    plt.plot(x,y2,label='average',marker='s')

    plt.title("粒子群函数值变化曲线（最小和平均）")
    plt.xlabel("迭代次数")
    plt.ylabel("函数值")

    plt.legend()
    plt.grid(True)
    plt.show()


# 绘制粒子群分布
def plot_particle_distribute(func, x_range, y_range, point, z, points, zs,i):
    # 生成X、Y方向的采样点（各50个，均匀分布）
    x = np.linspace(x_range[0], x_range[1], 50)
    y = np.linspace(y_range[0], y_range[1], 50)

    # 生成二维网格
    X, Y = np.meshgrid(x, y)

    # 逐点计算Z=f(x,y)
    Z = np.array([[func(xi, yi) for xi in x] for yi in y])

    # 创建全新的独立图形与三维坐标轴
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制三维曲面
    # 降低曲面不透明度，避免遮挡内部点
    surf = ax.plot_surface(
        X, Y, Z,
        cmap='viridis', edgecolor='none', alpha=0.6
    )

    # 取出单个红点坐标
    px, py = point[0], point[1]
    pz = z

    # 在图中用红点标出单个坐标点
    # 提高zorder、关闭深度阴影，保证点显示在曲面之上
    ax.scatter(px, py, pz+0.2, color='red', s=80,
               depthshade=False, zorder=20)

    # 批量绘制粒子群
    for (px_i, py_i), pz_i in zip(points, zs):
        ax.scatter(px_i, py_i, pz_i+0.2, color='blue', s=30,
                   depthshade=False, zorder=15)

    # 设置坐标轴标签与标题
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('f(x, y)')
    ax.set_title(f'第{i}迭代粒子群分布图')

    # 在图表左上角标注当前粒子群最优点信息
    info_text = f"当前粒子群最优点:\n({px:.4f}, {py:.4f}), f = {pz:.4f}"
    fig.text(0.02, 0.95, info_text, fontsize=10, color='red',
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # 添加颜色条
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='f(x, y)')

    # 布局并显示独立交互窗口
    plt.tight_layout()
    plt.show()

