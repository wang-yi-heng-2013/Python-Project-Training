import matplotlib.pyplot as plt
from matplotlib import cm

# 让输出的图表能显示中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# 绘制城市分布散点图
def city_distribute(city):
    # 绘制这30个城市分布的散点图
    x = [a[0] for a in city]
    y = [a[1] for a in city]
    plt.scatter(x, y, color='red', s=60, zorder=5)

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("城市分布散点图")
    plt.show()


# 绘制信息素分布柱状图
def pheromone_plot_2d_list(pheromone_data, epoch):
    # 获取行数（Y轴）和列数（X轴）
    rows = len(pheromone_data)
    cols = len(pheromone_data[0]) if rows > 0 else 0

    # 准备用于传入的一维列表
    xpos, ypos, zpos, dz = [], [], [], []

    # 找出最大值，用于颜色映射（避免除零）
    max_val = 1e-9
    for row in pheromone_data:
        for val in row:
            if val > max_val:
                max_val = val

    # 遍历二维列表，生成3D坐标
    for i in range(rows):  # i代表行号（Y轴）
        for j in range(cols):  # j代表列号（X轴）
            xpos.append(j)
            ypos.append(i)
            zpos.append(0)  # 柱子起点高度均为0
            dz.append(pheromone_data[i][j])  # 柱子高度

    # 设置每个柱子的宽度和深度
    dx = 0.8
    dy = 0.8

    # 创建画布和3D坐标系
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 映射颜色：使用matplotlib的colormap生成颜色列表
    # 这里用蓝色的深浅
    colors = [cm.viridis(val / max_val) for val in dz]

    # 绘制3D柱状图
    ax.bar3d(xpos, ypos, zpos, dx, dy, dz, color=colors, shade=True)

    # 设置坐标轴标签
    ax.set_xlabel('当前城市')
    ax.set_ylabel('前往城市')
    ax.set_zlabel('信息素浓度')

    # 设置柱状图标题
    ax.set_title(f'第 {epoch} 次迭代后的信息素分布', fontsize=16)

    # 使用列表推导式调整坐标轴刻度，显示整数下标，+0.4让刻度对准柱子中心
    ax.set_xticks([x + 0.4 for x in range(cols)])
    ax.set_yticks([y + 0.4 for y in range(rows)])

    plt.show()


# 绘制遗传过程中适应度函数变化曲线
def fitness_line_chart(min,average):
    x=list(range(len(min)))
    y1=min
    y2=average

    # 绘制适应度值的最大值和平均值的变化曲线
    plt.plot(x,y1,label='min',marker='o')
    plt.plot(x,y2,label='average',marker='s')

    plt.title("最短路径变化曲线（最大和平均）")
    plt.xlabel("迭代次数")
    plt.ylabel("最短路径")

    plt.legend()
    plt.grid(True)
    plt.show()


# 绘制最短路线
def path_vision_plot(city,solution):
    x = [a[0] for a in city]
    y = [a[1] for a in city]

    x_order=[]
    y_order=[]
    for i in range(len(solution)):
        node=solution[i]
        x_order.append(x[node])
        y_order.append(y[node])

    # 首尾相连
    x_order.append(x_order[0])
    y_order.append(y_order[0])

    plt.plot(x_order,y_order,marker="o",linestyle="-")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("城市最短路径可视化连接")
    plt.show()
