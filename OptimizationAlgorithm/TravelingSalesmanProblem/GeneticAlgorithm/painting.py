import matplotlib.pyplot as plt

# 让输出的图表能显示中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 绘制遗传过程中适应度函数变化曲线
def fitness_line_chart(max,average):
    x=list(range(len(max)))
    y1=max
    y2=average

    # 绘制适应度值的最大值和平均值的变化曲线
    plt.plot(x,y1,label='max',marker='o')
    plt.plot(x,y2,label='average',marker='s')

    plt.title("适应度值变化曲线（最大和平均）")
    plt.xlabel("遗传次数")
    plt.ylabel("适应度值")

    plt.legend()
    plt.grid(True)
    plt.show()


# 绘制最短路线
def path_vision_plot(x,y,solution):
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