import matplotlib.pyplot as plt

# 让输出的图表能显示中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 绘制粒子群迭代过程中最小和平均价值变化曲线
def plot_best_change(min,average):
    x=list(range(len(min)))
    y1=min
    y2=average

    # 绘制适应度值的最大值和平均值的变化曲线
    plt.plot(x,y1,label='max',marker='o')
    plt.plot(x,y2,label='average',marker='s')

    plt.title("粒子群价值变化曲线（最小和平均）")
    plt.xlabel("迭代次数")
    plt.ylabel("总价值")

    plt.legend()
    plt.grid(True)
    plt.show()