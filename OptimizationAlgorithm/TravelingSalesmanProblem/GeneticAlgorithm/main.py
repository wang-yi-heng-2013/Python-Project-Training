import time
import matplotlib.pyplot as plt
import painting
from GeneticAlgorithm import geneticalgorithm

# 让输出的图表能显示中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 指定的30个城市的坐标
C =[[41, 94],[37, 84],[54, 67],[25, 62],[7, 64],[2, 99],[68, 58],[71, 44],
    [54, 62],[83, 69],[64, 60],[18, 54],[22, 60],[83, 46],[91, 38],[25, 38],
    [24, 42],[58, 69],[71, 71],[74, 78],[87, 76],[18, 40],[13, 40],[82, 7],
    [62, 32],[58, 35],[45, 21],[41, 26],[44, 35],[4, 50]]


# 绘制这30个城市分布的散点图
x = [ a[0] for a in C ]
y = [ a[1] for a in C ]
plt.scatter(x,y,color='red',s=60,zorder=5)

plt.xlabel("X")
plt.ylabel("Y")
plt.title("城市分布散点图")
plt.show()


# 调用遗传算法的模型来求解最短路径
city_order=geneticalgorithm(C)
start=time.time()
city_order.start()
end=time.time()
# 获取最优路线和对应的最短路径
best_solution,distance=city_order.result_max()

# 形象化输出最短路线,由于30个城市的路线过长，因此分为两段，便于在控制台查看
best_path_front="->".join( map(str,best_solution[:15]) )+"->"
best_path_behind="->".join( map(str,best_solution[16:]) )+"->"+str(best_solution[0])

# 输出结果和实验数据
print("最短路径的路线：")
print(best_path_front)
print(best_path_behind)
print("最短路径：",distance)
print("计算",len(C),"个城市花费的时间：",round(end-start,4))

# 获得遗传过程中的最大和平均适应度函数
fitness_max=city_order.fitness_max
fitness_average=city_order.fitness_average
# 绘制适应度变化函数
painting.fitness_line_chart(fitness_max,fitness_average)

# 绘制各个城市的连线图
painting.path_vision_plot(x,y,best_solution)
