import math
import Painting
from ParticleSwarmOptimization import particleswarmoptimization

# 函数
def function(x,y):
    return 3*math.cos(x*y)+4+x+math.pow(y,2)


# 调用模型并计算最小值
min_node=particleswarmoptimization(function,[-4,4],[-4,4],"min")
min_node.start()

# 获取结果和过程记录
best_location, best_value=min_node.best_particle()
history_average=min_node.history_average_values
history_min=min_node.history_extrema_values

print("最小值坐标：",best_location)
print("最小值：",best_value)

# 绘制函数三维坐标图
Painting.plot_function(function,[-4,4],[-4,4])
# 绘制最优点位置
Painting.plot_best_location(function,[-4,4],[-4,4],best_location,best_value)
# 绘制粒子群变化曲线
Painting.plot_best_change(history_min,history_average)
