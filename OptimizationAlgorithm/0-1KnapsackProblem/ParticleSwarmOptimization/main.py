import Painting
from ParticleSwarmOptimization import particleswarmoptimization_knapsack

# 数据
volumes = [95, 75, 23, 73, 50, 22, 6, 57, 89, 98]   # 物品的体积
values = [89, 59, 19, 43, 100, 72, 44, 16, 7, 64]   # 物品的价值
capacity = 300                                      # 背包容量

# 调用模型求解最优选择
choose = particleswarmoptimization_knapsack(values,volumes,capacity)
choose.start()

# 获取最优解，最优总价值，历史记录
best_solution,best_value=choose.best_particle()
history_average=choose.history_average_values
history_min=choose.history_extrema_values

# 计算最优解对应的总重量
total_weight=0
for i in range(len(volumes)):
    if best_solution[i]==1 :
        total_weight+=volumes[i]

# 获取选取的物品编号
selected_items=[]
for i in range(len(volumes)):
    if best_solution[i]==1 :
        selected_items.append(i+1)

# 输出结果
print("最优解（是否选取各物品）:", best_solution)
print("选取的物品编号:", selected_items)
print("总体积:", total_weight)
print("容量:", capacity)
print("最大总价值:", best_value)

# 绘制粒子群变化曲线
Painting.plot_best_change(history_min,history_average)