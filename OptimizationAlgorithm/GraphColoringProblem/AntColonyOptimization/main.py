import os
import aco_model
import Painting


# 指定待处理的数据文件路径
data_file = "data/gc_20_1"

# 读取图数据，返回邻接表
graph = aco_model.read_graph(data_file)

# 执行蚁群算法，返回最优方案、指标及收敛历史
(best_solution, conflicts, num_colors,
 history_conflicts, history_colors) = aco_model.run_aco_coloring(
    graph,
    num_ants=50,
    max_iter=500,
    alpha=1.0,
    beta=2.0,
    rho=0.1,
    Q=10.0
)

# 输出算法核心结果
print(f"最少使用的颜色数量: {num_colors}")
print(f"当前解法的冲突边数: {conflicts}")
print(f"节点颜色分配方案: {best_solution}")

# 保存结果txt（数据源、颜色数、节点颜色方案）
result_filepath = Painting.get_next_filename("result", "result", "txt")
with open(result_filepath, 'w', encoding='utf-8') as f:
    f.write(f"{os.path.basename(data_file)}\n")
    f.write(f"{num_colors}\n")
    f.write(" ".join(str(c) for c in best_solution) + "\n")
print(f"结果已保存至: {result_filepath}")

# 绘制双纵轴收敛图
Painting.plot_convergence(history_conflicts, history_colors)

# 绘制最终图着色结果图
Painting.plot_coloring(graph, best_solution, num_colors, conflicts)