import os
import matplotlib.pyplot as plt
import networkx as nx


# 生成下一个可用的文件路径（自动递增序号）
def get_next_filename(folder, prefix, extension):

    # 如果目标文件夹不存在，则自动创建
    if not os.path.exists(folder):
        os.makedirs(folder)
    # 从1开始寻找未被占用的序号
    i = 1
    while True:
        filepath = os.path.join(folder, f"{prefix}_{i}.{extension}")
        if not os.path.exists(filepath):
            return filepath
        i += 1


# 绘制双纵轴收敛图（左轴：全局最优冲突数，右轴：全局最优颜色数）
#
def plot_convergence(history_conflicts, history_colors):
    """
    history_conflicts: 每代全局最优冲突数列表
    history_colors: 每代全局最优颜色数列表
    """
    # 设置中文字体，避免标题乱码
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 横轴：迭代次数
    iterations = list(range(1, len(history_conflicts) + 1))

    # 创建画布与左轴
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # 左轴：全局最优冲突数
    color1 = '#FF4B4B'
    ax1.set_xlabel('迭代次数', fontsize=12)
    ax1.set_ylabel('全局最优冲突数', color=color1, fontsize=12)
    line1 = ax1.plot(iterations, history_conflicts, color=color1,
                     marker='o', markersize=3, linewidth=1.5, label='冲突数')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_ylim(bottom=0)

    # 右轴：全局最优颜色数
    ax2 = ax1.twinx()
    color2 = '#4B8BFF'
    ax2.set_ylabel('全局最优颜色数', color=color2, fontsize=12)
    line2 = ax2.plot(iterations, history_colors, color=color2,
                     marker='s', markersize=3, linewidth=1.5, linestyle='--', label='颜色数')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(bottom=0)

    # 合并左右轴图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right', fontsize=10)

    # 设置标题与网格
    plt.title('蚁群算法图着色收敛曲线', fontsize=15, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()

    # 展示图像
    plt.show()


# 绘制最终图着色结果图
def plot_coloring(graph, best_solution, num_colors, conflicts):
    """
    graph: 邻接表
    best_solution: 节点颜色分配方案
    num_colors: 使用的颜色数
    conflicts: 冲突边数
    """
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 构建无向图对象
    G = nx.Graph()
    for u in range(len(graph)):
        for v in graph[u]:
            G.add_edge(u, v)

    # 固定高对比度色板
    palette = [
        '#FF4B4B',  # 0 鲜红
        '#4B8BFF',  # 1 鲜蓝
        '#4BFF56',  # 2 鲜绿
        '#FFDD4B',  # 3 鲜黄
        '#B44BFF',  # 4 鲜紫
        '#FF8C4B',  # 5 鲜橙
        '#4BFFDD',  # 6 青色
        '#FF4B9B',  # 7 粉红
        '#9B4BFF',  # 8 蓝紫
        '#4BFF9B',  # 9 薄荷绿
    ]

    # 按节点编号顺序建立颜色映射，防止顺序错位
    node_list = list(range(len(best_solution)))
    color_map = {node: palette[best_solution[node]] for node in node_list}
    node_colors_ordered = [color_map[node] for node in node_list]

    # 设置画布并计算节点布局
    plt.figure(figsize=(10, 8))
    pos = nx.kamada_kawai_layout(G)

    # 绘制节点、连线与节点标签
    nx.draw_networkx_nodes(G, pos, nodelist=node_list, node_size=700,
                           node_color=node_colors_ordered,
                           edgecolors='black', linewidths=2.0)
    nx.draw_networkx_edges(G, pos, width=1.5, alpha=0.7, edge_color='#333333')
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', font_color='white')

    # 标注边的两端节点编号
    edge_labels = {(u, v): f"{u}-{v}" for u, v in G.edges()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                 font_size=8, font_color='#555555',
                                 bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))

    # 设置中文标题并隐藏坐标轴
    plt.title(f"蚁群算法图着色结果\n颜色数: {num_colors} | 冲突数: {conflicts}", fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()

    # 保存着色结果图
    chart_filepath = get_next_filename("chart", "chart", "png")
    plt.savefig(chart_filepath, dpi=300, bbox_inches='tight')
    print(f"图片已保存至: {chart_filepath}")

    # 展示图像
    plt.show()