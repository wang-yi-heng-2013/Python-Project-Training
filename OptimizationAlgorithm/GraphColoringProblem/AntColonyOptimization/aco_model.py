import random

#读取图数据并转换为邻接表
def read_graph(filename):
    # 打开数据文件，读取全部行
    with open(filename, 'r') as f:
        lines = f.readlines()

    # 第一行是节点数n和边数e
    n, e = map(int, lines[0].split())
    # graph：邻接表，记录每个节点相连的邻居
    graph = [[] for _ in range(n)]

    # 逐行读取边，填充邻接表（无向图双向添加）
    for i in range(1, e + 1):
        u, v = map(int, lines[i].split())
        graph[u].append(v)
        graph[v].append(u)

    return graph


#计算当前着色方案的冲突边数（相邻同色）
def calc_conflicts(graph, solution):

    conflicts = 0
    for u in range(len(graph)):
        for v in graph[u]:
            # 避免重复计算同一条边
            if v > u and solution[u] == solution[v]:
                conflicts += 1
    return conflicts


#核心蚁群算法：求解图着色问题，并返回收敛历史"""
def run_aco_coloring(graph, num_ants=30, max_iter=100, alpha=1.0, beta=2.0, rho=0.1, Q=10.0):
    # 节点总数
    n = len(graph)

    # 信息素矩阵，tau[u][c]表示节点u选择颜色c的经验浓度
    tau = [[1.0 for _ in range(n)] for _ in range(n)]

    # 全局最优解记录（无解时置为无穷大）
    global_best_solution = None
    global_best_conflicts = float('inf')
    global_best_colors = n

    # 记录每一代全局最优的冲突数与颜色数（用于绘制收敛曲线）
    history_best_conflicts = []
    history_best_colors = []

    for iteration in range(max_iter):
        # 保存本代所有蚂蚁的（方案，颜色数，冲突数）
        ant_solutions = []

        # 每只蚂蚁构建解的循环
        for ant in range(num_ants):
            nodes = list(range(n))
            # 打乱顺序增加随机性
            random.shuffle(nodes)
            # 启发式策略：度数大的节点优先涂色（降低冲突概率）
            nodes.sort(key=lambda x: len(graph[x]), reverse=True)

            # 当前蚂蚁的颜色分配方案，-1表示未涂色
            solution = [-1] * n

            for u in nodes:
                # 记录当前节点邻居已使用过的颜色
                neighbor_colors = set()
                for v in graph[u]:
                    if solution[v] != -1:
                        neighbor_colors.add(solution[v])

                # 贪心复用：限制最大可用颜色数，逼迫蚂蚁复用颜色
                current_max_color = max(solution) if max(solution) != -1 else -1
                limit_colors = current_max_color + 2

                # 当前节点可用的候选颜色
                available_colors = [c for c in range(limit_colors) if c not in neighbor_colors]

                if not available_colors:
                    # 死胡同处理：无颜色可用时，选择冲突最小的颜色涂上
                    min_conflict_color = 0
                    min_conflicts = float('inf')
                    for c in range(limit_colors):
                        conflicts = sum(1 for v in graph[u] if solution[v] == c)
                        if conflicts < min_conflicts:
                            min_conflicts = conflicts
                            min_conflict_color = c
                    solution[u] = min_conflict_color
                else:
                    # 状态转移：通过轮盘赌，结合信息素和启发式信息选择颜色
                    scores = []
                    for c in available_colors:
                        # 该颜色在邻居中出现的次数
                        color_usage = sum(1 for v in graph[u] if solution[v] == c)
                        # 邻居用得越少，启发式值越高
                        heuristic = 1.0 / (color_usage + 1.0)
                        # 信息素与启发式的加权乘积
                        score = (tau[u][c] ** alpha) * (heuristic ** beta)
                        scores.append(score)

                    # 归一化得分，执行轮盘赌
                    total_score = sum(scores)
                    if total_score == 0:
                        solution[u] = random.choice(available_colors)
                    else:
                        probs = [s / total_score for s in scores]
                        r = random.random()
                        cumulative = 0.0
                        chosen_color = available_colors[0]
                        for idx, p in enumerate(probs):
                            cumulative += p
                            if r <= cumulative:
                                chosen_color = available_colors[idx]
                                break
                        solution[u] = chosen_color

            # 计算该蚂蚁方案的指标
            used_colors = max(solution) + 1
            conflicts = calc_conflicts(graph, solution)
            ant_solutions.append((solution, used_colors, conflicts))

            # 更新全局最优解（优先比较冲突数，冲突相同时再比较颜色数）
            if conflicts < global_best_conflicts:
                global_best_conflicts = conflicts
                global_best_solution = solution.copy()
                global_best_colors = used_colors
            elif conflicts == global_best_conflicts and used_colors < global_best_colors:
                global_best_solution = solution.copy()
                global_best_colors = used_colors

        # 记录本代结束后的全局最优值
        history_best_conflicts.append(global_best_conflicts)
        history_best_colors.append(global_best_colors)

        # 信息素更新阶段
        # 信息素挥发（加入下限保护防止除零或过小）
        for i in range(n):
            for j in range(n):
                tau[i][j] *= (1 - rho)
                if tau[i][j] < 0.01:
                    tau[i][j] = 0.01

        # 只奖励当前代表现最好的一部分蚂蚁（精英策略）
        ant_solutions.sort(key=lambda x: (x[2], x[1]))
        best_ants = ant_solutions[:max(1, num_ants // 5)]

        # 给精英蚂蚁走过的“节点-颜色”组合增加信息素
        for sol, colors, conf in best_ants:
            # 冲突越少，奖励越多
            reward = Q / (conf + 1.0)
            for u in range(n):
                color = sol[u]
                tau[u][color] += reward

    # 返回全局最优解、冲突数、颜色数，以及收敛历史
    return (global_best_solution, global_best_conflicts, global_best_colors,
            history_best_conflicts, history_best_colors)