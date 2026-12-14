import math
import random
import Painting

# 蚁群算法解决TSP问题
class antcoloyoptimization:
    def __init__(self,city,ant_num=30,epoch=100,
                 pheromone_a=1,pheromone_b=2,pheromone_Q=100.0,
                 pheromone_evaporation=0.01,pheromone_initial=0.5):
        # 城市基本信息
        self.city=city  # 城市坐标
        self.city_num=len(self.city)    # 城市数量
        self.city_list=[i for i in range(self.city_num)]    # 城市序号列表（用于逻辑运算）
        self.city_graph = [[0] * self.city_num for _ in range(self.city_num)]  # 城市间距离的无向图
        self.city_visibility = [[0] * self.city_num for _ in range(self.city_num)]  # 城市间能见度比重

        # 蚁群算法所需参数
        self.ant_num=ant_num    # 蚂蚁数量
        self.epoch=epoch    # 迭代次数
        self.pheromone_current=[[0] * self.city_num for _ in range(self.city_num)]  # 信息素记录表
        self.pheromone_new=[[0] * self.city_num for _ in range(self.city_num)]  # 信息素更新表
        self.pheromone_probsbilistic=[[0] * self.city_num for _ in range(self.city_num)]    # 保存概率权重表（未归一化）
        self.pheromone_a=pheromone_a    # 信息素在概率中的比重
        self.pheromone_b=pheromone_b    # 能见度在信息素中的占比
        self.pheromone_Q=pheromone_Q
        self.pheromone_evaporation=pheromone_evaporation    # 信息素挥发系数
        self.pheromone_initial=pheromone_initial    # 初始信息素值

        # 解部分
        self.ant_group=[[0] * self.city_num for _ in range(self.ant_num)]   # 蚁群（保存当前解）
        self.ant_group_distance=[[0] for _ in range(self.ant_num)]  # 蚁群当前所走路线长度
        self.ant_best=[] # 最优解记录
        self.ant_best_distance=50000    # 最优解条件下的路径长度
        self.history_distance_average=[]    # 保存历史平均路径长度下降趋势
        self.history_distance_min=[]    # 保存历史最小路径长度下降趋势


    # 算法入口
    def start(self):
        # 初始化所需数据
        self.initialization()
        # 绘制初始信息素浓度分布
        Painting.pheromone_plot_2d_list(self.pheromone_current,0)

        # 迭代
        for i in range(self.epoch):
            # 蚁群寻找一次新解
            self.search_new_solution()
            # 更新信息素
            self.update_pheromone()
            # 保存当前迭代信息
            self.save_one_epoch()
            # 选择几次迭代结果输出信息素分布浓度
            if i in [1,5,10,15,20,25,30,99]:
                Painting.pheromone_plot_2d_list(self.pheromone_current, i)


    # 初始化所需数据
    def initialization(self):
        # 在生成初始信息素表的条件下，探索新解本身就属于一次迭代，且具备完全的随机性
        # 不必在该函数中给蚁群赋初值，在下一步的算法迭代中直接调用统一函数即可

        # 计算城市间距离
        for i in range(self.city_num):
            for j in range(i+1):
                if i!=j:
                    dis=math.sqrt( math.pow(self.city[i][0]-self.city[j][0],2)+
                                   math.pow(self.city[i][1]-self.city[j][1],2) )
                    self.city_graph[i][j]=int(dis)
                    self.city_graph[j][i] = int(dis)

        # 计算城市间可视度比重
        for i in range(self.city_num):
            for j in range(i+1):
                if i!=j:
                    self.city_visibility[i][j]=pow(1.0/self.city_graph[i][j],self.pheromone_b)
                    self.city_visibility[j][i]=self.city_visibility[i][j]

        # 设置初始信息素和概率权重表值
        for i in range(self.city_num):
            for j in range(self.city_num):
                # 从概率上防止自环出现
                if i!=j:
                    self.pheromone_current[i][j]=self.pheromone_initial

        # 路线选择概率权重表置为全1
        for i in range(self.city_num):
            for j in range(self.city_num):
                self.pheromone_probsbilistic[i][j]=1


    # 寻找一次新解
    def search_new_solution(self):
        # 临时保存新解（所有蚂蚁）
        ant_group_temp=[]
        # 遍历每一只蚂蚁
        for i in range(self.ant_num):
            # 临时保存新解（一只蚂蚁）
            ant_group_temp_one=[]
            # 调取城市序列,作为未访问城市节点集合（用于逻辑运算）
            city_list_unvisited=self.city_list.copy()
            # 随机选择一个点作为蚂蚁的出发点
            ant_group_temp_one.append( random.choice(city_list_unvisited) )
            # 新到访的序列一定在临时解的最后一个
            target_index=city_list_unvisited.index( ant_group_temp_one[-1] )
            # 更新未访问城市节点集合
            city_list_unvisited.pop(target_index)
            # 开始不断选择下一个访问城市，直到未访问城市为空
            while city_list_unvisited:
                # 定义函数来选择下一个访问城市，方便修改
                target=self.choose_next_city(ant_group_temp_one[-1],city_list_unvisited)
                # 更新未访问城市集合
                ant_group_temp_one.append(target)
                target_index=city_list_unvisited.index( target )
                city_list_unvisited.pop(target_index)

            # 完成一只蚂蚁的搜索后，保存进蚁群中
            ant_group_temp.append( ant_group_temp_one.copy() )

        # 把新解保存进全局变量中
        self.ant_group=ant_group_temp.copy()

        # 重新计算当前路线的长度
        for i in range(self.ant_num):
            self.ant_group_distance[i]=self.distance_calculate(self.ant_group[i])


    # 更新信息素（按顺序包括信息素更新表、信息素登记表、概率权重表）
    def update_pheromone(self):
        # 先计算信息素更新表
        # 遍历蚁群
        for i in range(self.ant_num):
            for j in range(self.city_num-1):
                a=self.ant_group[i][j]
                b=self.ant_group[i][j+1]
                # 计算本次迭代获取的新的信息素
                self.pheromone_new[a][b]+=self.pheromone_Q/self.ant_group_distance[i]

        # 计算信息素记录表（挥发系数*历史信息素+新增信息素）
        for i in range(self.city_num):
            for j in range(self.city_num):
                self.pheromone_current[i][j]=((1-self.pheromone_evaporation)*self.pheromone_current[i][j]
                                              +self.pheromone_new[i][j])

        # 更新概率权重表（为归一化时的值，即分子上的数值，真正的概率要在choose_next_city函数中才能计算）
        for i in range(self.ant_num):
            for j in range(self.ant_num):
                # 防止自环计算
                if i!=j:
                    self.pheromone_probsbilistic[i][j]=( pow(self.pheromone_current[i][j],self.pheromone_a)
                                                         *pow(1.0/self.city_graph[i][j],self.pheromone_b) )


    # 保存一次迭代的信息
    def save_one_epoch(self):
        # 找出当前蚁群最小路径长度
        ant_best_distance_epoch=min(self.ant_group_distance)
        target_ant=self.ant_group_distance.index(ant_best_distance_epoch)
        ant_best_epoch=self.ant_group[target_ant]

        # 更新历史最小和平均路径长度记录
        self.history_distance_min.append( ant_best_distance_epoch )
        self.history_distance_average.append(sum( self.ant_group_distance)/self.ant_num )

        # 比较历史最优解
        if ant_best_distance_epoch<self.ant_best_distance:
            self.ant_best_distance=ant_best_distance_epoch
            self.ant_best=ant_best_epoch.copy()


    # 计算各个城市间的距离
    def distance_city(self, city, num_city):
        for i in range(num_city):
            for j in range(num_city):
                if i != j:
                    dis = math.sqrt(math.pow(city[i][0] - city[j][0], 2) + math.pow(city[i][1] - city[j][1], 2))
                    self.city_grapf[i][j] = int(dis)
                    self.city_grapf[j][i] = int(dis)


    # 计算一个可行解的路径长度
    def distance_calculate(self,solution):
        distance=0
        for i in range(len(solution)-1):
            distance+=self.city_graph[solution[i]][solution[i+1]]
        distance+=self.city_graph[solution[-1]][solution[0]]
        return distance


    # 选择下一个要访问的城市（参数：当前所在城市，可选择的下一个城市；返回值：城市序号）
    def choose_next_city(self,location_now,choices_next):
        # 采用轮盘赌法进行选择
        pheromone_probsbilistic_sum=0
        wheel=[ 0 for _ in range(len(choices_next)) ]
        # 对概率权重进行归一化（从概率权重表中获取数值）
        for j in range(len(choices_next)):
            pheromone_probsbilistic_sum+=self.pheromone_probsbilistic[location_now][choices_next[j]]
            wheel[j]=pheromone_probsbilistic_sum

        # 计算累积
        for i in range(len(choices_next)):
            wheel[i]=wheel[i]/pheromone_probsbilistic_sum

        target=0
        choose=random.uniform(0,1.0)
        # 找到概率在轮盘上的落点
        while wheel[target]<choose:
            target=target+1

        return choices_next[target]


    # 返回最短路径和距离
    def best_result(self):
        return self.ant_best, self.ant_best_distance
