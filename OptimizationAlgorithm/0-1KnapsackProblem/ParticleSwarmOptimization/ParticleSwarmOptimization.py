import math
import random

# 针对0-1背包问题设计的粒子群算法模型
class particleswarmoptimization_knapsack:
    def __init__(self, values, volumes, capacity,alpha=100, particle_num=30,
                 w=[1.0,0.5], c_1=[2.0,1.0], c_2=[2.0,1.0]):
        # 背包问题基本信息
        self.values=values        # 物品价值列表
        self.weights=volumes      # 物品体积列表
        self.capacity=capacity    # 背包容量
        self.item_num=len(values) # 物品数量（即解的维度）

        # 算法所需参数
        self.alpha=alpha                  # 迭代次数
        self.particle_num=particle_num    # 粒子数
        # 权重参数
        self.w=w
        self.c_1=c_1
        self.c_2=c_2

        # 粒子群（粒子的位置是一个长度为item_num的0/1列表）
        self.particle_group=[[0 for _ in range(self.item_num)] for _ in range(self.particle_num)]
        self.particle_values=[None for _ in range(self.particle_num)]       # 每一个粒子的函数值（总价值）
        # 粒子的速度是连续值列表，用于Sigmoid映射出取1的概率
        self.particle_group_speed=[[0.0 for _ in range(self.item_num)] for _ in range(self.particle_num)]
        self.particle_group_best_history=[[0 for _ in range(self.item_num)] for _ in range(self.particle_num)]  # 每一个粒子的历史最优解
        self.particle_values_best_history=[None for _ in range(self.particle_num)]  # 每一个粒子的历史最优函数值
        self.particle_group_best_one_now=[0 for _ in range(self.item_num)]  # 最优粒子记录解
        self.particle_values_best_one_now=None                              # 最优粒子记录函数值

        # 保存历史记录
        self.history_average_values=[]   # 粒子群历史平均函数值
        self.history_extrema_values=[]   # 粒子群历史最优函数值


    # 函数入口
    def start(self):
        # 生成初始值
        self.initialization()

        # 迭代
        for i in range(self.alpha):
            # 粒子群移动一次
            self.search_new_location()
            # 记录当前粒子群信息
            self.recordation()
            # 更新速度
            self.update_speed(i)


    # 计算某个解对应的背包总价值（若超重则给出惩罚值）
    def evaluate(self,solution):
        total_weight=0
        total_value=0
        for i in range(self.item_num):
            if solution[i]==1 :
                total_weight+=self.weights[i]
                total_value+=self.values[i]
        # 超重时用有限制的惩罚
        if total_weight>self.capacity:
            return 0
        return total_value


    # 初始化粒子群各参数值
    def initialization(self):
        # 粒子群随机分布到解空间中（即随机取0或1）
        for i in range(self.particle_num):
            for j in range(self.item_num):
                self.particle_group[i][j]=random.randint(0,1)

        # 计算粒子群函数值
        for i in range(self.particle_num):
            self.particle_values[i]=self.evaluate(self.particle_group[i])

        # 获取速度初值,初始化为[-1,1]内的随机浮点数
        for i in range(self.particle_num):
            for j in range(self.item_num):
                self.particle_group_speed[i][j]=random.uniform(-1, 1)

        # 保存每一个粒子最优记录
        for i in range(self.particle_num):
            # 初始随机分布粒子的最优历史记录就是当前所在位置
            self.particle_group_best_history[i]=self.particle_group[i].copy()
            self.particle_values_best_history[i]=self.particle_values[i]

        # 保存粒子群中最优记录
        self.particle_values_best_one_now=max(self.particle_values)
        best_index=self.particle_values.index(self.particle_values_best_one_now)
        self.particle_group_best_one_now=self.particle_group[best_index].copy()

        # 记录历史
        self.history_average_values.append(sum(self.particle_values)/self.particle_num)
        self.history_extrema_values.append(self.particle_values_best_one_now)


    # 粒子群寻找一次新解
    def search_new_location(self):
        # 遍历每一个粒子
        for i in range(self.particle_num):
            # 遍历解向量每一维
            for j in range(self.item_num):
                # 用Sigmoid将连续速度映射为取1的概率，再随机决定0/1
                prob=1.0/(1.0+math.exp(-self.particle_group_speed[i][j]))
                self.particle_group[i][j]= 1 if random.random()<prob else 0

        # 更新粒子函数值
        for i in range(self.particle_num):
            self.particle_values[i]=self.evaluate(self.particle_group[i])


    # 更新速度及相关变量
    def recordation(self):
        # 更新每一个粒子的历史最优记录
        for i in range(self.particle_num):
            if self.particle_values[i]>self.particle_values_best_history[i]:
                self.particle_group_best_history[i]=self.particle_group[i].copy()
                self.particle_values_best_history[i]=self.particle_values[i]

        # 获取当前粒子最优点
        self.particle_values_best_one_now = max(self.particle_values)
        best_index = self.particle_values.index(self.particle_values_best_one_now)
        self.particle_group_best_one_now = self.particle_group[best_index].copy()

        # 记录历史
        self.history_average_values.append(sum(self.particle_values)/self.particle_num)
        self.history_extrema_values.append(self.particle_values_best_one_now)


    # 更新速度
    def update_speed(self,times):
        # 遍历每一个粒子的速度
        for i in range(self.particle_num):
            # 先求权重
            w=self.w[0]-(times/self.alpha)*(self.w[0]-self.w[1])
            c_1=self.c_1[0]-(times/self.alpha)*(self.c_1[0]-self.c_1[1])
            c_2=self.c_2[0]-(times/self.alpha)*(self.c_2[0]-self.c_2[1])
            # 生成随机因子
            r_1=random.random()
            r_2=random.random()

            # 遍历解向量每一维更新速度
            for j in range(self.item_num):
                # 更新速度
                v=(w*self.particle_group_speed[i][j]
                   +c_1*r_1*(self.particle_group_best_history[i][j]-self.particle_group[i][j])
                   +c_2*r_2*(self.particle_group_best_one_now[j]-self.particle_group[i][j]))
                # 限制速度
                self.particle_group_speed[i][j]=max(min(v,4.0),-4.0)


    # 返回最优结果
    def best_particle(self):
        return self.particle_group_best_one_now,self.particle_values_best_one_now
