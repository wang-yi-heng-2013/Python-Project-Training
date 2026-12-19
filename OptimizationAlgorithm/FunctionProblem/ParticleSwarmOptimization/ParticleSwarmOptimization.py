import math
import random
import Painting


class particleswarmoptimization:
    def __init__(self,function,boundary_x,boundary_y,target,
                 alpha=200,particle_num=30,
                 w=[1.0,0.5],c_1=[2.0,0.5],c_2=[2.0,0.5]):
        # 函数基本信息
        self.function=function      # 函数
        self.boundary_x=boundary_x      # x轴定义域
        self.boundary_y = boundary_y    # y轴定义域
        self.target=target    # 决定函数求最大值还是最小值

        # 算法所需参数
        self.alpha=alpha    # 迭代次数
        self.particle_num=particle_num  # 粒子数
        # 位置更新权重参数
        self.w=w
        self.c_1=c_1
        self.c_2=c_2

        # 粒子群
        self.particle_group=[ [None,None] for _ in range(self.particle_num) ]   # 粒子群坐标
        self.particle_values=[ None for _ in range(self.particle_num) ]     # 每一个粒子的函数值
        self.particle_group_speed = [[None, None] for _ in range(self.particle_num)]  # 每一个粒子的速度
        self.particle_group_best_history=[ [None,None] for _ in range(self.particle_num) ]  # 每一个粒子的历史最优记录坐标
        self.particle_values_best_history=[ None for _ in range(self.particle_num) ]    # 每一个粒子的历史最优记录函数值
        self.particle_group_best_one_now=[None, None]  # 最优粒子记录坐标
        self.particle_values_best_one_now=None  # 最优粒子记录函数值

        # 保存历史记录
        self.history_average_values=[]  # 粒子群历史平均函数值
        self.history_extrema_values=[]  # 粒子群历史最优函数值


    # 函数入口
    def start(self):
        # 生成初始值
        self.initialization()
        # 绘制初始粒子群分布图
        Painting.plot_particle_distribute(
            self.function,self.boundary_x,self.boundary_y,
            self.particle_group_best_one_now,self.particle_values_best_one_now,
            self.particle_group,self.particle_values,0)

        # 迭代
        for i in range(self.alpha):
            # 粒子群移动一次
            self.search_new_location()
            # 记录当前粒子群信息
            self.recordation()
            # 更新速度
            self.update_speed(i)

            # 绘制粒子群分布图
            if i in [5,10,15,20,50,100,199]:
                Painting.plot_particle_distribute(
                    self.function, self.boundary_x, self.boundary_y,
                    self.particle_group_best_one_now, self.particle_values_best_one_now,
                    self.particle_group, self.particle_values,i)


    # 初始化粒子群各参数值
    def initialization(self):
        # 粒子群随即分布到解空间中
        for i in range(self.particle_num):
            # x值
            self.particle_group[i][0]=(self.boundary_x[0]+
                                       random.random()*(self.boundary_x[1]-self.boundary_x[0]))
            # y值
            self.particle_group[i][1]=(self.boundary_y[0]+
                                       random.random()*(self.boundary_y[1]-self.boundary_y[0]))

        # 计算粒子群函数值
        for i in range(self.particle_num):
            self.particle_values[i]=self.function(self.particle_group[i][0],self.particle_group[i][1])

        # 获取速度初值
        for i in range(self.particle_num):
            # 初始速度设为1，方向随机（用极坐标法实现）
            theta=random.uniform(0,2*math.pi)
            self.particle_group_speed[i][0]=math.cos(theta)
            self.particle_group_speed[i][1]=math.sin(theta)

        # 保存每一个粒子最优记录
        for i in range(self.particle_num):
            # 初始随机分布粒子的最优历史记录就是当前所在位置
            self.particle_group_best_history[i]=self.particle_group[i].copy()
            self.particle_values_best_history[i]=self.particle_values[i]

        # 保存粒子群中最优记录
        # 根据target判断找最大值还是最小值
        if self.target=="min":
            self.particle_values_best_one_now=min(self.particle_values)
        elif self.target=="max":
            self.particle_values_best_one_now=max(self.particle_values)
        else:
            print("不知道要求什么值（最大/最小）！")

        best_index=self.particle_values.index(self.particle_values_best_one_now)
        self.particle_group_best_one_now=self.particle_group[best_index].copy()

        # 记录历史
        self.history_average_values.append( sum(self.particle_values)/self.particle_num )
        self.history_extrema_values.append( self.particle_values_best_one_now )


    # 粒子群寻找一次新解
    def search_new_location(self):
        # 遍历每一个粒子
        for i in range(self.particle_num):
            next_x=self.particle_group[i][0]+self.particle_group_speed[i][0]
            next_y=self.particle_group[i][1]+self.particle_group_speed[i][1]

            # 预先设定撞上边界后会反弹的概率
            r = 0
            if random.random() < 0.4:
                r = 0.1 * random.random()
            # 判断是否超出定义域
            if next_x<self.boundary_x[0]:
                next_x=self.boundary_x[0]+r
            elif next_x>self.boundary_x[1]:
                next_x=self.boundary_x[1]-r

            if next_y<self.boundary_y[0]:
                next_y=self.boundary_y[0]+r
            elif next_y>self.boundary_y[1]:
                next_y=self.boundary_y[1]-r

            # 更新粒子坐标
            self.particle_group[i][0]=next_x
            self.particle_group[i][1]=next_y

        # 更新粒子函数值
        for i in range(self.particle_num):
            self.particle_values[i] = self.function(self.particle_group[i][0], self.particle_group[i][1])


    # 更新速度及相关变量
    def recordation(self):
        # 更新每一个粒子的历史最优记录
        for i in range(self.particle_num):
            if self.target=="min":
                if self.particle_values[i]<self.particle_values_best_history[i]:
                    self.particle_group_best_history[i]=self.particle_group[i].copy()
                    self.particle_values_best_history[i]=self.particle_values[i]
            elif self.target=="max":
                if self.particle_values[i]>self.particle_values_best_history[i]:
                    self.particle_group_best_history[i]=self.particle_group[i].copy()
                    self.particle_values_best_history[i]=self.particle_values[i]
            else:
                print("不知道要求什么值（最大/最小）！")

        # 获取当前粒子最优点
        if self.target=="min":
            self.particle_values_best_one_now=min(self.particle_values)
        elif self.target=="max":
            self.particle_values_best_one_now=max(self.particle_values)
        else:
            print("不知道要求什么值（最大/最小）！")

        best_index=self.particle_values.index(self.particle_values_best_one_now)
        self.particle_group_best_one_now=self.particle_group[best_index].copy()

        # 记录历史
        self.history_average_values.append(sum(self.particle_values) / self.particle_num)
        self.history_extrema_values.append(self.particle_values_best_one_now)


    # 更新速度
    def update_speed(self,times):
        # 遍历每一个粒子的速度
        for i in range(self.particle_num):
            # 先求权重
            w=self.w[0]-(times/self.alpha)*(self.w[0]-self.w[1])
            c_1=self.c_1[0]-(times/self.alpha)*(self.c_1[0]-self.c_1[1])
            c_2=self.c_2[0]-(times/self.alpha)*(self.c_2[0]-self.c_2[1])
            # 获取随机因子
            r_1=random.random()
            r_2=random.random()
            # x轴方向上的速度
            self.particle_group_speed[i][0]=(
                    w*self.particle_group_speed[i][0]
                    +c_1*r_1*(self.particle_group_best_history[i][0]-self.particle_group[i][0])
                    +c_2*r_2*(self.particle_group_best_one_now[0]-self.particle_group[i][0]))
            # y轴方向上的速度
            self.particle_group_speed[i][1]=(
                    w*self.particle_group_speed[i][1]
                    +c_1*r_1*(self.particle_group_best_history[i][1]-self.particle_group[i][1])
                    +c_2*r_2*(self.particle_group_best_one_now[1]-self.particle_group[i][1]))


    # 返回最优结果
    def best_particle(self):
        return self.particle_group_best_one_now, self.particle_values_best_one_now
