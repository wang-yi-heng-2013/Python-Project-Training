import math
import random

# 遗传算法求解TSP问题
class geneticalgorithm:
    def __init__(self,city,solution_num=30,
                 times_generation=1600,generation_probability=0.2,mutation_probability=0.05):
        # 城市基本数据
        self.city = city  # 保存各个城市的坐标
        self.city_num = len(self.city)  # 获得城市数量
        self.city_grapf = [[0] * self.city_num for _ in range(self.city_num)]  # 保存城市间距离的无向图

        # 保存解和需要记录的数据
        self.solution_num=solution_num  # 种群的数量
        self.gene_length=self.city_num  # 一个解的列表长度
        self.generation_group=[ [0]*self.gene_length for _ in range(solution_num) ] # 保存每一代种群
        self.generation_best=[]    # 保存遗传过程中出现过的的最优解序列
        self.fitness_best=0 # 保存对应最优解序列的路径长度
        self.fitness_max=[]    # 保存每一代的最大适应度
        self.fitness_average=[]    # 保存每一代的平均适应度
        self.fitness_group=[ 0 for _ in range(solution_num) ] # 保存种群中每个个体的适应度值

        # 算法所需参数
        self.times_generation=times_generation  # 遗传代数
        self.generation_probability=generation_probability  # 交叉概率
        self.mutation_probability=mutation_probability  # 变异概率
        self.elite_num=1  # 引入精英保留数量，固定为1
        self.tournament_k=3  # 引入锦标赛规模，固定为3


    # 算法入口
    def start(self):
        # 获得城市间距离的无向图
        self.distance_city(self.city, self.city_num)
        # 调用初始化方法
        self.initialize()

        # 开始迭代
        for times in range(self.times_generation):
            # 选择可以作为父代遗传给下一代的个体
            self.choose_group()
            # 调用获取下一代的方法，即遗传和变异
            self.group_genetic()
            # 更新适应度值，以及获取需要的解
            self.fitness_update()


    # 计算各个城市间的距离
    def distance_city(self, city, num_city):
        # 采用对称赋值，避免重复计算，主对角线不参与计算，值为0
        for i in range(num_city):
            # 跳过对角线上的元素
            for j in range(i+1, num_city):
                dis = math.sqrt( math.pow(city[i][0]-city[j][0],2)+math.pow(city[i][1]-city[j][1],2) )
                # 保留两位小数
                d = round(dis, 2)
                self.city_grapf[i][j] = d
                self.city_grapf[j][i] = d


    # 获取初始解
    def initialize(self):
        # 先将每个个体从0开始按序号顺序遍历
        for i in range(self.solution_num):
            for j in range(self.gene_length):
                self.generation_group[i][j]=j

        # 打乱每一个个体的城市序列（即基因）
        for i in range(self.solution_num):
            random.shuffle(self.generation_group[i])

        # 更新适应度值，以及相应的解
        self.fitness_update()


    # 获取当前种群的适应度值，并更新相应的解
    def fitness_update(self):
        # 更新种群中每一个个体的适应度值
        for i in range(self.solution_num):
            # 将每一个个体作为参数传入函数计算
            self.fitness_group[i]=self.fitness_calculation(self.generation_group[i])

        # 保存当前的最大适应度和平均适应度
        fitness_max_now=max(self.fitness_group)
        self.fitness_max.append(fitness_max_now)
        self.fitness_average.append( (sum(self.fitness_group))/self.solution_num )

        # 判断是否需要更新最优解
        if fitness_max_now>self.fitness_best :
            self.fitness_best=fitness_max_now
            id=self.fitness_group.index(fitness_max_now)
            self.generation_best=self.generation_group[id].copy()


    # 单独定义计算适应度值的方法，便于在求(最大/最小)值时能及时调整
    def fitness_calculation(self,solution):
        # 调用方法计算该遍历顺序所需路径
        distance=self.distance_calculate(solution)
        # 适应度值改为1/distance^2，拉大个体差异，让较优个体更容易被选上
        fitness=1.0/(distance**2)
        return fitness


    # 通过城市列表计算路径
    def distance_calculate(self, solution):
        distance = 0
        for i in range(len(solution)-1):
            distance += self.city_grapf[solution[i]][solution[i+1]]
        distance += self.city_grapf[solution[-1]][solution[0]]
        return distance


    # 选择父本种群
    def choose_group(self):
        # 临时保存父本种群
        generation_group_temp = [None] * self.solution_num

        # 锦标赛选择法
        for i in range(self.solution_num):
            # 随机选tournament_k个个体
            candidates = random.sample(range(self.solution_num), self.tournament_k)
            # 取适应度最高的作为父本
            best_idx = max(candidates, key=lambda idx: self.fitness_group[idx])
            generation_group_temp[i] = self.generation_group[best_idx].copy()

        # 选择完成后，让父本取代当前种群
        self.generation_group = generation_group_temp


    # 定义遗传方法
    def group_genetic(self):
        # 精英保留，保存当前最优的elite_num个个体
        order = sorted(range(self.solution_num),
                       key=lambda i: self.fitness_group[i], reverse=True)
        elites = [self.generation_group[i].copy() for i in order[:self.elite_num]]

        # 遗传过程，相邻个体以generation_probability概率概率发生一次顺序交叉，并引入父子竞争
        new_group = []
        for i in range(0, self.solution_num-1, 2):
            p1 = self.generation_group[i]
            p2 = self.generation_group[i+1]
            if random.random() < self.generation_probability:
                # 调用顺序交叉
                c1, c2 = self.order_crossover(p1,p2)
                # 父子竞争，从两个父代和两个子代中取较优的两个进入下一代
                candidates = [p1, p2, c1, c2]
                candidates.sort(key=lambda j: self.fitness_calculation(j), reverse=True)
                new_group.append(candidates[0].copy())
                new_group.append(candidates[1].copy())
            else:
                new_group.append(p1.copy())
                new_group.append(p2.copy())

        # 种群中个体数量为奇数时，最后一个不参与交叉
        if self.solution_num % 2 == 1:
            new_group.append(self.generation_group[-1].copy())

        # 变异过程，每个个体以mutation_probability概率概率发生一次变异，采用混合交换与逆转
        for i in range(self.solution_num):
            if random.random() < self.mutation_probability:
                # 选择变异方式
                if random.random() < 0.5:
                    self.swap_mutation(new_group[i])
                else:
                    self.inversion_mutation(new_group[i])

        # 精英覆盖，把精英放回新种群尾部
        for k in range(self.elite_num):
            new_group[self.solution_num - 1 - k] = elites[k]

        self.generation_group = new_group


    # 顺序交叉
    def order_crossover(self, p1, p2):
        n = self.city_num
        a, b = sorted(random.sample(range(n),2))
        c1 = [None for _ in range(n)]
        c2 = [None for _ in range(n)]

        # 先把交叉的片段放进子代
        c1[a:b+1] = p1[a:b+1]
        c2[a:b+1] = p2[a:b+1]

        # 顺序遍历父代，把不涉及交叉的片段依次放进子代中，且不影响原有顺序
        for child,parent in [(c1,p2),(c2,p1)]:
            pos=(b+1)%n
            for k in range(n):
                city = parent[(b+1+k)%n]
                if city not in child:
                    child[pos] = city
                    pos = (pos+1)%n

        return c1,c2


    # 交换变异
    def swap_mutation(self, solution):
        # 随机选择需要交换的两个片段
        i,j = random.sample(range(len(solution)),2)
        # 不用中间变量，直接交换
        solution[i],solution[j] = solution[j],solution[i]


    # 逆转变异
    def inversion_mutation(self, solution):
        # 随机选择需要逆转的片段的起始和结束位置
        i, j = sorted(random.sample(range(len(solution)),2))
        # 调用reversed方法进行逆转
        solution[i:j+1] = reversed(solution[i:j+1])


    # 返回最优解及其坐标
    def result_max(self):
        # 计算最优解序列的路径
        distance_best=self.distance_calculate(self.generation_best)
        return self.generation_best,distance_best
