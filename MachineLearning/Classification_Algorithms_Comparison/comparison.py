import matplotlib.pyplot as plt
import numpy as np

# 设置图表输出中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 准备数据
models = ['决策树', '集成学习——随机森林', '人工神经网络']
precision = [57.04, 95.83, 91.12]
recall = [41.85, 37.50, 83.70]
f_measure = [48.28, 53.90, 87.25]

# 2. 设置柱状图的位置
x = np.arange(len(models))  # 模型的标签位置 [0, 1, 2]
width = 0.25                # 每个柱子的宽度

# 3. 创建图表
fig, ax = plt.subplots(figsize=(10, 6))

# 绘制三组柱状图，调整 x 的位置让它们并排显示
rects1 = ax.bar(x - width, precision, width, label='Precision(精确率)', color='#4C72B0')
rects2 = ax.bar(x, recall, width, label='Recall(召回率)', color='#DD8452')
rects3 = ax.bar(x + width, f_measure, width, label='F-measure(F1得分)', color='#55A868')

# 4. 添加标签、标题和图例
ax.set_ylabel('得分 (%)', fontsize=12)
ax.set_title('三种模型在旅游套餐购买预测上的性能对比', fontsize=16, pad=15)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=14)
ax.legend(fontsize=11, loc='upper left')

# 设置Y轴的范围，让图表更美观
ax.set_ylim(0, 110)

# 5. 在柱子上显示具体数值
def autolabel(rects):
    # 在每个柱子顶部附加一个文本标签，显示其高度
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 垂直偏移3个点
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=12)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

# 添加水平网格线，方便对比数值
ax.yaxis.grid(True, linestyle='--', alpha=0.7)
ax.set_axisbelow(True)

# 调整布局并显示
fig.tight_layout()
plt.show()