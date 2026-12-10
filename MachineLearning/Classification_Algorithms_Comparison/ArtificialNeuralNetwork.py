import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier  # 导入人工神经网络
from sklearn.preprocessing import StandardScaler     # 导入标准化工具
from sklearn.impute import SimpleImputer            # 导入缺失值填充工具
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 设置图表输出中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取数据
df = pd.read_csv('tour_package.csv')

# 数据预处理
# 删除编号，保留有效特征
df = df.drop(columns=['CustomerID'])

# 分离特征和目标变量
X = df.drop(columns=['ProdTaken'])
y = df['ProdTaken']

# 对类别型特征进行独热编码
X_encoded = pd.get_dummies(X, drop_first=True)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y)

# 处理缺失值
# 神经网络不接受缺失值，使用中位数进行填充
imputer = SimpleImputer(strategy='median')
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# 特征标准化
# 神经网络受数值尺度影响大，必须做标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# 构建与训练人工神经网络模型
mlp_model = MLPClassifier(
    # (100, 50)表示有两个隐藏层，分别有100和50个神经元
    hidden_layer_sizes=(100, 50),
    activation='relu',      # 激活函数
    solver='adam',      # 优化器，决定如何更新网络权重
    alpha=0.01,     # 通过L2正则化防过拟合
    max_iter=500,   # 设置最大迭代次数，防止迭代次数不够报错
    random_state=42
)
mlp_model.fit(X_train_scaled, y_train)

# 模型预测
y_pred = mlp_model.predict(X_test_scaled)

# 性能评估
print("人工神经网络:")
print("=== 模型准确率(Accuracy) ===")
print(f"{accuracy_score(y_test, y_pred):.4f}\n")

print("=== 分类报告(Classification Report) ===")
print(classification_report(y_test, y_pred))


# 混淆矩阵可视化
cm = confusion_matrix(y_test, y_pred)
# ravel() 展平后的顺序是: [TN, FP, FN, TP]
tn, fp, fn, tp = cm.ravel()

# 构建混淆矩阵标签
custom_cm = np.array([
    [tp, fn],
    [fp, tn]
])

# 构建对应的文字标签矩阵
group_names = [
    [f"真正例(TP)\n{tp}", f"假负例(FN)\n{fn}"],
    [f"假正例(FP)\n{fp}", f"真负例(TN)\n{tn}"]
]
labels = np.asarray(group_names)

plt.figure(figsize=(8, 6))
sns.heatmap(
    custom_cm,          # 使用重新排列的矩阵数据
    annot=labels,       # 使用自定义的文字标签
    fmt='',             # 因为annot是字符串，这里留空
    cmap=ListedColormap(['#e3f2fd']),
    cbar=False,         # 隐藏颜色条
    square=True,        # 保证格子是正方形
    linewidths=1,       # 格子分割线
    linecolor='gray',
    annot_kws={"size":16}
)

plt.title('旅游套餐购买预测——混淆矩阵 (人工神经网络)', fontsize=16, pad=15)
plt.xlabel('预测标签(Predicted Label)', fontsize=12)
plt.ylabel('真实标签(Actual Label)', fontsize=12)

# 设置坐标轴刻度标签
# 注意：为了匹配上面的布局，X轴顺序是 已购买(1) -> 未购买(0)
# Y轴顺序是 已购买(1) -> 未购买(0)
plt.xticks(ticks=[0.5, 1.5], labels=['已购买(1)', '未购买(0)'], fontsize=11)
plt.yticks(ticks=[0.5, 1.5], labels=['已购买(1)', '未购买(0)'], fontsize=11, rotation=0)

plt.tight_layout()
plt.show()