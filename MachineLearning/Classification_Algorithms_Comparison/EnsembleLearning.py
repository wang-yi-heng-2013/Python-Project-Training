import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier  # 导入随机森林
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

# 构建与训练随机森林模型
rf_model = RandomForestClassifier(
    n_estimators=200,   # 构建200棵决策树
    criterion='gini',   # 选用基尼系数
    max_depth=10,   # 设为10以防过拟合
    min_samples_split=5,    # 设置最小分裂样本数
    random_state=42,
    n_jobs=-1  # 使用所有CPU核心加速训练
)
rf_model.fit(X_train, y_train)

# 模型预测
y_pred = rf_model.predict(X_test)

# 性能评估
print("集成学习——随机森林:")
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

plt.title('旅游套餐购买预测——混淆矩阵(集成学习——随机森林)', fontsize=16, pad=15)
plt.xlabel('预测标签(Predicted Label)', fontsize=12)
plt.ylabel('真实标签(Actual Label)', fontsize=12)

# 设置坐标轴刻度标签
# 注意：为了匹配上面的布局，X轴顺序是 已购买(1) -> 未购买(0)
# Y轴顺序是 已购买(1) -> 未购买(0)
plt.xticks(ticks=[0.5, 1.5], labels=['已购买(1)', '未购买(0)'], fontsize=11)
plt.yticks(ticks=[0.5, 1.5], labels=['已购买(1)', '未购买(0)'], fontsize=11, rotation=0)

plt.tight_layout()
plt.show()


# 特征重要性分析
feature_importances = pd.DataFrame({
    'Feature': X_encoded.columns,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

# 绘制前10个最重要的特征
plt.figure(figsize=(10, 6))
ax = sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importances.head(10),
    palette='viridis',
    hue='Feature',
    legend=False,
)

# 在条形图末端显示具体数值，并调整大小
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', fontsize=10, padding=3)

plt.title('前10个最重要的特征(集成学习——随机森林)', fontsize=14)
plt.xlabel('重要性得分', fontsize=12)
plt.ylabel('特征名称', fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=13)

plt.tight_layout()
plt.show()