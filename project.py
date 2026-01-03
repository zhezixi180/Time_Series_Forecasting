import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

plt.rcParams["axes.unicode_minus"] = False

csv_filename = "prices.csv"
if not os.path.exists(csv_filename):
    print(f"检测到目录下没有 {csv_filename}，正在生成模拟数据以供演示...")
    np.random.seed(42)
    mock_data = np.random.randn(7, 500).cumsum(axis=1) + 400
    pd.DataFrame(mock_data).to_csv(csv_filename, header=False, index=False)
    print("模拟数据已生成。\n")
else:
    print(f"使用现有的 {csv_filename} 文件。\n")

print("=== 开始任务 1: Lorenz 系统预测 ===")

def lorenz(t, xyz):
    x, y, z = xyz
    s, r, b = 10, 28, 8/3.
    return [s * (y - x), x * (r - z) - y, x * y - b * z]

a, b_time = 0, 40
t = np.linspace(a, b_time, 4000)

sol = solve_ivp(lorenz, [a, b_time], [1, 1, 1], t_eval=t)
data_lorenz = sol.y.T

window_size = 7
X_lorenz, y_lorenz = [], []

for i in range(window_size, len(data_lorenz)):
    feature_x = data_lorenz[i - window_size:i, 0]
    feature_y = data_lorenz[i - window_size:i, 1]
    features = np.concatenate([feature_x, feature_y])
    target = data_lorenz[i, 2]
    X_lorenz.append(features)
    y_lorenz.append(target)

X_lorenz = np.array(X_lorenz)
y_lorenz = np.array(y_lorenz)

split_idx = 3000
train_limit = split_idx - window_size
X_train_L = X_lorenz[:train_limit]
y_train_L = y_lorenz[:train_limit]
X_test_L = X_lorenz[train_limit:]
y_test_L = y_lorenz[train_limit:]

model_lorenz = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model_lorenz.fit(X_train_L, y_train_L)
y_pred_L = model_lorenz.predict(X_test_L)

mse_L = mean_squared_error(y_test_L, y_pred_L)
print(f"Lorenz 模型测试集 MSE: {mse_L:.4f}")

plt.figure(figsize=(12, 5))
plt.plot(t[split_idx:], y_test_L, label="True z", alpha=0.75, linewidth=1)
plt.plot(t[split_idx:], y_pred_L, label="Predicted z", alpha=0.85, linestyle="--", linewidth=1)
plt.title(f"Lorenz System Z Prediction (MSE: {mse_L:.4f})")
plt.legend()
plt.xlabel("Time")
plt.ylabel("Z Value")

save_name_1 = "lorenz_prediction.png"
plt.savefig(save_name_1, dpi=300)
print(f"图片已保存: {save_name_1}")
plt.close()

print("\n=== 开始任务 2: 股票价格预测 ===")

df = pd.read_csv(csv_filename, header=None)

if df.shape[0] < df.shape[1]:
    df = df.T
data_stocks = df.values.astype(float)

def create_stock_dataset(data, target_stock_idx, input_stock_indices, window, horizon=1):
    X, y, y_naive = [], [], []
    if len(data) < window + horizon:
        return np.array(X), np.array(y), np.array(y_naive)

    for i in range(window, len(data) - horizon + 1):
        features = data[i - window:i, input_stock_indices].flatten()
        target = data[i + horizon - 1, target_stock_idx]
        naive_pred = data[i - 1, target_stock_idx]
        X.append(features)
        y.append(target)
        y_naive.append(naive_pred)

    return np.array(X), np.array(y), np.array(y_naive)

def train_evaluate_save(X, y, y_naive, title_desc, filename):
    TEST_RATIO = 0.2
    n_train = int(len(X) * (1 - TEST_RATIO))

    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]
    naive_test = y_naive[n_train:]

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    mae_naive = mean_absolute_error(y_test, naive_test)
    mse_naive = mean_squared_error(y_test, naive_test)

    print(f"[{title_desc}] Model  MAE: {mae:.4f} | MSE: {mse:.4f}")
    print(f"[{title_desc}] Naive  MAE: {mae_naive:.4f} | MSE: {mse_naive:.4f}")

    residuals = y_test - y_pred
    std_dev = np.std(residuals)
    upper = y_pred + 2 * std_dev
    lower = y_pred - 2 * std_dev

    plt.figure(figsize=(10, 6))
    plt.plot(y_test, label="Actual Price", color="black", alpha=0.65)
    plt.plot(y_pred, label="Predicted Price (RF)", color="blue", alpha=0.85, linestyle="--")
    plt.plot(naive_test, label="Naive (Last Value)", color="gray", alpha=0.85, linestyle=":")

    plt.fill_between(
        range(len(y_pred)), lower, upper,
        color="blue", alpha=0.15,
        label=f"95% Empirical CI (±{2*std_dev:.2f})"
    )

    plt.title(f"Stock Prediction: {title_desc}\nModel MAE: {mae:.2f} | Naive MAE: {mae_naive:.2f}")
    plt.xlabel("Time Steps (Test Set)")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.savefig(filename, dpi=300)
    print(f"图片已保存: {filename}")
    plt.close()

    scatter_name = filename.replace(".png", "_scatter.png")
    plt.figure(figsize=(6.6, 6))
    plt.scatter(y_test, y_pred, alpha=0.35, s=18)

    lo = min(np.min(y_test), np.min(y_pred))
    hi = max(np.max(y_test), np.max(y_pred))
    plt.plot([lo, hi], [lo, hi], linestyle="--")

    plt.title(f"Scatter: {title_desc}\nMAE={mae:.2f}")
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.grid(True, alpha=0.3)

    plt.savefig(scatter_name, dpi=300)
    print(f"图片已保存: {scatter_name}")
    plt.close()

    return {
        "mae_model": float(mae),
        "mse_model": float(mse),
        "mae_naive": float(mae_naive),
        "mse_naive": float(mse_naive),
        "ci_pm_2std": float(2 * std_dev),
        "n_train": int(n_train),
        "n_test": int(len(y_test))
    }

WINDOW = 10
HORIZON = 1
target_idx = 6

print("\nProcessing Model 1...")
X1, y1, y1_naive = create_stock_dataset(data_stocks, target_idx, [0, 1, 2, 3, 4, 5], WINDOW, HORIZON)
res1 = train_evaluate_save(X1, y1, y1_naive, "Input Stocks 1-6", "stock_pred_input_1-6.png")

print("Processing Model 2...")
X2, y2, y2_naive = create_stock_dataset(data_stocks, target_idx, [6], WINDOW, HORIZON)
res2 = train_evaluate_save(X2, y2, y2_naive, "Input Stock 7 Only", "stock_pred_input_7_only.png")

print("Processing Model 3...")
X3, y3, y3_naive = create_stock_dataset(data_stocks, target_idx, [0, 1, 2, 3, 4, 5, 6], WINDOW, HORIZON)
res3 = train_evaluate_save(X3, y3, y3_naive, "Input All 7 Stocks", "stock_pred_input_all.png")

print("\n=== 汇总（便于写报告）===")
print("Model1:", res1)
print("Model2:", res2)
print("Model3:", res3)

print("\n所有任务完成，图片已保存在当前目录下。")
