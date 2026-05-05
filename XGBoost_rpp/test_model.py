import pandas as pd
import numpy as np
import joblib
import warnings

warnings.filterwarnings('ignore')

# ===================== 基础配置 =====================
# 模型保存目录（需与训练代码中的MODEL_DIR一致）
MODEL_DIR = "./rice_models_final/"
# 核心特征（必须与训练时一致）
CORE_FEATURES = ["temp_max", "temp_min", "temp_ave", "rain", "humidity", "sun_time", "wind", "hpa"]


# ===================== 预测函数 =====================
def predict_rice_yield(variety, weather_features):
    """
    预测水稻产量
    :param variety: 水稻品种，可选 "中稻" 或 "晚稻"
    :param weather_features: 气象特征字典，格式：{"temp_max": 30, "temp_min": 22, ...}
    :return: 预测产量值
    """
    # 1. 校验输入
    if variety not in ["中稻", "晚稻"]:
        raise ValueError("品种只能是'中稻'或'晚稻'")

    # 2. 加载模型
    model_path = f"{MODEL_DIR}{variety}_xgboost_model.pkl"
    try:
        model_dict = joblib.load(model_path)
        model = model_dict["model"]
        scaler = model_dict.get("scaler")
        print(f"成功加载{variety}模型")
    except FileNotFoundError:
        raise FileNotFoundError(f"未找到{variety}模型文件，请检查路径：{model_path}")

    # 3. 准备输入数据
    # 按特征顺序整理输入
    input_data = []
    for feat in CORE_FEATURES:
        if feat not in weather_features:
            raise ValueError(f"缺少气象特征：{feat}")
        input_data.append(weather_features[feat])

    # 转换为数组
    X = np.array(input_data).reshape(1, -1)

    # 4. 特征标准化（如果有scaler）
    if scaler is not None:
        X_scaled = scaler.transform(X)
    else:
        X_scaled = X

    # 5. 预测产量
    yield_pred = model.predict(X_scaled)[0]
    # 确保产量非负
    yield_pred = max(round(yield_pred, 2), 0)

    return yield_pred


# ===================== 测试示例 =====================
if __name__ == "__main__":
    print("=" * 60)
    print("信阳水稻产量预测测试")
    print("=" * 60)

    # 示例1：中稻预测（基于信阳典型夏季气象数据）
    print("\n中稻产量预测（信阳7-9月典型气象）：")
    mid_rice_weather = {
        "temp_max": 32,  # 最高温度
        "temp_min": 24,  # 最低温度
        "temp_ave": 28,  # 平均温度
        "rain": 600,  # 季度总降雨量（mm）
        "humidity": 78,  # 平均湿度（%）
        "sun_time": 7.5,  # 平均日照时长（小时/天）
        "wind": 2.8,  # 平均风速（m/s）
        "hpa": 1005  # 平均气压（百帕）
    }
    mid_yield = predict_rice_yield("中稻", mid_rice_weather)
    print(f"输入气象特征：{mid_rice_weather}")
    print(f"预测中稻产量：{mid_yield} 斤/亩")

    # 示例2：晚稻预测（信阳10-12月典型气象）
    print("\n晚稻产量预测（信阳10-12月典型气象）：")
    late_rice_weather = {
        "temp_max": 28,  # 最高温度
        "temp_min": 18,  # 最低温度
        "temp_ave": 23,  # 平均温度
        "rain": 250,  # 季度总降雨量（mm）
        "humidity": 72,  # 平均湿度（%）
        "sun_time": 6.8,  # 平均日照时长（小时/天）
        "wind": 2.5,  # 平均风速（m/s）
        "hpa": 1010  # 平均气压（百帕）
    }
    late_yield = predict_rice_yield("晚稻", late_rice_weather)
    print(f"输入气象特征：{late_rice_weather}")
    print(f"预测晚稻产量：{late_yield} 斤/亩")

    # 示例3：自定义气象条件预测
    print("\n自定义气象条件预测（可修改以下参数）：")
    custom_weather = {
        "temp_max": 30,
        "temp_min": 22,
        "temp_ave": 26,
        "rain": 450,
        "humidity": 75,
        "sun_time": 7.0,
        "wind": 2.2,
        "hpa": 1008
    }
    custom_yield = predict_rice_yield("中稻", custom_weather)
    print(f"自定义气象特征：{custom_weather}")
    print(f"预测中稻产量：{custom_yield} 斤/亩")

    print("\n预测完成！可修改custom_weather中的参数测试不同气象条件下的产量")