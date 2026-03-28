"""
这个脚本的目的是在测试集上找到模型预测错误的图片，并将它们可视化出来。
每张图片的标题会显示它的实际类别和模型预测的类别，错误的标题会用红色显示以突出显示。
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os

# 导入你自己的模块
from utils.ResNet import resnet18
from utils.readData import read_data

# 设置中文字体（防止 matplotlib 显示乱码，如果是 Linux/Mac 可能需要修改）
plt.rcParams['font.sans-serif'] = ['SimHei'] # Windows 常用中文字体
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题

def main():
    # ================== 1. 超参数与配置 ==================
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_classes = 10
    num_to_visualize = 12  # 你想看多少张错误的图片？
    weights_path = "wfiles\\resnet18_cifar10.pth" # 确保路径正确
    pic_path = './data'

    # CIFAR-10 类别名称（必须按顺序）
    classes = [
        "飞机 (airplane)", "汽车 (automobile)", "鸟 (bird)", "猫 (cat)", "鹿 (deer)",
        "狗 (dog)", "蛙 (frog)", "马 (horse)", "船 (ship)", "卡车 (truck)"
    ]

    # 预处理时的标准化参数 (必须和训练时完全一致)
    # 如果你训练时用的是 ImageNet 的：
    norm_mean = np.array([0.485, 0.456, 0.406])
    norm_std = np.array([0.229, 0.224, 0.225])

    # ================== 2. 加载数据与模型 ==================
    # 预测不需要大的 batch size，设为 1 方便一张张挑
    _, _, test_loader = read_data(batch_size=1, test_batch_size=1, pic_path=pic_path)

    # 实例化并修改模型结构 (必须与训练时完全一致)
    model = resnet18(num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # 加载权重
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"找不到权重文件: {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()

    # ================== 3. 寻找错误样本 ==================
    print(f"正在测试集上寻找前 {num_to_visualize} 张预测错误的图片...")
    
    error_images = []
    error_true_labels = []
    error_pred_labels = []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            # 如果预测错误
            if predicted.item() != targets.item():
                # 将图片从 GPU 移到 CPU，存为 numpy
                # shape: [1, 3, 32, 32] -> [3, 32, 32]
                img_numpy = images.cpu().squeeze().numpy()
                
                error_images.append(img_numpy)
                error_true_labels.append(targets.item())
                error_pred_labels.append(predicted.item())

                # 找够了就退出
                if len(error_images) >= num_to_visualize:
                    break

    # ================== 4. 反标准化与可视化 ==================
    print("正在生成可视化图表...")
    
    # 计算画图的行数和列数 (比如 3行 4列 = 12张)
    cols = 4
    rows = (num_to_visualize + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten() # 将多维数组展平，方便循环

    for i in range(num_to_visualize):
        if i >= len(error_images):
            axes[i].axis('off') # 如果没找够，空白处不显示坐标轴
            continue

        # a. 图像转换：[C, H, W] -> [H, W, C] (matplotlib 需要)
        img = error_images[i].transpose((1, 2, 0))
        
        # b. 反标准化 (De-normalization)
        # 训练时公式：img_norm = (img - mean) / std
        # 反算公式：img = (img_norm * std) + mean
        img = img * norm_std + norm_mean
        
        # c. 裁剪值到 0-1 之间（防止反算后有轻微浮点误差超标）
        img = np.clip(img, 0, 1)

        # d. 画图
        axes[i].imshow(img)
        axes[i].axis('off') # 关闭坐标轴

        # e. 设置标题：显示实际和预测
        true_name = classes[error_true_labels[i]]
        pred_name = classes[error_pred_labels[i]]
        
        title_text = f"实际: {true_name}\n预测: {pred_name}"
        # 设置标题颜色为红色强调错误
        axes[i].set_title(title_text, color='red', fontsize=12)

    plt.tight_layout() # 自动调整布局，防止文字重叠
    print("可视化完成，正在显示...")
    plt.show()

if __name__ == '__main__':
    main()