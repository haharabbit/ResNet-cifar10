from utils.ResNet import resnet18
from utils.readData import read_data
import torch
import torch.nn as nn
import os
from torch.utils.tensorboard import SummaryWriter
import shutil


def main():
    
    # ================== 超参数 ==================
    batch_size=64
    test_batch_size=128 
    num_classes=10
    pic_path='./data'
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    # ================== 数据 ==================
    _, _,test_loader =read_data(batch_size=batch_size, test_batch_size=test_batch_size, pic_path=pic_path)

    # ================== 可视化 ==================
    shutil.rmtree('runs/predict', ignore_errors=True) #删除之前的日志文件夹，避免与之前的训练日志混淆
    writer = SummaryWriter("runs/predict")

    # ================== 加载模型 ==================
    model = resnet18(num_classes=num_classes)
    # 修改 conv1 
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    # 修改 maxpool
    model.maxpool = nn.Identity()
    # 修改全连接层
    model.fc = nn.Linear(model.fc.in_features, 10)


    # load model weights
    weights_path = "wfiles\\resnet18_cifar10.pth"       
    assert os.path.exists(weights_path), "file: '{}' dose not exist.".format(weights_path)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.to(device)

    # ================== 预测 ===================
    total_samples = 0
    correct_samples = 0
    overall_acc = 0.0
    model.eval()
    with torch.no_grad():
        # predict class
        for step,data in enumerate(test_loader):
            images, targets = data
            images = images.to(device)
            targets = targets.to(device)
            #前向传播：通过向模型传递参数来计算预测输出
            outputs = model(images)
            #将预测结果转换为类别标签
            _, predicted = torch.max(outputs, 1)  #predicted.shape = [batch_size],表示每张图的预测类别 index。
            #将预测与真实标签进行比较，统计正确分类的样本数和总样本数
            correct_tensor = predicted.eq(targets.data.view_as(predicted))
            #计算预测结果与真实标签是否相等，并生成布尔张量。如果相等，则对应位置的值为True，否则为False。
            #targets.shape = [batch_size] 真实标签
            #targets.data.view_as(predicted)：targets.data → 取 tensor 本体；view_as(predicted) → reshape 成和 predicted 一样的 shape
            #predicted.eq(...):逐元素比较：举例predicted = [3, 1, 5, 2]，targets  = [3, 0, 5, 2]。得到correct_tensor = [True, False, True, True]，是一个布尔张量
            total_samples += len(targets)  #统计总的样本数
            for i in correct_tensor:
                if i:
                    correct_samples += 1   #统计正确的个数
            
            #correct_samples += predicted.eq(targets).sum().item()
            
            # ================== 可视化每个batch的准确率 ==================
            batch_acc = correct_tensor.sum().item() / len(targets)
            writer.add_scalar('Batch Accuracy', batch_acc, step)  #记录每个batch的准确率到 TensorBoard 中，step 是 x 轴的值，表示当前的训练步骤或 epoch。

        # ================== 输出总的准确率 ==================
        overall_acc = correct_samples / total_samples
        print("Test Accuracy: {:.2f}%".format(100. * overall_acc))
        


    
if __name__ == '__main__':
    main()