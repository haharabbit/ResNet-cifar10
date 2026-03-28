import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np


def read_data(batch_size=64,test_batch_size=32, valid_size=0.2,num_works=0,pic_path='./data'):
    """
    batch_size: Number of loaded drawings per batch
    test_batch_size: Number of loaded drawings per batch for testing
    valid_size: Percentage of training set to use as validation
    num_workers: Number of subprocesses to use for data loading
    pic_path: The path of the pictures
    """
    #数据预处理和增强：解决过拟合问题，增强模型的泛化能力
    transforms_train = transforms.Compose([
    #transforms.Resize((224,224)),
    #ResNet18 原生是为了处理224*224 的大图设计的，而 CIFAR-10 的图片只有32*32,如果直接喂进CIFAR-10的图片，模型的表现会很差，因为输入图像太小了，Resnet18刚开始是一个7×7的卷积和3×3最大池化层，意味着，图片还没进入真正的残差块（Residual Blocks），就已经被压缩成了8×8。等到经过 4 组残差块后，特征图大小变成了1×1。 
    #绝大部分空间特征在第一层就被“卷”没了  
    #解决方案1：修改ResNet18的第一层卷积层和最大池化层，使其适应CIFAR-10数据集的输入图像大小（32x32）。修改为 kernel_size=3, stride=1, padding=1，可以保持输入图像的大小不变，减少信息损失。去掉最大池化层，因为CIFAR-10的图像已经很小了，经过这个层后会变得更小，信息损失较大。
    #解决方案2：将CIFAR-10的图片放大到224*224，但是这样会增加计算量，训练时间也会增加。
    # #transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(),  # 图像一半的概率翻转，一半的概率不翻转
    transforms.RandomCrop(32, padding=4),  # 先四周填充0，再把图像随机裁剪成32x32
    transforms.ToTensor(),  # 转换为张量
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # 标准化RGB每层的归一化用到的均值和方差
    ])

    transforms_test = transforms.Compose([
    #transforms.Resize(256),
    #transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    #加载训练集和测试集
    train_data = torchvision.datasets.CIFAR10(root=pic_path, train=True, transform=transforms_train, download=True)
    valid_data = torchvision.datasets.CIFAR10(root=pic_path, train=True, transform=transforms_test, download=True)
    test_data = torchvision.datasets.CIFAR10(root=pic_path, train=False, transform=transforms_test, download=True)
    #预处理一致性：predict.py 中的 data_transform 必须与验证集的 Transform 逻辑严格保持一致（比如 Resize 大小、Normalize 的均值和方差），否则预测准确率会大幅下降。

    #划分训练集和验证集
    num_train = len(train_data)
    indices = list(range(num_train))  #随机打乱索引
    #random indices
    np.random.shuffle(indices)
    #the rdtio of the valid set
    split = int(np.floor(valid_size * num_train))
    #divide the indices into two parts:train_idx and valid_idx
    train_idx, valid_idx = indices[split:], indices[:split]

    #无放回地按照给定的索引列表采样样本元素，这样验证集和数据集不会有重复的样本
    train_sampler = torch.utils.data.SubsetRandomSampler(train_idx)
    valid_sampler = torch.utils.data.SubsetRandomSampler(valid_idx)

    #创建数据加载器
    train_loader = DataLoader(train_data, batch_size=batch_size, sampler=train_sampler,num_workers=num_works)
    valid_loader = DataLoader(valid_data, batch_size=batch_size, sampler=valid_sampler,num_workers=num_works)
    test_loader = DataLoader(test_data, batch_size=test_batch_size, num_workers=num_works)

    return train_loader, valid_loader, test_loader