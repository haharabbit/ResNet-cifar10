from xml.parsers.expat import model

from utils.ResNet import resnet18
from utils.readData import read_data
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
from torch.utils.tensorboard import SummaryWriter
import shutil
import gc



def main():
        
    # ================== 超参数 ==================
    batch_size=64
    test_batch_size=32
    lr=0.0001
    num_epochs=50
    num_classes=10
    pic_path='./data'
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    gc.collect() #清理内存
    torch.cuda.empty_cache() #清空GPU缓存，释放显存

    # ================== 数据 ==================
    train_loader,valid_loader,_=read_data(batch_size=batch_size, test_batch_size=test_batch_size, pic_path=pic_path)
    
    # ================== 可视化 ==================
    shutil.rmtree('runs/resnet18-train-for-cifar10', ignore_errors=True) #删除之前的日志文件夹，避免与之前的训练日志混淆
    writer = SummaryWriter(log_dir="runs/resnet18-train-for-cifar10")

    # ================== 模型 ==================
    model = resnet18()
    # load pretrain weights
    model_weight_path = "wfiles\\resnet18-pre.pth"  #下载了预训练的模型
    assert os.path.exists(model_weight_path), "file {} does not exist.".format(model_weight_path)
    model.load_state_dict(torch.load(model_weight_path, weights_only=False,map_location='cpu'))

    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False) #修改第一层卷积层的参数，使其适应CIFAR-10数据集的输入图像大小（32x32），因为原来的ResNet是为ImageNet设计的，输入图像大小是224x224，所以第一层卷积层的参数是 kernel_size=7, stride=2, padding=3，这样会导致输入图像经过第一层卷积后变成16x16，信息损失较大。修改为 kernel_size=3, stride=1, padding=1，可以保持输入图像的大小不变，减少信息损失。
    model.maxpool = nn.Identity()#修改最大池化层为恒等映射，去掉这个层，因为CIFAR-10的图像已经很小了，经过这个层后会变得更小，信息损失较大。
    
    # change fc layer structure  改写了最后一个全连接层。
    # 因为Resnet是在ImageNet上训练的，分类数量是1000.不同的数据集类别的数量不同，所以要把out_features数量改为对应的分类数
    # #训练策略1：训练全部层,全部微调
    in_channel = model.fc.in_features
    model.fc = nn.Linear(in_channel, num_classes)
    model.to(device)
   
    #训练策略2：效果为冻结卷积层和BN层的参数，训练时不更新这些参数，只训练最后一层。这是典型的迁移学习(feature extractor) 模式。
    # for param in model.parameters():   
    #     param.requires_grad = False   
    # for param in model.fc.parameters(): #只训练最后一层，全连接层
    #     param.requires_grad = True
   

    # #训练策略3：冻结 backbone，解冻后微调
    # for param in model.parameters():
    #     param.requires_grad = False
    # for param in model.layer4.parameters(): #解冻最后一个残差块的参数，训练时更新这些参数，这样可以让模型更好地适应新的数据集。
    #     param.requires_grad = True
    # in_channel = model.fc.in_features
    # model.fc = nn.Linear(in_channel, num_classes)
    # model.to(device)  


    # ================== 损失函数 ==================
    criterion = nn.CrossEntropyLoss()

    # ================== 优化器 ==================
    # #从模型 model 的所有参数中，只取需要梯度更新的参数
    # #params = [p for p in model.parameters() if p.requires_grad]
    # params = [p for p in model.parameters() if p.requires_grad]
    # optimizer = optim.AdamW(params, lr=lr, weight_decay=0.0001,betas=(0.9, 0.999)) #AdamW优化器，weight_decay是权重衰减系数，momentum是动量系数 
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)


    #不同层设置不同学习率：给新层（conv1 和 fc）高学习率，给预训练好的中间层（layer1~4）低学习率。
    # 找出新层和旧层的参数
    new_params = list(model.conv1.parameters()) + list(model.fc.parameters())
    pretrained_params = [p for n, p in model.named_parameters() 
                     if "conv1" not in n and "fc" not in n]

    optimizer = optim.AdamW([
        {'params': pretrained_params, 'lr': 1e-5}, # 预训练层用极小的学习率
        {'params': new_params, 'lr': 1e-4}         # 新层用稍大的学习率
    ], weight_decay=1e-4)
  
    # ================== 训练 ==================
    save_path = "wfiles\\resnet18_cifar10.pth"
    train_steps = len(train_loader)
    best_acc = 0.0
    for epoch in range(num_epochs):
        
        # 训练集的模型 #
        training_loss = 0.0
        train_bar = tqdm(train_loader, file=sys.stdout)
        model.train()
        for step, data in enumerate(train_bar):
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            # 梯度清零
            optimizer.zero_grad()
            #forward前向传播
            outputs = model(images)
            #计算损失
            loss = criterion(outputs, labels)
            # 反向传播和优化
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) #梯度裁剪，防止梯度爆炸
            optimizer.step()

            # print statistics
            training_loss += loss.item()
            train_bar.desc = "train epoch[{}/{}] loss:{:.3f}".format(epoch + 1, num_epochs, loss)

            # # 计算准确率:但其实训练的时候不用计算准确率，因为训练的目的是让损失函数下降，准确率只是一个评估指标，计算准确率会增加训练的时间开销。
            # 通常在验证或测试阶段计算准确率更为常见。
            # _, predicted = outputs.max(1)
            # total += labels.size(0)
            # correct += predicted.eq(labels).sum().item()
        

        # ================== 验证 ==================
        model.eval()
        total_samples = 0
        correct_samples = 0
        val_accurate = 0.0
        with torch.no_grad():
            for val_data in valid_loader:
                val_images, val_labels = val_data
                val_images, val_labels = val_images.to(device), val_labels.to(device)
                outputs = model(val_images)
                #predict_y = torch.max(outputs, dim=1)[1]
                _, predict_y = torch.max(outputs, dim=1) #torch.max()函数返回输入张量中每行的最大值和对应的索引。dim=1表示在每行中寻找最大值，返回的predict_y是一个包含每行最大值索引的张量。这个索引就是模型预测的类别。
                correct_samples += torch.eq(predict_y, val_labels).sum().item()
                total_samples += len(val_labels)

        val_accurate = correct_samples / total_samples #计算每个epoch验证集上的准确率，len(valid_loader.dataset) 是验证集的总样本数
        print('[epoch {}] train_loss: {:.3f}  val_accuracy: {:.3f}%'.format(epoch + 1,training_loss / train_steps,val_accurate*100))
        
        #scheduler.step()#更新学习率，按照预设的学习率调整策略调整学习率，这里是余弦退火学习率调整策略。

        # ================== 保存模型 ==================
        if val_accurate > best_acc:
            best_acc = val_accurate
            torch.save(model.state_dict(), save_path) #把模型的参数保存到指定路径下

        # ================== 可视化 ==================
        writer.add_scalar("Loss/train", training_loss, epoch)
        writer.add_scalar("Validation Accuracy", val_accurate, epoch)
        writer.add_scalar("Learning Rate", optimizer.param_groups[0]['lr'], epoch)

        # 验证完一轮后，清理掉验证过程中产生的中间变量
        torch.cuda.empty_cache()

    print('Finished Training')
    print(model)


if __name__ == '__main__':
    main()