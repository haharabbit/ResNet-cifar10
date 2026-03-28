import torch.nn as nn
import torch


class BasicBlock(nn.Module):#定义残差结构，对应18层和34层的残差结构
    expansion = 1
    #对应残差结构当中，主分支采用的卷积层个数有没有发生变化，在18层和34层的网络中，每个残差结构第一层和第二层卷积核的个数都是一样的。
    # 但在50层的网络，残差结构中第三层的卷积核个数是第一层和第二层的四倍

    def __init__(self, in_channel, out_channel, stride=1, downsample=None, **kwargs):
        #构造函数，定义残差结构所需要的一系列层结构。
        """
        in_channel:输入特征矩阵的深度
        out_channel:输出特征矩阵的深度，对应于残差模块中，卷积核的个数（注意不是维度，是个数）
        stride:步距，默认设置为1
        downsample:下采样参数，对应结构图中虚线的残差连接形式（conv3/4/5_x,它们的第一层都是虚线的残差结构，因为每一层第一个残差结构都有降维的作用，如56->28
        BasicBlock既要拥有实线的功能又要有虚线的功能，所以这个下采样功能，对应着skip connection这个1*1卷积层
        """
        super(BasicBlock, self).__init__()
        #定义第一层卷积层
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        #stride=1的时候，对应着实线的残差结构。因为步距为1的时候，卷积不会改变特征矩阵的高和宽
        #bias设置为false，使用BN时，不用设置bias
        self.bn1 = nn.BatchNorm2d(out_channel) #第一个BN层
        self.relu = nn.ReLU() #激活函数，定义一次就行，因为里面没有参数需要训练
        #定义第二层卷积层，实线或虚线对应的残差结构，主线中第二层卷积层它的步距都为1
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel,
                               kernel_size=3, stride=1, padding=1, bias=False)
        #第二层卷积层的inchannel等于第一层卷积层所输出的特征矩阵的深度。out_channels参数是设置卷积核个数，同样为out_channel
        self.bn2 = nn.BatchNorm2d(out_channel) #第二个BN层
        self.downsample = downsample  #定义下采样方法，默认是等于None的


    def forward(self, x): #定义正向传播过程
        identity = x  #将输入x赋值给skip connection/恒等映射那个分支
        #进行判断，如果下采样函数等于None，也就是没有输入下采样函数，那么就对应实线的残差结构，那就可以跳过这个部分
        #如果传入的下采样函数不为None，那么就将输入特征矩阵x输入到下采样函数中，得到skip connection/恒等映射那个分支的输出
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        #这里没有激活函数了，要相加之后再激活

        out += identity
        out = self.relu(out)

        return out  #残差结构的最终输出



class Bottleneck(nn.Module):#定义残差结构，对应50层、101层和152层的残差结构
    """
    注意：原论文中，在虚线残差结构的主分支上，第一个1x1卷积层的步距是2，第二个3x3卷积层步距是1。
    但在pytorch官方实现过程中是第一个1x1卷积层的步距是1，第二个3x3卷积层步距是2，
    这么做的好处是能够在top1上提升大概0.5%的准确率。
    可参考Resnet v1.5 https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch
    """
    expansion = 4
    #因为这个参数所对应的，就是残差结构所使用卷积核的变化。在50层、101层和152层所对应的残差结构当中，第三层卷积层个数是第一层/第二次卷积层个数的4倍

    #定义各个层
    def __init__(self, in_channel, out_channel, stride=1, downsample=None,
                 groups=1, width_per_group=64):
        #out_channel：对应的是第一层和第二层的卷积和个数
        super(Bottleneck, self).__init__()

        width = int(out_channel * (width_per_group / 64.)) * groups

        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=width,
                               kernel_size=1, stride=1, bias=False)  # squeeze channels
        #不论是实线还是虚线的残差结构，它第一层卷积层步距都为1，所以kernel_size=1, stride=1
        #通过第一层卷积层，特征矩阵的宽和高不会变
        self.bn1 = nn.BatchNorm2d(width)
        # -----------------------------------------
        self.conv2 = nn.Conv2d(in_channels=width, out_channels=width, groups=groups,
                               kernel_size=3, stride=stride, bias=False, padding=1)
        self.bn2 = nn.BatchNorm2d(width)
        #第二层卷积层：实线对应残差结构stride=1，而虚线对应的残差结构步距stride=2，所以这里是个传入的参数，默认是等于1的
        # -----------------------------------------
        #第三层卷积层，不管是实线还是虚线stride都为1，但是卷积核个数等于前两层的4倍，所以要乘self.expansion
        self.conv3 = nn.Conv2d(in_channels=width, out_channels=out_channel*self.expansion,
                               kernel_size=1, stride=1, bias=False)  # unsqueeze channels
        self.bn3 = nn.BatchNorm2d(out_channel*self.expansion) #输入特征矩阵的深度，就是第三层卷积层输出的特征矩阵的深度
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x): #定义正向传播过程
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module): #定义整个网络的框架
    def __init__(self,
                 block,
                 blocks_num,
                 num_classes=1000,
                 include_top=True,
                 groups=1,
                 width_per_group=64):
        """
        block:传入对应的残差结构，会根据我们定义不同的层结构，传入不同的block。比如使用34层的网络结构，传入的就是BasicBlock
        blocks_num:使用残差结构的数量，是一个列表参数。比如使用34层的网络结构，block_num为[3,4,6,3].
        num_classes=1000:训练集的分类个数
        include_top=True:为了方便以后能够在resnet网络的基础上去搭建更复杂的网络，默认为True
        groups=1:
        width_per_group=64:
        """
        super(ResNet, self).__init__()
        self.include_top = include_top
        self.in_channel = 64 #输入特征矩阵的深度，这里的in_channel对应的是通过max_pooling之后所得到的特征矩阵的深度。无论是多少层的网络结构，输出的深度都是64。

        self.groups = groups
        self.width_per_group = width_per_group
        # -----------------------------------------
        self.conv1 = nn.Conv2d(3, self.in_channel, kernel_size=7, stride=2,
                               padding=3, bias=False) #对应表格中Conv1 7*7的卷积层。输入特征矩阵的深度就是RGB图像，就是3.卷积层使用的卷积核个数是64，也就是in_channel这个参数。
        self.bn1 = nn.BatchNorm2d(self.in_channel) #BN，它的参数是Conv1所输出的特征矩阵的深度
        self.relu = nn.ReLU(inplace=True)
        # -----------------------------------------
        #定义最大池化下采样层，大小为3*3，stride=2，为了让输出特征矩阵的h和w缩减一半，所以padding设置为1
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # -----------------------------------------
        #接下来定义残差模块
        self.layer1 = self._make_layer(block, 64, blocks_num[0])  #conv2_x,是通过make_layer函数生成的
        self.layer2 = self._make_layer(block, 128, blocks_num[1], stride=2) #conv3_x
        self.layer3 = self._make_layer(block, 256, blocks_num[2], stride=2) #conv4_x
        self.layer4 = self._make_layer(block, 512, blocks_num[3], stride=2) #conv5_x

        if self.include_top:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # output size = (1, 1)
            #平均池化下采样层
            self.fc = nn.Linear(512 * block.expansion, num_classes)
            #全连接层：它所输入的节点个数，也就是通过平均池化下采样层之后所得到特征矩阵展平之后的节点个数。由于通过平均池化下采样层之后，得到的特征矩阵的宽和高都为1了，展平之后的节点个数就是特征矩阵的深度了。
            #对于18层和34层，通过conv5_x所对应的一系列残差结构之后，输出的特征矩阵深度为512，此时block.expansion=1；对于深层而言，所输出的特征矩阵的深度为2048，也就是512*4，正好此时block.expansion=4

        for m in self.modules():  #对卷积层进行一个初始化操作
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _make_layer(self, block, channel, block_num, stride=1):
        """
        block:定义的残差模块类型，是BasicBlock还是Bottleneck
        channel:残差结构中卷积层所使用卷积核的个数，这个值对应着第一层的卷积核个数，不管网络结构是多少层的：所有conv2_x第一层都是64个，conv3_x是128个，conv4_x是256个，conv5_x是512个
        block_num:该层一共包含了多少个残差结构。对于34层的网络结构而言，conv2_x所对应的一系列残差结构一共有3个，conv3_x一共有4个，conv4_x一共有6个，conv5_x一共有3个
        stride=1:传入进来的参数
        """
        downsample = None
        #①判断stride是否等于1，对于第一层即conv2_x层来说，没有stride，默认为1
        #②self.in_channel=64，判断它是否等于传入进来的channel * block.expansion。对于18和34层网络而言，他们的expansion=1，所以它们两个是相等的。判断语句不满足，所以18层和34层会跳过这个if语句
        #但是对于50层、101层和152层的网络来说，在它的conv2_x层所对应的一系列残差结构的第一层，其实也是个虚线的残差结构，但是它只需要调整特征矩阵的深度，而高度和宽度是不需要调整的。但是conv3_x、conv4_x、conv5_x所对应的第一个虚线残差结构，
        #它们不仅要对特征矩阵的深度进行调整，还要对高度和宽度进行调整，要缩减为原来的一半。
        #对于50层、101层和152层而言，满足self.in_channel != channel * block.expansion表达式，所以会进入到判断语句当中，生成下采样函数。它们的conv2_x层对应的虚线残差结构只需要调整深度，所以stride默认为1(本身这一层也没有传进来stride值），kernel_size也为1，所以高和宽不会发生任何变化。
        #输入特征矩阵的深度为self.in_channel，也就是64；输出特征矩阵的深度就是channel * block.expansion即channel*4，即shortcut connection分支上的卷积核是1*1的，卷积核的个数是第一个卷积层的卷积核个数的4倍（128--->512)

        if stride != 1 or self.in_channel != channel * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel, channel * block.expansion, kernel_size=1, stride=stride, bias=False),#定义虚线的功能
                nn.BatchNorm2d(channel * block.expansion))

        layers = [] #定义一个空列表
        #将第一层残差结构添加进去：此处是构建conv？_x所对应的一系列残差结构的第一个残差结构
        layers.append(block(self.in_channel,  #输入特征矩阵的深度
                            channel, #残差结构所对应的主分支上的第一个卷积层的卷积核个数
                            downsample=downsample, #下采样函数。对于18层和34层的网络函数，由于downsample=None，所以它对应的是实线的残差结构；但对于50层、101层和152层的网络结构而言，它的下采样函数是刚才定义好的，将特征矩阵的深度翻4倍，高和宽不变，这里所对应的就是虚线残差结构。
                            stride=stride,  #对于layer1而言，stride=1，所以这个3*3卷积核和shortcut connection的步距都为1，所以是把维度扩大了4倍，高和宽是没有发生变化的
                            groups=self.groups,
                            width_per_group=self.width_per_group))
        self.in_channel = channel * block.expansion #特征矩阵已经通过了第一层残差结构，对于18层和34层来说，通过了第一层残差结构之后，深度没有发生变化，深度还是64；
        #但是对于50层、101层和152层来说，输入深度是64，输出深度变为了256，所以这里要×4，变成了256

        for _ in range(1, block_num):   #通过一个循环，把剩下一系列实线残差架构，给压入进去。从残差模块的第二层开始，都变成实线的
            layers.append(block(self.in_channel, #输入特征矩阵的深度
                                channel, #残差结构主分支上的第一个卷积层的卷积核个数
                                groups=self.groups,
                                width_per_group=self.width_per_group))

        return nn.Sequential(*layers) #将layers列表转换为非关键字参数的形式，传入到nn.Sequential函数。传入进去之后，Sequential函数会将刚才定义的一系列层结构组合在一起，并将它返回，得到了layer1……；依此类推

    def forward(self, x): #正向传播过程
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        if self.include_top:
            x = self.avgpool(x)
            x = torch.flatten(x, 1) #进行展平处理
            x = self.fc(x)

        return x



def resnet18(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet18-5c106cde.pth
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, include_top=include_top)


def resnet34(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet34-333f7ec4.pth
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet50(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet50-19c8e357.pth
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet101(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet101-5d3b4d8f.pth
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, include_top=include_top)

def resnet152(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet152-394f9c45.pth
    return ResNet(Bottleneck, [3, 8, 36, 3], num_classes=num_classes, include_top=include_top)


def resnext50_32x4d(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnext50_32x4d-7cdf4587.pth
    groups = 32
    width_per_group = 4
    return ResNet(Bottleneck, [3, 4, 6, 3],
                  num_classes=num_classes,
                  include_top=include_top,
                  groups=groups,
                  width_per_group=width_per_group)


def resnext101_32x8d(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnext101_32x8d-8ba56ff5.pth
    groups = 32
    width_per_group = 8
    return ResNet(Bottleneck, [3, 4, 23, 3],
                  num_classes=num_classes,
                  include_top=include_top,
                  groups=groups,
                  width_per_group=width_per_group)
