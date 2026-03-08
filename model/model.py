import torch
import torch.nn as nn
from torch.nn import Parameter
    #train.py为这个引入 本文件引入为from util import *
import torchvision.models as models
from torch.nn.functional import batch_norm, sigmoid
import matplotlib.pyplot as plt



class SemanticDecouple(nn.Module):
    """
    Semantic-Special Feature #低秩非线性池化
    """
    def __init__(self,
                 num_classes,
                 feature_dim,
                 semantic_dim,
                 intermediary_dim=1024):
        super(SemanticDecouple, self).__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.semantic_dim = semantic_dim
        self.intermediary_dim = intermediary_dim

        self.feature_trans = nn.Linear(self.feature_dim,
                                       self.intermediary_dim,
                                       bias=False)
        self.semantic_trans = nn.Linear(self.semantic_dim,
                                        self.intermediary_dim,
                                        bias=False)
        self.joint_trans = nn.Linear(self.intermediary_dim,
                                     self.intermediary_dim)

    def forward(self, global_feature, semantic_feature):
        """
        :param global_feature:  N*d
        :param semantic_feature:  C*k
        :return: N*C*d'
        """
        (n, d) = global_feature.shape #全局特征 n:batch_size
        (c, k) = semantic_feature.shape #标签语义特征
        global_trans_feature = self.feature_trans(global_feature)   #线性层  batch_size * 1024
        semantic_trans_feature = self.semantic_trans(semantic_feature)  #线性层    batch_size * 1024
        global_trans_feature = global_trans_feature.unsqueeze(0).repeat(
            c, 1, 1).transpose(0, 1)        # 重复c遍：batch_size * 1024 -> batch_size * c * 1024
        semantic_trans_feature = semantic_trans_feature.unsqueeze(0).repeat(
            n, 1, 1)    # 重复batch_size遍 c * 1024 -> batch_size * c * 1024
        joint_trans_feature = torch.mul(
            global_trans_feature,
            semantic_trans_feature).contiguous().view(n * c, -1)    #哈达玛内积 (batch_size * c) * 1024
        semantic_special_feature = self.joint_trans(
            torch.tanh(joint_trans_feature)).contiguous().view(n, c, -1)    #tanh激活函数 + 最后的线性层
        return semantic_special_feature

class Model(nn.Module):
    def __init__(self,
                 model,
                 num_classes,
                 Embedding_dim=300):
        super(Model, self).__init__()
        self.features = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        )
        self.num_classes = num_classes
        self.pooling = nn.MaxPool2d(7, 7)

        self.conv1 = nn.Conv1d(Embedding_dim,512,1)
        self.bn1 = nn.BatchNorm1d(512)
        self.relu = nn.LeakyReLU(0.2)


        # Semantic-special feature generation module
        self.semantic_special = SemanticDecouple(num_classes=self.num_classes,
                                                 feature_dim=512,  #输入全局特征的维度
                                                 semantic_dim=Embedding_dim,
                                                 intermediary_dim=512) #其中的线性层输出特征的维度

        self.conv2 = nn.Conv1d(512,1,1)
        # pre label module
        self.sigmoid = nn.Sigmoid()


    def forward(self, features, inp):
        #全局知识获取
        features = self.features(features)
        features = self.pooling(features)
        features = features.contiguous().view(features.size(0), -1)

        #标签依赖关系建模
        x = self.conv1(inp.unsqueeze(2))  # (c, k)词嵌入
        semantic_features = self.bn1(x).view(self.num_classes, 512)


        semantic_special_features = self.semantic_special(features,
                                                          inp)  # (n, c, d') 低秩非线性池化 (batch_size, class_num, d')
        logits = self.conv2(semantic_special_features.transpose(1, 2)).squeeze(1)
        pre_label = sigmoid(logits)

        return pre_label, logits


def get_model(num_classes, weights='IMAGENET1K_V1', Embedding_dim=300):
    model = models.resnet18(weights=weights)
    return Model(model,
                 num_classes,
                 Embedding_dim=Embedding_dim)

