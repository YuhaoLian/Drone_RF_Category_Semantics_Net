import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from model.aslloss import AsymmetricLossOptimized


class MyLoss(nn.Module):
    def __init__(self, margin, beta, gamma_neg=2, gamma_pos=1, clip=0.1):
        super(MyLoss, self).__init__()
        print(margin)
        print(beta)
        self.margin = margin
        self.beta = beta
        self.aslloss = AsymmetricLossOptimized(gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=clip)

    def forward(self, gt_label, pre_label):
        classification_loss = self.aslloss(pre_label, gt_label)
        return classification_loss

