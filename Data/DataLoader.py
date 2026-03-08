import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import cv2

class MyDataset(Dataset):
    def __init__(self, path_txt, class_num, size = 512):
        super(MyDataset, self).__init__()
        fh = open(path_txt, 'r')
        lines = fh.readlines()
        data = [[0 for _ in range(0)] for _ in range(len(lines))]
        idx = 0
        for line in lines:
            label = [0] * class_num
            line = line.strip('\n')     ##去除回车
            line = line.rstrip()        ##去除末尾空白字符
            words = line.split(',')
            data[idx].append(words[0])
            word = words[1].split('+')
            for w in word:
                label[int(w) - 1] = 1

            label = torch.tensor(label)
            data[idx].append(label)
            idx += 1

        self.data = data
        self.size = size

    def __getitem__(self, index):
        path, label = self.data[index]
        x = np.load(path + '.npy')
        sampled_array = x

        # x to tensor
        x = torch.FloatTensor(sampled_array).permute(2,0,1)
        return x, label

    def __len__(self):
        return len(self.data)




