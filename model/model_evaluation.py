import torch
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import hamming_loss
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import coverage_error
from sklearn.metrics import classification_report
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import multilabel_confusion_matrix



class model_evaluation():
    """
        用于模型评估的类，包含了多种多标签分类任务的评估指标计算方法
    """

    def __init__(self, pre_score, label, threshold, logger):
        """
        初始化函数

        :param pre_score: 模型预测的得分，形状通常为 (样本数量, 标签数量)
        :param label: 真实标签，形状通常为 (样本数量, 标签数量)
        :param threshold: 用于将预测得分转换为预测标签的阈值
        """

        self.pre_score = pre_score.cpu()
        self.label = label.cpu()
        self.threshold = threshold
        self.pre_label = torch.zeros(pre_score.shape[0], pre_score.shape[1])
        self.logger = logger

        for i in range(len(threshold)):
            self.pre_label[:,i] = torch.where(pre_score[:,i] > threshold[i], torch.tensor(1), torch.tensor(0)).cpu()    #自适应阈值
        ##self.pre_label = torch.where(pre_score > threshold, torch.tensor(1), torch.tensor(0)).cpu() 单阈值0.5

    def caculate_Subset_Accuracy(self):
        """
        计算子集准确率（Subset Accuracy）

        子集准确率要求预测的标签集合与真实标签集合完全相同才算正确预测一个样本

        :return: 子集准确率
        """
        subset_accuracy = accuracy_score(self.label, self.pre_label)
        return subset_accuracy

    def Accuracy(self):
        """
        计算所有样本的平均准确率

        对于每个样本，计算预测标签和真实标签的逻辑与（表示同时为真的部分）
        以及逻辑或（表示至少有一个为真的部分），然后用逻辑与的结果除以逻辑或的结果，
        最后对所有样本求平均得到该准确率的值

        :return: 准确率的值
        """

        count = 0
        for i in range(self.label.shape[0]):
            p = sum(np.logical_and(self.label[i], self.pre_label[i]))
            q = sum(np.logical_or(self.label[i], self.pre_label[i]))
            count += p / q
        return count / self.label.shape[0]


    def caculate_hamming_loss(self):
        """
        计算汉明损失（Hamming Loss）

        汉明损失衡量的是预测错误的标签数量占总标签数量的比例

        :return: 汉明损失的值
        """

        loss = hamming_loss(self.label, self.pre_label)
        return loss

    def caculate_average_precision(self):
        """
        计算平均精确率（Average Precision）

        :return: 平均精确率的值
        """

        AP = average_precision_score(self.label, self.pre_score, average='samples')
        return AP

    def caculate_roc_auc(self):
        """
        计算ROC AUC（Receiver Operating Characteristic Area Under the Curve）

        :return: ROC AUC的值
        """
        roc_auc = roc_auc_score(self.label, self.pre_score)
        return roc_auc

    def caculate_coverage_error(self):
        """
        计算覆盖误差（Coverage Error）

        :return: 覆盖误差的值
        """
        coverage_E = coverage_error(self.label, self.pre_score)
        return coverage_E

    def caculate_classification_report(self):
        """
        生成并打印分类报告（Classification Report）

        分类报告包含了每个类别的精确率、召回率、F1值等信息

        :return: 分类报告的内容
        """
        class_report = classification_report(self.label, self.pre_label)
        print(f"Classification Report:\n{class_report}")
        return class_report

    def caculate_best_classification_report(self):
        """
        生成并打印分类报告（Best_Classification Report）

        分类报告包含了每个类别的精确率、召回率、F1值等信息

        :return: 分类报告的内容
        """
        best_thresholds, best_f1s, best_recalls, best_precisions = self.find_best_threshold(self.label, self.pre_score)
        for i in range(len(best_thresholds)):
            self.pre_label[:, i] = torch.where(self.pre_score[:, i] >= best_thresholds[i], torch.tensor(1),
                                               torch.tensor(0)).cpu()  # 自适应阈值

        confusion_matrices = multilabel_confusion_matrix(self.label, self.pre_label)

        # 打印每个标签的混淆矩阵
        for i, cm in enumerate(confusion_matrices):
            self.logger.info(f"混淆矩阵 for label {i}:\n{cm}")
            # print(f"混淆矩阵 for label {i}:")
            # print(cm)

        # class_report = classification_report(self.label, self.pre_label)
        # self.logger.info(f"Classification Report:\n{class_report}")
        #print(f"Classification Report:\n{class_report}")
        return confusion_matrices


    def calculate_mAP(self, y_true, y_score, flag=0):
        y_true = y_true.cpu().detach().numpy()
        y_score = y_score.cpu().detach().numpy()
        n_classes = y_true.shape[1]
        mAP_value = 0
        AP = []
        for class_id in range(n_classes):
            precision, recall, _ = precision_recall_curve(y_true[:, class_id], y_score[:, class_id])
            # 使用梯形法则计算AP
            pr_auc = 0
            pr_auc = np.trapz(precision[::-1], recall[::-1])
            #print('%d 类的AP是 %f'%(class_id, pr_auc))
            if flag == 1:
                AP = AP + [pr_auc]
                #self.logger.info('{:d} 类的AP是:{:.6f}\n'.format(class_id, pr_auc))
            mAP_value += pr_auc
        mAP_value /= n_classes
        return mAP_value, AP

    def find_best_threshold(self, y_true, y_prob):
        """
        该函数用于找到使F1-score最大的阈值
        :param y_true: 真实标签，二维数组，形状为 (n_samples, n_classes)
        :param y_prob: 预测概率，二维数组，形状为 (n_samples, n_classes)
        :return: 使F1-score最大的阈值列表，每个元素对应一个类别，同时还有对应的F1、召回率、准确率列表
        """
        thresholds = np.arange(0, 1.01, 0.01)  # 从0到1，步长为0.01的阈值列表
        best_thresholds = []
        best_f1s = []
        best_recalls = []
        best_precisions = []
        for i in range(y_prob.shape[1]):  # 遍历每个类别
            best_f1 = 0
            best_threshold = 0
            for threshold in thresholds:  # 遍历每个阈值
                y_pred = (y_prob[:, i].detach().cpu().numpy() >= threshold).astype(int)
                f1 = f1_score(y_true[:, i].cpu().numpy(), y_pred)
                recall = recall_score(y_true[:, i].cpu().numpy(), y_pred)
                precision = precision_score(y_true[:, i].cpu().numpy(), y_pred)
                if f1 >= best_f1:
                    best_f1 = f1
                    best_threshold = threshold
                    best_recall = recall
                    best_precision = precision
            best_thresholds.append(best_threshold)
            best_f1s.append(best_f1)
            best_recalls.append(best_recall)
            best_precisions.append(best_precision)
        return best_thresholds, best_f1s, best_recalls, best_precisions

if __name__ == '__main__':
    num_samples = 100
    num_labels = 5

    y_pred_proba = np.array([
        [0.8, 0.1, 0.1],
        [0.3, 0.6, 0.1],
        [0.2, 0.3, 0.5],
        [0.7, 0.2, 0.1],
        [0.1, 0.4, 0.5]
    ])
    pre_score = torch.tensor(y_pred_proba).float()
    # 模拟真实标签，1表示属于该类别，0表示不属于
    y_true = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 1]
    ])
    label = torch.tensor(y_true).long()

    # 设置阈值，这里示例中使用0.5，可根据实际情况调整
    threshold = [0.5, 0.5, 0.5] ##自适应阈值

    # 创建model_evaluation实例
    evaluator = model_evaluation(pre_score, label, threshold)

    # 计算并打印各项评估指标
    print("Subset Accuracy:", evaluator.caculate_Subset_Accuracy())
    #print("Accuracy:", evaluator.Accuracy().data)
    print("Hamming Loss:", evaluator.caculate_hamming_loss())
    print("Average Precision:", evaluator.caculate_average_precision())
    print("ROC AUC:", evaluator.caculate_roc_auc())
    print("Coverage Error:", evaluator.caculate_coverage_error())
    evaluator.caculate_best_classification_report()
    print(evaluator.calculate_mAP(label, pre_score))