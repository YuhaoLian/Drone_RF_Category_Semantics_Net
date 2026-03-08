import os
import time
import random
import warnings
from timeit import default_timer as timer

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import Data.DataLoader as DL
from model.model import get_model
from model.loss import MyLoss
from model.model_evaluation import model_evaluation
from src.logger_v1 import setup_logs


# ============================== warnings ==============================
warnings.filterwarnings("ignore", message="No positive class found in y_true")
warnings.filterwarnings("ignore", category=UserWarning)

run_name = "Drone_RF_Category_Semantics_Net" + time.strftime("-%Y-%m-%d_%H_%M_%S")
print(run_name)


# ============================== utils ==============================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def freeze_backbone(model, freeze=True):
    for param in model.features.parameters():
        param.requires_grad = not freeze


# ============================== train ==============================
def train_Net(
    model,
    device,
    train_loader,
    optimizer,
    epoch,
    logger,
    loss_f,
    log_interval,
    Embedding,
    Total_loss_List,
    class_number
):
    model.train()
    batch_idx = 1
    loss_total = 0.0
    total_Map = 0.0
    threshold = [0.5] * class_number

    for x_batch, label in tqdm(train_loader, desc=f"Train Epoch {epoch}", leave=False):
        x_batch = x_batch.float().to(device)
        label = label.float().to(device)

        optimizer.zero_grad()

        pre_label, logits = model(x_batch, Embedding)
        loss = loss_f(label, logits)

        ME = model_evaluation(pre_label, label, threshold, logger)
        Map, _ = ME.calculate_mAP(label, pre_label)

        loss.backward()
        optimizer.step()

        batch_size = x_batch.size(0)
        loss_total += loss.item() * batch_size
        total_Map += Map * batch_size

        if batch_idx % log_interval == 0:
            logger.info(
                "Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}\tmAP: {:.6f}".format(
                    epoch,
                    batch_idx * batch_size,
                    len(train_loader.dataset),
                    100.0 * batch_idx / len(train_loader),
                    loss.item(),
                    Map
                )
            )
        batch_idx += 1

    avg_loss = loss_total / len(train_loader.dataset)
    avg_map = total_Map / len(train_loader.dataset)

    Total_loss_List.append(avg_loss)
    print("Epoch {}: Loss: {:.4f} mAP: {:.4f}".format(epoch, avg_loss, avg_map))

    return Total_loss_List, avg_map


# ============================== validation ==============================
def validation_Net(model, device, data_loader, class_number, logger, loss_f, Embedding):
    logger.info("Starting Test Evaluation")
    model.eval()

    total_loss = 0.0
    total_Map = 0.0
    total_f1 = np.zeros(class_number, dtype=np.float64)
    total_r = np.zeros(class_number, dtype=np.float64)
    total_p = np.zeros(class_number, dtype=np.float64)
    total_ap = np.zeros(class_number, dtype=np.float64)
    threshold = [0.5] * class_number

    with torch.no_grad():
        for x_batch, label in tqdm(data_loader, desc="Validation", leave=False):
            x_batch = x_batch.float().to(device)
            label = label.float().to(device)

            pre_label, logits = model(x_batch, Embedding)
            loss = loss_f(label, logits)

            ME = model_evaluation(pre_label, label, threshold, logger)
            Map, ap = ME.calculate_mAP(label, pre_label, 1)
            _, best_f1s, best_recalls, best_precisions = ME.find_best_threshold(label, pre_label)

            batch_size = x_batch.size(0)

            total_loss += loss.item() * batch_size
            total_Map += Map * batch_size
            total_f1 += np.array(best_f1s) * batch_size
            total_r += np.array(best_recalls) * batch_size
            total_p += np.array(best_precisions) * batch_size
            total_ap += np.array(ap) * batch_size

    dataset_size = len(data_loader.dataset)

    total_loss /= dataset_size
    total_Map /= dataset_size
    total_f1 /= dataset_size
    total_r /= dataset_size
    total_p /= dataset_size
    total_ap /= dataset_size

    best_f1s_str = ', '.join([f'{x:.6f}' for x in total_f1])
    best_recalls_str = ', '.join([f'{x:.6f}' for x in total_r])
    best_precisions_str = ', '.join([f'{x:.6f}' for x in total_p])
    best_ap_str = ', '.join([f'{x:.6f}' for x in total_ap])

    logger.info(
        f'===> Test Set for Validation: Average loss: {total_loss:.8f}\n'
        f'best_f1s: {best_f1s_str}\n'
        f'best_recalls: {best_recalls_str}\n'
        f'best_precisions: {best_precisions_str}\n'
        f'best_ap: {best_ap_str}\n'
        f'mAP: {total_Map:.4f}\n'
    )

    return total_Map, total_loss, total_f1, total_r


# ============================== main train-valid ==============================
def Train_Valid(logging_dir, label_Embedding, class_number, lr, batch_size, interval, epochs, Embedding_dim):
    os.makedirs(logging_dir, exist_ok=True)

    global_timer = timer()
    logger = setup_logs(logging_dir, run_name)
    log_interval = 5

    logger.info('===> loading train, validation and eval dataset')

    # ------------------------------DATA LOADING---------------------------------#
    Train_Data = DL.MyDataset(
        path_txt='Data/Experiment1Setting/train.txt',
        class_num=class_number,
        size=224
    )
    Test_Data = DL.MyDataset(
        path_txt='Data/Experiment1Setting/test.txt',
        class_num=class_number,
        size=224
    )

    train_loader = DataLoader(
        dataset=Train_Data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0
    )
    test_loader = DataLoader(
        dataset=Test_Data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0
    )

    # ------------------------------DEVICE LOADING---------------------------------#
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('use_cuda is', device)

    # label embedding 只搬一次
    Embedding = torch.tensor(label_Embedding, dtype=torch.float32, device=device)

    # ------------------------------MODEL LOADING---------------------------------#
    Net = get_model(
        num_classes=class_number,
        weights='IMAGENET1K_V1',
        Embedding_dim=Embedding_dim
    ).to(device)

    optimizer = torch.optim.Adam(Net.parameters(), lr=lr, weight_decay=1e-4, eps=1e-9)
    criterion = MyLoss(margin=2, beta=0.01, gamma_neg=2, gamma_pos=0, clip=0.3)
    lr_scheduler_net = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.98)

    model_params = sum(p.numel() for p in Net.parameters() if p.requires_grad)
    logger.info('### Model summary below###\n {}\n'.format(str(Net)))
    logger.info('===> Model total parameter: {}\n'.format(model_params))

    Total_loss_List = []
    train_accs = []
    test_accs = []
    test_losses = []

    # ------------------------------START LEARNING---------------------------------#
    best_acc = 0.0
    best_epoch = -1

    for epoch in range(1, epochs + 1):
        epoch_timer = timer()

        if epoch <= 50:
            freeze_backbone(Net, freeze=True)
        else:
            freeze_backbone(Net, freeze=False)

        Total_loss_List, train_acc = train_Net(
            Net,
            device,
            train_loader,
            optimizer,
            epoch,
            logger,
            criterion,
            log_interval,
            Embedding,
            Total_loss_List,
            class_number
        )

        train_accs.append(train_acc)
        lr_scheduler_net.step()

        if epoch % interval == 0:
            print("----------------------Start Test Evaluation----------------------")

            test_map, test_loss, test_f1, test_r = validation_Net(
                Net,
                device,
                test_loader,
                class_number,
                logger,
                criterion,
                Embedding
            )

            test_accs.append(test_map)
            test_losses.append(test_loss)

            if test_map > best_acc:
                best_acc = test_map
                best_epoch = epoch
                torch.save(Net.state_dict(), os.path.join(logging_dir, f'best_model_{run_name}.pth'))
                logger.info(f'Best model updated at epoch {epoch}, best mAP = {best_acc:.6f}')

            print("----------------------Test Evaluation End----------------------")

        end_epoch_timer = timer()
        logger.info("#### End epoch {}/{}, elapsed time: {:.4f}s".format(
            epoch, epochs, end_epoch_timer - epoch_timer)
        )

    end_global_timer = timer()
    logger.info("################## Success #########################")
    logger.info("Best epoch: {}, Best mAP: {:.6f}".format(best_epoch, best_acc))
    logger.info("Total elapsed time: {:.4f}s".format(end_global_timer - global_timer))

    return best_acc


if __name__ == '__main__':
    set_seed(42)

    logging_dir = 'snapshot/'
    class_number = 11
    lr = 1e-4
    batch_size = 32
    interval = 10
    epochs = 100
    Embedding_dim = 300

    label_Embedding = np.load('Data/google-news-300-3Attribute-11label.npy')
    best_acc = Train_Valid(
        logging_dir,
        label_Embedding,
        class_number,
        lr,
        batch_size,
        interval,
        epochs,
        Embedding_dim
    )
    print("Best mAP:", best_acc)