      
import gc
import torch as th
import pickle
import random
import numpy as np
import time

from keras.losses import mean_squared_error, mean_absolute_error
from matplotlib import pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem
# from model_abiliation import DTIModelWithoutBatching as TWIRLS
# from human_model_abiliation_all import DTIHGAT, DTITAG, DTISAGE
# from model_abiliation_resNet import DTISAGE
# from model_abiliation_resNet import DTISAGEun
from human_model_abiliation_3Ddist2D_3D2D_y import DTITAG
# from human_model_abiliation_3dPoint import DTITAG
from torch.optim.lr_scheduler import StepLR
import torch
# from model import DTIModelWithoutBatching, DTIModelWithoutProteinSequence, DTIModel, RMDL
from tqdm import tqdm
from dgl import batch, unbatch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, precision_recall_curve, \
    average_precision_score, f1_score, auc, recall_score, precision_score
# gpu = 0
# device = th.device(gpu if th.cuda.is_available() else "cpu")
device = th.device("cpu")
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
atomType = {'C': 1, 'H': 2, 'O': 3, 'N': 4, 'S': 5, 'Li': 6, 'Mg': 7, 'F': 8, 'K': 9, 'Al': 10, 'Cl': 11,
                         'Au': 12, 'Ca': 13, 'Hg': 14, 'Na': 15, 'P': 16, 'Ti': 17, 'Br': 18}

def get_roce(predList, targetList, roceRate):
    p = sum(targetList)
    n = len(targetList) - p
    predList = [[index, x] for index, x in enumerate(predList)]
    predList = sorted(predList, key=lambda x:x[1], reverse=True)
    tp1 = 0
    fp1 = 0
    maxIndexs = []
    for x in predList:
        if(targetList[x[0]] == 1):
            tp1 += 1
        else:
            fp1 += 1
            if(fp1>((roceRate*n)/100)):
                break
    roce = (tp1*n)/(p*fp1)
    return roce

#with open("train_new_dude_balanced_all2_active.pkl", "rb") as fp:
#    active = pickle.load(fp)0

#with open("train_new_dude_balanced_all2_decoy.pkl", "rb") as fp:
#    inactive = pickle.load(fp)


# data_list.append(data)

print("load_done")
#random_selector = np.random.randint(len(inactive) - len(active))
#a = int(len(inactive) / (len(active)))
#ds = active + inactive
# with open("human_part_test913_mypc.pkl", 'rb') as fp:
with open("Metz_train_0705.pkl", 'rb') as fp:#human_3Ddist3D_train.pkl
    ds = pickle.load(fp)
# with open("human_3Ddist3D_train0411.pkl", 'rb') as fp1:#human_3Ddist3D_train.pkl
#     ds1 = pickle.load(fp1)
# ds = ds + ds1
# random.shuffle(ds)

X = [i[0] for i in ds]
y = [i[1] for i in ds]
# random.shuffle(active)
# random.shuffle(inactive)
#
# X_inactive = [i[0] for i in inactive]
# y_inactive = [i[1][0] for i in inactive]

#with open("test_new_dude_all_active_none_pdb.pkl", "rb") as fp:
#    active = pickle.load(fp)

#with open("test_new_dude_all_decoy_none_pdb.pkl", "rb") as fp:
#    inactive = pickle.load(fp)
#
#ds_test = active + inactive
#random.shuffle(ds_test)
# with open("human_part_test913_mypc.pkl", 'rb') as fp:
with open("Metz_test_0705.pkl", 'rb') as fp:
    ds_test = pickle.load(fp)
#
X_test = [i[0] for i in ds_test]
y_test = [i[1] for i in ds_test]

# with open("human_part_test913_mypc.pkl", 'rb') as fp:
# with open("human_3Ddist3D_val0410.pkl", 'rb') as fp:
with open("Metz_val_0705.pkl", 'rb') as fp:
    ds_val = pickle.load(fp)

X_val = [i[0] for i in ds_val]
y_val = [i[1] for i in ds_val]


# out = []
#
# for item in X:
#     x = [0]
#     x[0] = item[2]
#
#
#     out.append(x[0][1:1022])

#ds_all = ds + ds_test + ds_val
#random.shuffle(ds_all)
#ds = ds_all[0:int(len(ds_all)*0.8)]
#ds_val = ds_all[int(len(ds_all)*0.8): int(len(ds_all)*0.9)]
#ds_test = ds_all[int(len(ds_all)*0.9): int(len(ds_all))]
#X = [i[0] for i in ds]
#y = [i[1][0] for i in ds]
#X_val = [i[0] for i in ds_val]
#y_val = [i[1][0] for i in ds_val]
#X_test = [i[0] for i in ds_test]
#y_test = [i[1][0] for i in ds_test]
model = DTITAG()
# model = DTISAGE()
# model = DTISAGEun()
# model = DTIHGAT()
#model.load_state_dict(th.load('without_batching2021_09_05-20_23_26-26_checkpoint.pt', map_location=th.device('cpu'))['net_state'])
model.to(device)
MODEL_NAME = f"model-{int(time.time())}"
optimizer = th.optim.Adam(model.parameters(), lr=0.001)  # 初始学习率设置为0.01
criterion = th.nn.MSELoss()
scheduler = StepLR(optimizer, step_size = 75 , gamma=0.5)  # 每50个epoch学习率减半

print("init done")


def fwd_pass(X, y, train=False):
    if train:
        model.zero_grad()
    out = []


    for item in X:
        x = [0, 0, 0,0]
        x[0] = item[0]
        x[1] = item[1]#.to(device)
        x[2] = item[2]
        x[3] = item[3]
        # x[4] = item[4]
        # x[5] = item[5]
        # x[4] = item[4].to(device)
        # x[5] = item[5]
        out.append(model(x).to(device))
        del x

    out = th.stack(out, 0).view(-1, 1).to(device)

    y = th.Tensor(y).view(-1, 1).to(device)

    loss = criterion(out, y)

    matches = [th.round(i) == th.round(j) for i, j in zip(out, y)]
    acc = matches.count(True) / len(matches)

    if train:
        loss.backward()
        optimizer.step()

    return acc, loss, out

def get_ci(predList, targetList):
    n = len(predList)
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (targetList[i] > targetList[j] and predList[i] > predList[j]) or \
               (targetList[i] < targetList[j] and predList[i] < predList[j]):
                s += 1
    ci = s / (n * (n - 1) / 2)
    return ci

def test_func(model_f, y_label, X_test_f):
    y_pred = []
    y_label = th.Tensor(y_label)
    print("Testing:")
    print("-------------------")
    with tqdm(range(0, len(X_test_f), 1)) as tepoch:
        for i in tepoch:
            with th.no_grad():
                x = [0, 0, 0, 0]
                x[0] = X_test_f[i][0]
                x[1] = X_test_f[i][1]
                x[2] = X_test_f[i][2]
                x[3] = X_test_f[i][3]
                y_pred.append(model_f(x).cpu())

    y_pred = torch.cat(y_pred, dim=0)

    mse = mean_squared_error(y_label, y_pred)
    mae = mean_absolute_error(y_label, y_pred)  # 计算MAE
    ci = get_ci(y_pred.numpy(), y_label.numpy())  # 计算CI

    print("MSE: " + str(np.min(mse)))
    print("MAE: " + str(np.min(mae)))  # 打印MAE
    print("Concordance Index (CI): " + str(ci))

    return mse, mae, ci  # 返回MSE、MAE和CI


def train(net):
    EPOCHS = 300
    BATCH_SIZE = 80
    best_mse = float('inf')
    best_epoch_mse = 0
    train_losses = []
    test_mses = []
    test_maes = []
    test_cis = []

    with open("model.log", "a") as f:
        for epoch in range(EPOCHS):
            losses = []
            accs = []
            with tqdm(range(0, len(X), BATCH_SIZE), desc=f"Epoch {epoch + 1} - Training", position=0) as tepoch:
                for i in tepoch:
                    tepoch.set_postfix_str(f"Training on {len(X)} samples...")
                    try:
                        batch_X = X[i: i + BATCH_SIZE]
                        batch_y = y[i: i + BATCH_SIZE]
                    except:
                        gc.collect()
                        continue
                    acc, loss, _ = fwd_pass(batch_X, batch_y, train=True)

                    losses.append(loss.item())
                    accs.append(acc)
                    acc_mean = np.array(accs).mean()
                    loss_mean = np.array(losses).mean()
                    tepoch.set_postfix(loss=loss_mean, accuracy=100. * acc_mean)

                # 计算训练损失的MSE
                train_loss_mean = np.array(losses).mean()
                train_losses.append(train_loss_mean)

                # 检查当前训练MSE是否优于最佳MSE
                if train_loss_mean < best_mse:
                    best_mse = train_loss_mean
                    best_epoch_mse = epoch + 1

                print(f'Train Best MSE: {best_mse}')

                # 更新学习率
                scheduler.step()

            # 输出训练集损失
            print(f"Epoch {epoch + 1} - Train Loss: {loss_mean:.4f}")

            # 测试并计算MAE和CI
            with th.no_grad():
                test_mse, test_mae, test_ci = test_func(net, y_test, X_test)
                test_mses.append(test_mse)
                test_maes.append(test_mae)
                test_cis.append(test_ci)


train(model)
#test_func(model, y_test, X_test)

    