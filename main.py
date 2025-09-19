import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from model import model
from Data import Data
from contrastiveloss import ContrastiveLoss
from preservation_loss import PreservationLoss
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve


TRAIN_BATCH_SIZE = 128
TEST_BATCH_SIZE = 128
NUM_EPOCHS = 100
LR = 0.001
LOG_INTERVAL = 10

cuda_name = "cuda:0"

def train(model, device, train_loader, optimizer):
    model.train()
    for batch_idx, data in enumerate(train_loader):
        data["list_of_node"] = data["list_of_node"].float().to(device)
        data["list_of_edge"] = data["list_of_edge"].float().to(device)
        data["list_of_nodeM"] = data["list_of_nodeM"].float().to(device)
        data["list_of_edgeM"] = data["list_of_edgeM"].float().to(device)
        data["smi_input"] = data["smi_input"].float().to(device)
        data["fas_input"] = data["fas_input"].float().to(device)
        optimizer.zero_grad()
        preds, x_d, x_t, smi_similarity, x_d_similarity, fas_similarity, x_t_similarity, x_Tsne_t = model(
            data["list_of_node"], data["list_of_edge"], data["list_of_nodeM"], data["list_of_edgeM"], data["smi_input"],
            data["fas_input"])

        data_interaction_float = data["df_interaction"].float().to(device)
        loss_3 = nn.BCELoss()(preds, data_interaction_float)
        loss_1 = ContrastiveLoss(x_d, x_t, data["df_interaction"])
        loss_2 = PreservationLoss.calculate_preservation_loss(smi_similarity, x_d_similarity, fas_similarity,
                                                              x_t_similarity)

        loss = loss_1 + loss_2 + loss_3
        loss.backward()
        optimizer.step()
    return preds, data["df_interaction"]

def predicting(model, device, loader):
    model.eval()
    all_x_d = []
    all_x_t = []
    all_labels = []
    all_indices = []

    with torch.no_grad():
        for data in loader:
            data["list_of_node"] = data["list_of_node"].float().to(device)
            data["list_of_edge"] = data["list_of_edge"].float().to(device)
            data["list_of_nodeM"] = data["list_of_nodeM"].float().to(device)
            data["list_of_edgeM"] = data["list_of_edgeM"].float().to(device)
            data["smi_input"] = data["smi_input"].float().to(device)
            data["fas_input"] = data["fas_input"].float().to(device)
            data["df_interaction"] = data["df_interaction"].float().to(device)

            output = model(
                data["list_of_node"], data["list_of_edge"],
                data["list_of_nodeM"], data["list_of_edgeM"],
                data["smi_input"], data["fas_input"]
            )
            preds, x_d, x_t, _, _, _, _, _ = output

            all_x_d.append(x_d.cpu())
            all_x_t.append(x_t.cpu())
            all_labels.append(data["df_interaction"].cpu())
            all_indices.extend(data.get("bb", []))

    return all_x_d, all_x_t, all_labels, all_indices

if __name__ == '__main__':
    device = torch.device(cuda_name if torch.cuda.is_available() else "cpu")
    model = model().to(device)
    ContrastiveLoss = ContrastiveLoss()
    PreservationLoss = PreservationLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    data_set = Data()
    data_loader = DataLoader(data_set, batch_size=TEST_BATCH_SIZE, shuffle=False)

    for epoch in range(NUM_EPOCHS):
        # 假设训练数据加载器和训练过程
        train_loader = DataLoader(data_set, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
        GT, GP = train(model, device, train_loader, optimizer)

        # 预测
        all_x_d, all_x_t, all_labels, all_indices = predicting(model, device, data_loader)

    # 展平并合并结果
    all_x_d = torch.cat(all_x_d).numpy()
    all_x_t = torch.cat(all_x_t).numpy()
    all_labels = torch.cat(all_labels).numpy()

    # 保存到 CSV
    result_df = pd.DataFrame({
        'Index': all_indices,
        'x_d': all_x_d.tolist(),  # Assuming 1D features, adjust if needed
        'x_t': all_x_t.tolist(),  # Assuming 1D features, adjust if needed
        'Label': all_labels.tolist()
    })

    #result_df.to_csv('output.csv', index=False)
    print("Results saved to output.csv")