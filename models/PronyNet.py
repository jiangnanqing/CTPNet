import torch, math
import torch.nn as nn

# from utils.prony import *
import torch.nn.functional as F
import math


def prony(x, pred_len, order_num, device="cuda:0"):
    B, L, K = x.shape
    H = torch.zeros([B * K, order_num], dtype=torch.float, device=device)
    order_len = x[:, -1, :].T.reshape(B * K, -1)  # 取x最后一个数
    # 1
    # x_need = x[:, -1 - order_num + o:, :]  # 取后面order_num个，i.e. [:,-order_num:,:]
    for o in range(order_num):
        x_need = x[
            :, -1 - order_num + o, :
        ]  # 取后面order_num个，i.e. [:,-order_num:,:]
        H[:, o] = x_need.T.reshape(B * K)
    pseudo_inverse = -torch.linalg.pinv(H)  # 计算违逆
    # 2
    order_hat = pseudo_inverse @ order_len.to(H.dtype)  # (order,1)
    H = torch.cat((H[:, 1:], order_len), dim=1)
    predict_h = -H @ order_hat  # (B*K,1)
    # 3
    y_hat = torch.zeros([B, pred_len, K], dtype=torch.float, device=device)
    y_hat[:, 0, :] = predict_h.reshape(K, B).T
    # 迭代预测
    for p in range(pred_len - 1):
        H = torch.cat((H[:, 1:], predict_h), dim=1)  # 跟新H
        predict_h = -H @ order_hat
        y_hat[:, p + 1, :] = predict_h.reshape(K, B).T

    return y_hat  # (B,pred_len,K)


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.order_num = self.seq_len - 4
        self.d_model = configs.d_model
        self.model_type = configs.model_type
        self.patch_size = configs.patch_len # 24
        self.patch_num = math.ceil(self.seq_len / self.patch_size)  #
        self.out_num = math.ceil(self.pred_len / self.patch_size)  #

        # assert self.model_type in ["linear", "mlp"]
        if self.model_type == "linear":
            self.model = nn.Linear(self.patch_num, self.out_num)
        elif self.model_type == "mlp":
            self.model = nn.Sequential(
                nn.Linear(self.patch_num, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.out_num),
            )

    def forward(self, x):
        # x:B,L,K
        B, L, K = x.shape
        batch_x = x
        prony_output = prony(
            batch_x,
            pred_len=self.seq_len,
            order_num=self.order_num,
            device=batch_x.device,
        )
        y_res = x - prony_output
        # pacth
        y_res_patch = y_res.reshape(B, self.patch_num, self.patch_size, K).reshape(
            B, self.patch_num, self.patch_size * K
        )
        # print("y_res_patch.shape:", y_res_patch.shape)  # (B,14,24*K)
        y_res_hat = (
            self.model(y_res_patch.permute(0, 2, 1)).permute(0, 2, 1).float()
        )  # (B,)
        # print("y_res_hat.shape:", y_res_hat.shape)
        # 反patch
        y_res_hat = y_res_hat.reshape(B, self.out_num, self.patch_size, K).reshape(
            B, self.pred_len, K
        )

        if self.pred_len > self.seq_len:
            repeat_num = math.ceil(self.pred_len / self.seq_len)
            prony_output = prony_output.repeat(1, repeat_num, 1)

        y_last = y_res_hat + prony_output[:, : self.pred_len]  # (B,pl,K)+(B,pl,K)

        return y_last
