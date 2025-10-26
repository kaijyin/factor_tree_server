import gc
import pandas as pd
import numpy as np
import os
from torch.utils.data import DataLoader
import torch
from torch import nn

from torchmetrics import PearsonCorrCoef
from argparse import ArgumentParser
import warnings
import shutil
import copy
import pickle
from datetime import datetime
from dateutil.relativedelta import relativedelta
import pytorch_lightning as pl

from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    StochasticWeightAveraging,
)
from pytorch_lightning import LightningModule
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.profilers import SimpleProfiler


warnings.filterwarnings("ignore")

cpu_num = 10
os.environ["OMP_NUM_THREADS"] = str(cpu_num)
os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
os.environ["MKL_NUM_THREADS"] = str(cpu_num)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
torch.set_num_threads(cpu_num)
torch.autograd.set_detect_anomaly(True)


# 超参数设置
def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--max_epochs", type=int, default=30)  # 最大轮数
    parser.add_argument("--batch_size", type=int, default=4)  # batch中样本含几天
    parser.add_argument("--gpus", default=[0])
    parser.add_argument("--strategy", default="ddp")
    parser.add_argument("--find_unused_parameters", default=False)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check_val_every_n_epoch", type=int, default=1)
    parser.add_argument("--check_test_every_n_epoch", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)  # 学习率
    parser.add_argument("--weight_decay", type=float, default=5e-3)  # weight_decay
    parser.add_argument("--seed", type=int, default=3253)  # 随机种子
    parser.add_argument("--optimizer", default="adamw", choices=["adam", "adamw"])
    parser.add_argument("--log_every_n_steps", type=int, default=1)
    parser.add_argument("--loss", default="wpcc")  # 损失函数，可实现别的
    parser.add_argument("--early_stop", action="store_true")  # 早停设置
    parser.add_argument("--swa", action="store_true")  # swa设置
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--checkpoint", help="path to checkpoints (for test)")
    args, unknown = parser.parse_known_args()
    return args


args = parse_args()

# 模型文件存储目录
root_path = rf"/home/user27/test15"  # /home/user27
# 数据存储目录（share_1, share_2等）
# data_path = rf'/project/model_share/share_1'
data_path = rf"/project/user27/model_share/share_1"
# 因子
fac_path = rf"{data_path}/factor_data"
# fac_name = rf'fac20240819'
fac_name = rf"fac20250212_5"
# fac_name = rf'fac20250212_3 version111'
# 标签 （标签和流动数据都在label里）
label_path = rf"{data_path}/label_data"
label_name = rf"label1"
# 流动性数据
liquid_path = rf"{data_path}/label_data"
liquid_name = rf"can_trade_amt1"


class params:
    model_path = rf"{root_path}/model_train"
    profiler_path = rf"{root_path}/logs"
    # 模型前缀
    model_prefix = rf"nn"
    # label和liquid是一下读了，后面在读取某个季度因子的时候再用日期筛选对应数据
    liquid_data = pd.read_feather(rf"{liquid_path}/{liquid_name}.fea").set_index(
        "index"
    )
    ret_data = pd.read_feather(rf"{label_path}/{label_name}.fea").set_index("index")
    # 是否使用dropout
    dropout = True
    # dropout率
    dropout_rate = 0.2
    # 因子标准化方法
    normed_method = "zscore"


def get_basic_name():
    """获得命令行"""
    name = (
        rf"{params.model_prefix}--{fac_name}--{label_name}"  # nn--fac20240819--label1
    )
    if params.dropout:
        name += (
            rf"--dropout{params.dropout_rate}"  # nn--fac20240819--label1--dropout0.2
        )
    return name


# 因子标准化
def normed_data(data, date, stage, normed_method=params.normed_method):
    """因子、标签，预处理标准化，接受自DLDataset"""
    data = data.reset_index()
    data = data.reindex(
        data[params.factor_list].dropna(thresh=int(0.1 * len(params.factor_list))).index
    )  # params.factor_list 包含所有因子的列名，确保每行至少有10%的因子值是非缺失的
    data = data.set_index("date")
    liquid_data = params.liquid_data.loc[date]
    data["liquid"] = liquid_data.reindex(
        data["Code"]
    ).values  # 将流动性数据与当前数据对齐，并将其添加为新的一列 liquid
    ret_data = params.ret_data.loc[date]
    data["Label"] = ret_data.reindex(
        data["Code"]
    ).values  # 将标签数据与当前数据对齐，并将其添加为新的一列 Label
    data["Label"] = data["Label"].fillna(0)
    code_value = data["Code"].values
    data_X = data.drop(["Code", "Label", "liquid"], axis=1)  # index是date
    data_y = data["Label"]
    data_liquid = data["liquid"]

    if normed_method == "zscore":
        data_X = np.clip(
            data_X, data_X.quantile(0.005), data_X.quantile(0.995), axis=1
        )  # 未来数据
        data_X = (data_X - data_X.mean()) / data_X.std()
        data_X = data_X.fillna(0)

    else:
        raise NotImplementedError
    ########################################
    data_X_tensor = torch.tensor(data_X.values, dtype=torch.float32)
    data_X_tensor_1 = torch.tensor(data_X.values, dtype=torch.float32)
    data_X_tensor_2 = torch.tensor(data_X.values, dtype=torch.float32)

    # 添加噪声策略（仅在训练阶段添加噪声）
    if stage == "train":
        noise = torch.randn_like(data_X_tensor) * 0.2  # 噪声强度系数可调
        noise_1 = torch.randn_like(data_X_tensor_1) * 0.2
        noise_2 = torch.randn_like(data_X_tensor_2) * 0.2
        data_X_noised = data_X_tensor + noise
        data_X_noised_1 = data_X_tensor_1 + noise_1
        data_X_noised_2 = data_X_tensor_2 + noise_2
    else:
        data_X_noised = data_X_tensor  # 验证/测试阶段使用原始数据
        data_X_noised_1 = data_X_tensor_1
        data_X_noised_2 = data_X_tensor_2

    # 特征拼接
    data_X_combined = torch.cat(
        [data_X_tensor, data_X_noised, data_X_noised_1, data_X_noised_2], dim=1
    )  # 总之都是两倍
    ########################################

    # return torch.tensor(data_X.values, dtype=torch.float32), \
    #     torch.tensor(data_y.values, dtype=torch.float32), \
    #     code_value, torch.tensor(data_liquid.values, dtype=torch.float32)
    return (
        data_X_combined,
        torch.tensor(data_y.values, dtype=torch.float32),
        code_value,
        torch.tensor(data_liquid.values, dtype=torch.float32),
    )


def collate_fn(datas):
    """把多个样本的数据合并到一个列表，主要是batch_size不为1时"""
    # datas 是一个包含 多个 样本的列表， 每个 样本是一个元组 (data_X, data_y, data_time, code_value, data_liquid)
    data_X = [temp for data in datas for temp in data[0]]
    data_y = [temp for data in datas for temp in data[1]]
    data_time = [temp for data in datas for temp in data[2]]
    code_value = [temp for data in datas for temp in data[3]]
    data_liquid = [temp for data in datas for temp in data[4]]
    return data_X, data_y, data_time, code_value, data_liquid


class DLDataset(torch.utils.data.Dataset):
    def __init__(self, date_list, stage="train"):
        self.date_list = date_list
        self.stage = stage

    def __getitem__(self, index):
        date = self.date_list[index]
        if date == "out_sample":
            return (
                ["out_sample"],
                ["out_sample"],
                ["out_sample"],
                ["out_sample"],
                ["out_sample"],
            )
        data = params.all_data.loc[
            date
        ].copy()  # 从 params.all_data 中加载指定日期的数据
        train_X = []
        train_y = []
        train_time = []

        train_code_value = []
        train_liquid = []
        data_X, data_y, code_value, data_liquid = normed_data(
            data, date, stage=self.stage
        )  # 每个截面标准化
        # [一天的data]
        train_X.append(
            torch.nan_to_num(data_X, nan=0, posinf=0, neginf=0)
        )  # 将NaN、正无穷和负无穷值替换为 0
        train_y.append(torch.nan_to_num(data_y, nan=0, posinf=0, neginf=0))
        train_liquid.append(torch.nan_to_num(data_liquid, nan=0, posinf=0, neginf=0))
        train_time.append(date)
        train_code_value.append(code_value)

        return (
            train_X,
            train_y,
            train_time,
            train_code_value,
            train_liquid,
        )  # 看看traintime长啥样

    def __len__(self):
        return len(self.date_list)


class DLDataModule(pl.LightningDataModule):
    """用一个module封装三个dataloader"""

    def __init__(self, args, train_date_list, valid_date_list, test_date_list):
        super().__init__()
        self.args = args
        self.tr = DLDataset(train_date_list, stage="train")
        self.val = DLDataset(valid_date_list, stage="valid")
        self.test = DLDataset(test_date_list, stage="test")

    def train_dataloader(self):
        return DataLoader(
            self.tr,
            batch_size=self.args.batch_size,
            collate_fn=collate_fn,
            num_workers=4,
            shuffle=True,
            persistent_workers=False,
            drop_last=False,
            pin_memory=False,
        )

    def _val_dataloader(self, dataset):
        return DataLoader(
            dataset,
            batch_size=1,
            collate_fn=collate_fn,
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
            drop_last=False,
        )

    def val_dataloader(self):
        return self._val_dataloader(self.val)

    def test_dataloader(self):
        return self._val_dataloader(self.test)


# 损失函数设置
def get_loss_fn(loss):
    def wpcc(preds, y):
        _, argsort = torch.sort(preds, descending=True, dim=0)
        argsort = argsort.squeeze()
        weight = torch.zeros(preds.shape, device=preds.device)
        weight_new = torch.tensor(
            [
                0.5 ** ((i - 1) / (preds.shape[0] - 1))
                for i in range(1, preds.shape[0] + 1)
            ],  ################################################################################################
            device=preds.device,
        ).unsqueeze(dim=1)

        weight[argsort, :] = weight_new
        wcov = (preds * y * weight).sum(dim=0) / weight.sum(dim=0) - (
            (preds * weight).sum(dim=0) / weight.sum(dim=0)
        ) * (
            (y * weight).sum(dim=0) / weight.sum(dim=0)
        )  # 加权协方差
        pred_std = torch.sqrt(
            ((preds - preds.mean(dim=0)) ** 2 * weight).sum(dim=0) / weight.sum(dim=0)
        )
        y_std = torch.sqrt(
            ((y - y.mean(dim=0)) ** 2 * weight).sum(dim=0) / weight.sum(dim=0)
        )

        return -(wcov / (pred_std * y_std)).mean()  # 加权IC相反数，按收益多头排序

    def output(loss):
        return {
            "wpcc": wpcc,
        }[loss]

    return output(loss)


class PredictModel(nn.Module):
    def __init__(self, args):
        super(PredictModel, self).__init__()
        # layer_size_list = [256, 128, 64, 32, 1]
        layer_size_list = [256, 128, 64, 32, 1]
        # (factor_num, 256) ——> (256, 128) ——> (128, 64) ——> (64, 32) ——> (32, 1)

        assert len(layer_size_list) >= 3
        self.filter_layers = nn.Sequential()  # 为什么层分为两部分
        self.filter_layers_1 = nn.Sequential()
        self.filter_layers_2 = nn.Sequential()
        self.filter_layers_3 = nn.Sequential()
        self.layers = nn.Sequential()
        self.layers_1 = nn.Sequential()
        self.layers_2 = nn.Sequential()
        self.layers_3 = nn.Sequential()
        for layer_idx, (size_in, size_out) in enumerate(
            zip(layer_size_list[:-1], layer_size_list[1:])
        ):  # 为什么输出维度逐渐减小

            if layer_idx <= 0:
                self.filter_layers.add_module(
                    f"FC0", nn.Linear(params.factor_num, layer_size_list[0])
                )  # 添加一个全连接层 FC0，输入维度为 params.factor_num，输出维度为 256
                self.filter_layers_1.add_module(
                    f"FC0", nn.Linear(params.factor_num, layer_size_list[0])
                )
                self.filter_layers_2.add_module(
                    f"FC0", nn.Linear(params.factor_num, layer_size_list[0])
                )
                self.filter_layers_3.add_module(
                    f"FC0", nn.Linear(params.factor_num, layer_size_list[0])
                )
                # self.filter_layers.add_module(f'Dropout00', nn.Dropout(p=params.dropout_rate))
                # self.filter_layers.add_module(f'FC00', nn.Linear(512, layer_size_list[0]))
                self.filter_layers.add_module(
                    f"LeakyRelu{layer_idx + 1}", nn.LeakyReLU()
                )
                self.filter_layers_1.add_module(
                    f"LeakyRelu{layer_idx + 1}", nn.LeakyReLU()
                )
                self.filter_layers_2.add_module(
                    f"LeakyRelu{layer_idx + 1}", nn.LeakyReLU()
                )
                self.filter_layers_3.add_module(
                    f"LeakyRelu{layer_idx + 1}", nn.LeakyReLU()
                )
                if params.dropout:
                    self.layers.add_module(
                        f"Dropout0", nn.Dropout(p=params.dropout_rate)
                    )
                    self.layers_1.add_module(
                        f"Dropout0", nn.Dropout(p=params.dropout_rate)
                    )
                    self.layers_2.add_module(
                        f"Dropout0", nn.Dropout(p=params.dropout_rate)
                    )
                    self.layers_3.add_module(
                        f"Dropout0", nn.Dropout(p=params.dropout_rate)
                    )
                self.filter_layers.add_module(
                    f"FC{layer_idx + 1}", nn.Linear(size_in, size_out)
                )  # 输入维度为 256，输出维度为 128
                self.filter_layers_1.add_module(
                    f"FC{layer_idx + 1}", nn.Linear(size_in, size_out)
                )
                self.filter_layers_2.add_module(
                    f"FC{layer_idx + 1}", nn.Linear(size_in, size_out)
                )
                self.filter_layers_3.add_module(
                    f"FC{layer_idx + 1}", nn.Linear(size_in, size_out)
                )

            elif layer_idx < len(layer_size_list) - 1:
                if layer_idx == 1:
                    self.layers.add_module(
                        f"LeakyReLU{layer_idx + 1}", nn.LeakyReLU()
                    )  # 承接上一个线性层
                    self.layers_1.add_module(
                        f"LeakyReLU{layer_idx + 1}", nn.LeakyReLU()
                    )
                    self.layers_2.add_module(
                        f"LeakyReLU{layer_idx + 1}", nn.LeakyReLU()
                    )
                    self.layers_3.add_module(
                        f"LeakyReLU{layer_idx + 1}", nn.LeakyReLU()
                    )
                else:
                    self.layers.add_module(f"GELU{layer_idx + 1}", nn.GELU())
                    self.layers_1.add_module(f"GELU{layer_idx + 1}", nn.GELU())
                    self.layers_2.add_module(f"GELU{layer_idx + 1}", nn.GELU())
                    self.layers_3.add_module(f"GELU{layer_idx + 1}", nn.GELU())
                # self.layers.add_module(f'Encoder{layer_idx + 1}', Encoder_layer(size_in, size_out, num_heads=8))

                self.layers.add_module(
                    f"FC{layer_idx + 1}", nn.Linear(size_in, size_out)
                )
                self.layers_1.add_module(
                    f"FC{layer_idx + 1}", nn.Linear(size_in, size_out)
                )
                self.layers_2.add_module(
                    f"FC{layer_idx + 1}", nn.Linear(size_in, size_out)
                )
                self.layers_3.add_module(
                    f"FC{layer_idx + 1}", nn.Linear(size_in, size_out)
                )

                if params.dropout and layer_idx == 1:  # 为什么只添加一次
                    self.layers.add_module(
                        f"Dropout{layer_idx + 1}", nn.Dropout(p=params.dropout_rate)
                    )
                    self.layers_1.add_module(
                        f"Dropout{layer_idx + 1}", nn.Dropout(p=params.dropout_rate)
                    )
                    self.layers_2.add_module(
                        f"Dropout{layer_idx + 1}", nn.Dropout(p=params.dropout_rate)
                    )
                    self.layers_3.add_module(
                        f"Dropout{layer_idx + 1}", nn.Dropout(p=params.dropout_rate)
                    )
        self.logistic = nn.Sequential(
            nn.Linear(4, 1),  # 假设两个分支输出维度相同
            nn.Sigmoid(),  # 根据需求选择激活函数
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_uniform_(
                    m.weight, mode="fan_in", nonlinearity="relu"
                )
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                torch.nn.init.kaiming_uniform_(
                    m.weight, mode="fan_in", nonlinearity="relu"
                )
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)

    # def forward(self, tsdata):
    #     tsdata = tsdata.float()
    #     tsdata = self.filter_layers(tsdata)
    #     NN_output = self.layers(tsdata)
    #     if NN_output.dim() == 1:
    #         NN_output = NN_output.unsqueeze(1)
    #     return NN_output
    def forward(self, tsdata):
        # 将拼接的特征拆分为原始特征和噪声特征
        # batch_size = tsdata.size(0)
        clean_feature = tsdata[:, : tsdata.size(1) // 4]  # 前半部分是原始特征
        noisy_feature = tsdata[
            :, tsdata.size(1) // 4 : tsdata.size(1) * 2 // 4
        ]  # 后半部分是加噪特征
        noisy_feature_1 = tsdata[:, tsdata.size(1) * 2 // 4 : tsdata.size(1) * 3 // 4]
        noisy_feature_2 = tsdata[:, tsdata.size(1) * 3 // 4 :]

        # 分别处理两个特征流
        clean_feature = clean_feature.float()
        noisy_feature = noisy_feature.float()
        noisy_feature_1 = noisy_feature_1.float()
        noisy_feature_2 = noisy_feature_2.float()

        # 通过独立的网络分支
        clean_out = self.filter_layers(clean_feature)
        noisy_out = self.filter_layers_1(noisy_feature)  # 使用另一个网络分支
        noisy_out_1 = self.filter_layers_2(noisy_feature_1)
        noisy_out_2 = self.filter_layers_3(noisy_feature_2)

        # 合并处理后的特征
        # combined = torch.cat([clean_out, noisy_out], dim=1)

        # 后续统一处理
        NN_output_clean = self.layers(clean_out)
        NN_output_noisy = self.layers_1(noisy_out)
        NN_output_noisy_1 = self.layers_2(noisy_out_1)
        NN_output_noisy_2 = self.layers_3(noisy_out_2)
        NN_output = self.logistic(
            torch.cat(
                (
                    NN_output_clean,
                    NN_output_noisy,
                    NN_output_noisy_1,
                    NN_output_noisy_2,
                ),
                dim=1,
            )
        )
        # if NN_output_clean.dim() == 1:
        #     NN_output_clean = NN_output_clean.unsqueeze(1)
        #     NN_output_noisy = NN_output_noisy.unsqueeze(1)
        # return (NN_output_clean + NN_output_noisy) / 2
        if NN_output.dim() == 1:
            NN_output = NN_output.unsqueeze(1)
        return NN_output


# 训练，验证和测试步骤
class DLLitModule(LightningModule):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.model = PredictModel(args)
        self.test_pearson = PearsonCorrCoef()
        self.validation_step_outputs = []
        self.test_step_outputs = []

    def forward(self, *args):
        return self.model(*args)

    def training_step(self, batch, batch_idx):
        tsdatas, rets, times, code_values, liquids = batch
        loss_fn = get_loss_fn(self.args.loss)
        loss_list = []

        for i in range(len(tsdatas)):  # 一个批次里一个一个样本学习，最后计算总损失平均
            tsdata, ret, liquid = tsdatas[i], rets[i], liquids[i]
            ret = ret.unsqueeze(1)
            preds = self.forward(tsdata)
            if self.args.loss == "wpcc":
                loss = loss_fn(preds, ret)
            else:
                loss = loss_fn(preds, ret, liquid)
            loss_list.append(loss)

        total_loss = sum(loss_list) / len(loss_list)
        self.log("train_loss", total_loss)

        # 记录模型权重（仅在主进程记录）
        if self.global_rank == 0 and isinstance(self.logger, TensorBoardLogger):
            # if isinstance(self.logger, TensorBoardLogger):
            for name, param in self.model.named_parameters():
                assert param.numel() > 0, f"Parameter {name} is empty!"
                self.logger.experiment.add_histogram(name, param, self.current_epoch)
        return total_loss

    def _evaluate_step(self, batch, batch_idx, stage):

        def get_excess_return(preds, ret, liquid, money):
            _, sort = preds.sort(dim=0, descending=True, stable=True)
            sort = sort.squeeze(1)
            total_hold = torch.tensor(0.0, device=preds.device)
            total_earned = torch.tensor(0.0, device=preds.device)
            for num, idx in enumerate(sort):
                if num >= 500:  # 只买预测收益率前500的股票
                    break
                if (money - total_hold) < 1:
                    break
                hold_money = min(
                    money - total_hold, liquid[idx]
                )  # liquid是股票的流通股本(要买多少)，买够或者只买剩余的钱
                total_hold += hold_money
                total_earned += ret[idx] * hold_money  # ret是股票实际收益率
            total_ret = total_earned / money
            return total_ret

        excess_return_list = []
        ic_list = []
        tsdatas, rets, times, code_values, liquids = batch
        model_cpu = copy.deepcopy(self.model)
        model_cpu = model_cpu.to("cpu")
        model_cpu.eval()
        save_model = False
        for i in range(len(tsdatas)):  # 预测得一个一个预测。但是预测时候batch_size是1
            tsdata, ret, time, code_value, liquid = (
                tsdatas[i],
                rets[i],
                times[i],
                code_values[i],
                liquids[i],
            )
            if tsdata == "out_sample":
                if not save_model:
                    try:
                        torch.jit.script(model_cpu).save(
                            f"{params.model_name}.pth"
                        )  # 这些都在train函数中被定义了
                        save_model = True
                    except:
                        pass
            else:
                preds = self.forward(tsdata)  # 这个地方可以填'val'也可以填‘test’
                if stage == "test":
                    data_cpu = tsdata.to("cpu")
                    preds_cpu = model_cpu.forward(data_cpu)
                    res = pd.DataFrame(
                        preds_cpu.cpu().detach().numpy(),
                        index=code_value,
                        columns=["value"],
                    )  # 直接用code_value作为index
                    res.index.name = "Code"
                    res.to_pickle(
                        f"{params.test_save_path}/{time}.pkl"
                    )  # 'ALL-validperiod1/time.pkl'
                    if not save_model:
                        try:
                            torch.jit.script(model_cpu).save(
                                f"{params.model_name}.pth"
                            )  # 预测完第一日后，把训练完的模型保存
                            save_model = True
                        except:
                            pass

                excess_return = get_excess_return(
                    preds, ret, liquid, money=1e9
                )  # 一日预测值、一日标签值、计算的是每日收益率
                excess_return_list.append(excess_return)
                ic_list.append(self.test_pearson(preds.squeeze(1), ret))
        try:  # 计算每日平均收益率，计算每日平均ic
            res_list = [
                sum(excess_return_list) / len(excess_return_list),
                sum(ic_list) / len(ic_list),
            ]
        except:
            res_list = [np.nan, np.nan]
        if stage == "val":
            self.validation_step_outputs.append(res_list)  # 长度batch_size
        if stage == "test":
            self.test_step_outputs.append(res_list)
        return res_list

    def test_step(self, batch, batch_idx):
        return self._evaluate_step(batch, batch_idx, "test")

    def validation_step(self, batch, batch_idx):
        return self._evaluate_step(batch, batch_idx, "val")

    def on_validation_epoch_end(self):
        val_step_outputs = self.validation_step_outputs
        num_batch = len(val_step_outputs)
        self.log(
            "val_wei",
            sum([(data[0] * 50 + data[1]) for data in val_step_outputs]) / num_batch,
            prog_bar=True,
            sync_dist=True,
        )
        self.validation_step_outputs.clear()
        gc.collect()

    def on_test_epoch_end(self):
        test_step_outputs = self.test_step_outputs
        num_batch = len(test_step_outputs)
        self.log(
            "test_wei",
            sum([data[0] for data in test_step_outputs]) / num_batch,
            prog_bar=True,
            sync_dist=True,
        )
        self.test_step_outputs.clear()

    def configure_optimizers(self):
        kwargs = {
            "lr": self.args.lr,
            "weight_decay": self.args.weight_decay,
        }

        # 原始优化器
        base_optimizer = {
            "adam": torch.optim.Adam(self.model.parameters(), **kwargs),
            "adamw": torch.optim.AdamW(self.model.parameters(), **kwargs),
        }[self.args.optimizer]

        # 添加Lookahead包装
        optimizer = Lookahead(
            base_optimizer,
            k=self.args.lookahead_k,  # 每5步执行一次慢权重更新
            alpha=self.args.lookahead_alpha,  # 慢权重更新比例
        )

        optim_config = {
            "optimizer": optimizer,
        }
        return optim_config

    def configure_callbacks(self):
        callbacks = [
            LearningRateMonitor(),
            ModelCheckpoint(
                monitor="val_wei",
                mode="max",
                save_top_k=10,
                save_last=False,
                filename="{epoch}-{val_wei:.4f}",
            ),  # dirpath 并没有显式指定，因此它会使用 PyTorch Lightning 的默认保存路径，通常是当前工作目录下的 lightning_logs 文件夹中的子文件夹。
        ]
        # 对于保存模型的问题：ModelCheckpoint 在每个验证步骤后都会检查当前模型的表现，并与之前保存的模型进行比较。如果当前模型的表现更好（即 val_wei 更高），则会保存当前模型的状态，并可能删除表现较差的旧模型（如果超过了 save_top_k 的限制）
        # 当你运行训练脚本时，PyTorch Lightning 会在控制台输出保存模型的信息
        if self.args.swa:
            callbacks.append(
                StochasticWeightAveraging(swa_epoch_start=0.7, device="gpu")
            )
        if self.args.early_stop:
            callbacks.append(EarlyStopping(monitor="val_wei", mode="max", patience=30))
        return callbacks


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def dump_pickle(path, data):
    directory = os.path.dirname(path)
    if not os.path.exists(directory):
        os.makedirs(directory)
    with open(path, "wb") as f:
        pickle.dump(data, f)


# 模型训练
def train_single(args, name, seed, train_date_list, valid_date_list, test_date_list):
    torch.set_num_threads(args.threads)
    seed_everything(seed)
    logger = TensorBoardLogger(
        save_dir=params.model_path, name=name
    )  # 创建一个TensorBoard
    profiler = SimpleProfiler(
        dirpath=params.profiler_path, filename=name
    )  #  分析训练过程中各个步骤的耗时情况，帮助识别性能瓶颈
    args_for_trainer = dict()
    for key, value in vars(args).items():  # 传命令行参数
        try:
            Trainer(**{key: value})
            args_for_trainer[key] = value
        except:
            pass

    trainer = Trainer(
        **args_for_trainer,
        num_sanity_val_steps=1,  # 在开始正式训练之前，先进行一次验证步骤，检查数据加载是否正常
        profiler=profiler,
        logger=logger,
        deterministic=True,
    )  # 创建一个用于管理训练过程的 Trainer 实例，集成日志记录和性能分析功能
    litmodel = DLLitModule(args)
    dm = DLDataModule(args, train_date_list, valid_date_list, test_date_list)
    # ========== 添加模型结构图到 TensorBoard ==========
    # if isinstance(logger, TensorBoardLogger):
    #     # 创建一个虚拟输入（需与模型输入形状一致）
    #     input_size = params.factor_num  # 因子数量，即输入特征维度
    #     dummy_input = torch.randn(1, input_size)  # 形状为 (batch_size, input_size)
    #     logger.experiment.add_graph(litmodel.model, dummy_input)
    # ================================================

    trainer.fit(litmodel, dm)
    best_ckpt = (
        trainer.checkpoint_callback.best_model_path
    )  # （save_top_k=10），使用保存的模型中最佳模型进行预测
    test_result = trainer.test(ckpt_path=best_ckpt, datamodule=dm)
    print(test_result)


# 训练函数
def train(args, name, market, season, state="train"):
    """
    :param args:
    :param name: ALL2023q1-validperiod1-nn--fac20240819--label1--dropout0.2
    :param market:
    :param season:
    :param state:
    :return:
    """
    # 保存最终模型的路径
    print("((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((")
    save_path = rf"{root_path}/model_test/{get_basic_name()}"  # /home/user27/model_test/nn--fac20240819--label1--dropout0.2
    try:
        os.makedirs(save_path, exist_ok=True)
        # 备份模型脚本，便于后续调试和版本管理
        current_file_path = os.path.abspath(__file__)
        shutil.copy(current_file_path, save_path)
    except Exception as e:
        print(e)

    params.model_name = (
        f"{save_path}/{name[:len(market) + 19]}"  # 'save_path/ALL2023q1-validperiod1'
    )
    params.test_save_path = f"{save_path}/{name[:len(market)] + name[len(market) + 6:len(market) + 19]}"  # 'ALL-validperiod1'
    os.makedirs(params.test_save_path, exist_ok=True)

    # 读取因子
    sel_fac_name_save = [
        x for x in os.listdir(rf"{fac_path}/{fac_name}") if season in x
    ]  # 读取指定季度因子 2023q1_num-1266.fea
    assert len(sel_fac_name_save) == 1  # 确保只有一个对应的因子文件
    sel_fac_name_save = sel_fac_name_save[0]
    params.all_data = pd.read_feather(
        rf"{fac_path}/{fac_name}/{sel_fac_name_save}"
    )  # 读取因子date Code fac0001 fac0002 ... fac1265
    qqq = params.all_data
    date_list = list(params.all_data["date"].unique())
    date_list = [
        x
        for x in date_list
        if x in params.ret_data.index and x in params.liquid_data.index
    ]  # 找到因子对应日期的标签
    date_list.sort()  # 日期列表进行排序
    params.all_data = params.all_data.set_index(
        "date"
    ).sort_index()  # 到此因子数据都准备好了

    def get_train_date_split(season, period):  # 根据季节和周期划分训练、验证和测试日期
        test_start = season[:4] + str(int(season.split("q")[1]) * 3 - 2).zfill(
            2
        )  # season可能是'2023q1',将季度转换为该季度的第一个月份"2023q1"——>"202301"
        start_date = datetime.strptime(test_start, "%Y%m")
        valid_date_split = []
        for i in [-3, 0, 6, 12, 18, 24]:
            valid_date_split.append(
                (start_date - relativedelta(months=i)).strftime("%Y%m")
            )  # -3是往后数3个月
        valid_date_split.reverse()  # 早的日期在前
        train_start = valid_date_split[0]
        valid_start = valid_date_split[period - 1]  # period需要注意不要超过最大索引+1
        valid_end = valid_date_split[period]
        test_end = valid_date_split[-1]
        return train_start, valid_start, valid_end, test_start, test_end

    train_start, valid_start, valid_end, test_start, test_end = get_train_date_split(
        season, period=int(params.test_save_path[-1])
    )  # period='ALL-validperiod1'[-1]=1
    if train_start < "202101":  # 我感觉应该是202301？需要看一下数据
        train_start = "202101"

    # 获取训练集，验证集，测试集日期
    # 隔开10天以防泄露未来信息
    valid_date_list = [x for x in date_list if valid_start <= x < valid_end][
        :-10
    ]  # 20210104-20210616
    train_date_list = [x for x in date_list if train_start <= x < valid_start][:-10] + [
        x for x in date_list if valid_end <= x < test_start
    ][
        10:-10
    ]  # 验证结束到测试开始还有训练数据，这应该与valid_end有关，看看怎么设置的,
    test_date_list = [
        x for x in date_list if test_start <= x < test_end
    ]  # 20230103-20230331
    # 极端行情不参与训练
    not_train_date = [x for x in date_list if (x >= "202402") & (x <= "20240223")]
    train_date_list = [
        x for x in train_date_list if x not in not_train_date
    ]  # 20210715-20221216

    if len(test_date_list) == 0:
        test_date_list = ["out_sample"]
    elif market == "ALL":  # 移除那些在所有行中都为0的列
        params.all_data = params.all_data.loc[
            :, params.all_data.replace(0, np.nan).dropna(how="all", axis=1).columns
        ]
    else:
        raise NotImplementedError

    feature_map = list(params.all_data.columns[1:])  # 所有因子列名称
    params.factor_list = feature_map[:]  # 这个参数也补上了
    with open(
        rf"{save_path}/{market}{name[len(market):len(market) + 6]}-feature_map.fea", "w"
    ) as file:  # save_path/ALL2023q1-feature_map.fea
        for idx, factor_name in enumerate(feature_map):
            file.write(rf"{factor_name}={idx}")
            file.write("\n")

    params.factor_num = params.all_data.shape[1] - 1
    if state == "train":
        train_single(
            args, name, args.seed, train_date_list, valid_date_list, test_date_list
        )
    else:
        raise NotImplementedError
