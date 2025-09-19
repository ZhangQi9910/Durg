import torch
from torch import nn
from torch.nn import Conv2d, MaxPool2d, Flatten, Linear, Sequential, BatchNorm2d, ReLU, AdaptiveAvgPool2d
from GNN import GAT
from similarity_function import SimilarityMatrixCalculator


class model(torch.nn.Module):
    def __init__(self):
        super(model, self).__init__()

        self.model0 = Sequential(

            Conv2d(in_channels=3, out_channels=64, kernel_size=(7, 7), stride=2, padding=3),
            BatchNorm2d(64),
            ReLU(),
            MaxPool2d(kernel_size=(3, 3), stride=2, padding=1),
        )
        self.model1 = Sequential(

            Conv2d(in_channels=64, out_channels=64, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(64),
            ReLU(),
            Conv2d(in_channels=64, out_channels=64, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(64),
            ReLU(),
        )

        self.R1 = ReLU()
        self.model2 = Sequential(

            Conv2d(in_channels=64, out_channels=64, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(64),
            ReLU(),
            Conv2d(in_channels=64, out_channels=64, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(64),
            ReLU(),
        )

        self.R2 = ReLU()

        self.model3 = Sequential(

            Conv2d(in_channels=64, out_channels=128, kernel_size=(3, 3), stride=2, padding=1),
            BatchNorm2d(128),
            ReLU(),
            Conv2d(in_channels=128, out_channels=128, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(128),
            ReLU(),
        )
        self.en1 = Sequential(
            Conv2d(in_channels=64, out_channels=128, kernel_size=(1, 1), stride=2, padding=0),
            BatchNorm2d(128),
            ReLU(),
        )
        self.R3 = ReLU()

        self.model4 = Sequential(

            Conv2d(in_channels=128, out_channels=128, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(128),
            ReLU(),
            Conv2d(in_channels=128, out_channels=128, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(128),
            ReLU(),
        )
        self.R4 = ReLU()

        self.model5 = Sequential(

            Conv2d(in_channels=128, out_channels=256, kernel_size=(3, 3), stride=2, padding=1),
            BatchNorm2d(256),
            ReLU(),
            Conv2d(in_channels=256, out_channels=256, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(256),
            ReLU(),
        )
        self.en2 = Sequential(
            Conv2d(in_channels=128, out_channels=256, kernel_size=(1, 1), stride=2, padding=0),
            BatchNorm2d(256),
            ReLU(),
        )
        self.R5 = ReLU()

        self.model6 = Sequential(

            Conv2d(in_channels=256, out_channels=256, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(256),
            ReLU(),
            Conv2d(in_channels=256, out_channels=256, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(256),
            ReLU(),
        )
        self.R6 = ReLU()

        self.model7 = Sequential(

            Conv2d(in_channels=256, out_channels=512, kernel_size=(3, 3), stride=2, padding=1),
            BatchNorm2d(512),
            ReLU(),
            Conv2d(in_channels=512, out_channels=512, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(512),
            ReLU(),
        )
        self.en3 = Sequential(
            Conv2d(in_channels=256, out_channels=512, kernel_size=(1, 1), stride=2, padding=0),
            BatchNorm2d(512),
            ReLU(),
        )
        self.R7 = ReLU()

        self.model8 = Sequential(

            Conv2d(in_channels=512, out_channels=512, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(512),
            ReLU(),
            Conv2d(in_channels=512, out_channels=512, kernel_size=(3, 3), stride=1, padding=1),
            BatchNorm2d(512),
            ReLU(),
        )
        self.R8 = ReLU()
        self.aap = AdaptiveAvgPool2d((1, 1))
        self.flatten = Flatten(start_dim=1)
        self.fc = Linear(512, 1)
        self.sigmoid = nn.Sigmoid()
        self.sigmoid1 = nn.Sigmoid()
        self.sigmoid2 = nn.Sigmoid()
        self.sigmoid3 = nn.Sigmoid()
        self.fp1 = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Linear(256, 1),
            nn.BatchNorm1d(1),
            nn.ReLU(),
        )
        self.fp2 = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Linear(256, 1),
            nn.BatchNorm1d(1),
            nn.ReLU(),
        )

        self.l4 = Linear(1024, 128)
        self.R12 = ReLU()
        self.l5 = Linear(128, 32)
        self.R13 = ReLU()
        self.l6 = Linear(4, 1)
        self.l7 = Linear(2, 1)
        self.l8 = Linear(1024, 512)
        self.l15 = Linear(512,256)
        self.bn22 = nn.BatchNorm1d(256)
        self.l16 = Linear(256, 128)
        self.bn23 = nn.BatchNorm1d(128)
        self.l17 = Linear(128,1)
        self.l9 = Linear(128, 512)
        self.l13 = Linear(512,1024)
        self.l10 = Linear(2, 1)
        self.l14 = Linear(1024,512)
        self.l11 = Linear(512, 256)
        self.l12 = Linear(256, 1)
        self.R14 = ReLU()
        self.sig2 = nn.Sigmoid()
        self.GraphA = GAT(78, 78, 78, 0.2, 0.2, 4)
        self.BN30 = nn.BatchNorm1d(78)
        self.relu30 = nn.ReLU()
        self.lnrelu31 = nn.LeakyReLU()
        self.lgat1 = Linear(2340, 512)
        self.lnrelu32 = nn.LeakyReLU()
        self.bn1 = nn.BatchNorm1d(512)
        self.lgat2 = Linear(512, 256)
        self.lgat1M = Linear(312, 512)
        self.lnrelu33 = nn.LeakyReLU()
        self.bn2 = nn.BatchNorm1d(512)
        self.lgat2M = Linear(512, 256)
        self.dropout = nn.Dropout(0.2)
        self.bn = nn.BatchNorm1d(512)
        self.modelC = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.modelC2 = nn.Sequential(
            # 第一层卷积
            nn.Conv1d(in_channels=1, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),

            # 第二层卷积
            nn.Conv1d(in_channels=128, out_channels=128, kernel_size=6, stride=1, padding=3),
            # padding=3 以保持输出长度不变（假设输入长度足够）
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),

            # 第三层卷积
            nn.Conv1d(in_channels=128, out_channels=128, kernel_size=9, stride=1, padding=4),
            # padding=4 以保持输出长度不变（假设输入长度足够）
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),


            nn.AdaptiveAvgPool1d(1)
        )
    def forward(self,list_of_node,list_of_edge,list_of_nodeM,list_of_edgeM, smi_input, fas_input):
        x_gat = torch.zeros_like(list_of_node)
        for i in range(list_of_edge.size()[0]):
            a = list_of_edge[i]
            e = list_of_node[i]
            x_gat_1 = self.GraphA(e, a)
            x_gat_1 = self.BN30(x_gat_1)
            x_gat_1 = self.relu30(x_gat_1)
            x_gat[i] = x_gat_1#128.30.78
        x_gat = x_gat.view(x_gat.size(0), -1)#128.2340
        x_gatT = self.lgat1(x_gat)
        x_gatT = self.lnrelu32(x_gatT)
        x_gatT = self.bn1(x_gatT)
        x_gat = self.lgat2(x_gatT)

        #Motif graph
        x_gatM = torch.zeros_like(list_of_nodeM)
        for i in range(list_of_edgeM.size()[0]):
            aM = list_of_edgeM[i]
            eM = list_of_nodeM[i]
            x_gat_1M = self.GraphA(eM, aM)
            x_gat_1M = self.BN30(x_gat_1M)
            x_gat_1M = self.relu30(x_gat_1M)
            x_gatM[i] = x_gat_1M  # 128.30.78
        x_gatM = x_gatM.view(x_gatM.size(0), -1)  # 128.2340
        x_gatMM = self.lgat1M(x_gatM)
        x_gatMM = self.lnrelu33(x_gatMM)
        x_gatMM = self.bn2(x_gatMM)
        x_gatM = self.lgat2M(x_gatMM)


        # x_gat = self.sigmoid1(x_gat)
        # x = self.model0(fas_input)
        # f1 = x
        # x = self.model1(x)
        # x = x + f1
        # x = self.R1(x)
        #
        # f1_1 = x
        # x = self.model2(x)
        # x = x + f1_1
        # x = self.R2(x)
        #
        # f2_1 = x
        # f2_1 = self.en1(f2_1)
        # x = self.model3(x)
        # x = x + f2_1
        # x = self.R3(x)
        #
        # f2_2 = x
        # x = self.model4(x)
        # x = x + f2_2
        # x = self.R4(x)
        #
        # f3_1 = x
        # f3_1 = self.en2(f3_1)
        # x = self.model5(x)
        # x = x + f3_1
        # x = self.R5(x)
        #
        # f3_2 = x
        # x = self.model6(x)
        # x = x + f3_2
        # x = self.R6(x)
        #
        # f4_1 = x
        # f4_1 = self.en3(f4_1)
        # x = self.model7(x)
        # x = x + f4_1
        # x = self.R7(x)
        #
        # f4_2 = x
        # x = self.model8(x)
        # x = x + f4_2
        # x = self.R8(x)
        #
        # # 最后3个
        # x = self.aap(x)
        # x = self.flatten(x)
        # x = self.fc(x)
        # x = self.dropout(x)
        # x = self.sigmoid2(x)
        # x_out =torch.cat((x, x_gat,hash1,ecfp), dim=1)
        # x_out = self.l6(x_out)
        # x_z =  (hash1 +ecfp)*0.1
        #x_out = x + x_gat+x_z+x_gatM
        # x_out = x + x_gat
        #x_out = x_gat + x_gatM + x_z
        fas_input = fas_input.unsqueeze(1)
        fas_input = self.modelC2(fas_input)
        fas_input = fas_input.squeeze(-1)
        x_t = self.l9(fas_input)
        x_t = self.l13(x_t)
        x = self.l14(x_t)
        #x = self.l11(x)
        #x = self.l12(x)
        x_d = torch.cat((x_gatMM, x_gatT), dim=1)
        x_out = torch.cat((x_gatM, x_gat, x), dim=1)
        x_out = self.l8(x_out)
        x_out = self.bn(x_out)
        x_out = self.lnrelu31(x_out)
        x_out = self.l15(x_out)
        x_out = self.bn22(x_out)
        x_out = self.lnrelu31(x_out)
        x_out = self.l16(x_out)
        x_out = self.bn23(x_out)
        x_out = self.lnrelu31(x_out)
        x_out = self.l17(x_out)
        x_out = self.sigmoid3(x_out)
        x_out = x_out.squeeze()
        x_Tsne = torch.cat((x_d,x_t),dim=1)

        calculator = SimilarityMatrixCalculator(sigma=1.0, svd_dim=50)


        x_d_similarity = calculator.compute_similarity_matrix(x_d)

        smi_similarity = calculator.compute_similarity_matrix(smi_input)

        x_t_similarity = calculator.compute_similarity_matrix(x_t)


        fas_similarity = calculator.compute_similarity_matrix(fas_input)
        return x_out,x_d,x_t,smi_similarity,x_d_similarity,fas_similarity,x_t_similarity,x_Tsne