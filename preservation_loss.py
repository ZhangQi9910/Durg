import torch

class PreservationLoss:
    def __init__(self):


    def standardize_matrix(self, matrix):
        matrix_mean = matrix.mean()
        matrix_std = matrix.std()
        standardized_matrix = (matrix - matrix_mean) / matrix_std
        return standardized_matrix

    def calculate_preservation_loss(self,smi_similarity, x_d_similarity, fas_similarity, x_t_similarity):

        # 对所有相似性矩阵进行标准化
        smi_standardized = self.standardize_matrix(smi_similarity)
        x_d_standardized = self.standardize_matrix(x_d_similarity)
        fas_standardized = self.standardize_matrix(fas_similarity)
        x_t_standardized = self.standardize_matrix(x_t_similarity)


        smi_loss = torch.mean(torch.abs(1 - torch.sum(smi_standardized * x_d_standardized, dim=1)))
        fas_loss = torch.mean(torch.abs(1 - torch.sum(fas_standardized * x_t_standardized, dim=1)))


        loss = (smi_loss + fas_loss) / 2
        return loss

