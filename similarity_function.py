import torch


class SimilarityMatrixCalculator:
    def __init__(self, sigma=5.0, svd_dim=150):
        self.sigma = sigma
        self.svd_dim = svd_dim

    def _svd_reduce(self, feature_matrix):
        # 检查并替换非有限值
        if not torch.isfinite(feature_matrix).all():
            feature_matrix = torch.nan_to_num(feature_matrix, nan=0.0, posinf=1e6, neginf=-1e6)
            print("Warning: non-finite values detected and replaced in feature_matrix")

        # 进行 SVD
        U, S, V = torch.linalg.svd(feature_matrix, full_matrices=False)

        # 避免 svd_dim 大于实际维度
        k = min(self.svd_dim, U.shape[1], S.shape[0])
        U_k = U[:, :k]
        S_k = S[:k]

        # 构建降维矩阵
        reduced_matrix = U_k @ torch.diag(S_k)
        return reduced_matrix

    def compute_similarity_matrix(self, feature_matrix1, feature_matrix2=None):
        if feature_matrix2 is None:
            feature_matrix2 = feature_matrix1

        feature_matrix1_reduced = self._svd_reduce(feature_matrix1)
        feature_matrix2_reduced = self._svd_reduce(feature_matrix2)

        # 计算距离并转化为相似度
        dist_sq = torch.cdist(feature_matrix1_reduced, feature_matrix2_reduced, p=2) ** 2
        similarity_matrix = torch.exp(-dist_sq / (2 * self.sigma ** 2))

        return similarity_matrix

