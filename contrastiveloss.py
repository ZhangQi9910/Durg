import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
        def __init__(self):
            super(ContrastiveLoss, self).__init__()
            self.temperature = 0.5
            self.negative_sample_ratio = 1.0

        def forward(self, x_d, x_t, interaction_matrix):
            """
            x_d: Tensor of shape (num_drugs, embedding_dim), drug embeddings
            x_t: Tensor of shape (num_proteins, embedding_dim), protein embeddings
            interaction_matrix: Tensor of shape (num_drugs,) or (num_proteins,), indicating interactions
                                Assuming it's (num_drugs,) and each element represents interaction with corresponding protein.
            """
            num_drugs, embedding_dim = x_d.size()
            num_proteins = x_t.size(0)

            # Normalize embeddings
            x_d = F.normalize(x_d, dim=1)
            x_t = F.normalize(x_t, dim=1)

            # Find positive indices where interaction is 1
            positive_indices = torch.nonzero(interaction_matrix, as_tuple=False).squeeze()

            # Compute similarity for positive pairs
            pos_drug_embeddings = x_d[positive_indices]
            pos_protein_embeddings = x_t[positive_indices]
            pos_sim = torch.sum(pos_drug_embeddings * pos_protein_embeddings, dim=1) / self.temperature

            # Sample negative pairs
            num_positives = positive_indices.size(0)
            num_negatives = int(num_positives * self.negative_sample_ratio)
            negative_indices = self.sample_negatives(num_drugs, num_proteins, interaction_matrix, num_negatives)

            neg_drug_embeddings = x_d[negative_indices[:, 0]]
            neg_protein_embeddings = x_t[negative_indices[:, 1]]
            neg_sim = torch.sum(neg_drug_embeddings * neg_protein_embeddings, dim=1) / self.temperature

            # Compute contrastive loss
            labels = torch.cat([torch.ones(num_positives), torch.zeros(num_negatives)], dim=0).to(x_d.device)
            logits = torch.cat([pos_sim, neg_sim], dim=0)
            loss = F.binary_cross_entropy_with_logits(logits, labels)

            return loss

        def sample_negatives(self, num_drugs, num_proteins, interaction_matrix, num_negatives):
            # Create a mask of non-interacting pairs
            non_interaction_mask = (interaction_matrix == 0)

            # Generate all possible (drug, protein) pairs
            all_pairs = torch.tensor([(i, j) for i in range(num_drugs) for j in range(num_proteins)], dtype=torch.long)

            # Filter out the interacting pairs using the mask
            non_interacting_pairs = all_pairs[non_interaction_mask[all_pairs[:, 0]]]

            # Randomly sample negative pairs
            return non_interacting_pairs[torch.randperm(non_interacting_pairs.size(0))[:num_negatives]]


