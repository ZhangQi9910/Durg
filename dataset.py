import numpy as np
import pandas as pd
import pickle
import torch
from graph_structure_tool import smile_to_graph, adjust_node, adjust_edge, smiles_to_Molgraph, f2f_to_adjacency_matrix, \
    adjust_Medge, adjust_Mnode


def preprocess_sequences(sequences, seq_dict, ngram, max_len=None):
    if max_len is None:
        max_len = max(len(seq) for seq in sequences)

    seq_input = []
    for seq in sequences:
        sequence_numerical = np.zeros(max_len, dtype=int)
        for j in range(len(seq) - ngram + 1):
            key = seq[j:j + ngram]
            sequence_numerical[j] = seq_dict.get(key, 0)
        seq_input.append(sequence_numerical)

    seq_input = np.array(seq_input)
    seq_input = torch.from_numpy(seq_input)
    return seq_input, max_len


def resample_dataframe(df):
    # Separate majority and minority classes
    df_majority = df[df['label'] == 0]
    df_minority = df[df['label'] == 1]

    # Determine the number of samples needed to balance the dataset
    num_majority = len(df_majority)
    num_minority = len(df_minority)

    # Calculate the upsampling factor
    upsample_factor = num_majority // num_minority + 1  # Using // to ensure integer division and +1 to cover remainder

    # Upsample minority class by repeating the samples
    df_minority_upsampled = df_minority.loc[np.repeat(df_minority.index.values, upsample_factor)][:num_majority]

    # Combine majority class with upsampled minority class
    df_upsampled = pd.concat([df_majority, df_minority_upsampled])

    # Shuffle rows
    df_upsampled = df_upsampled.sample(frac=1, random_state=42).reset_index(drop=True)

    return df_upsampled


def all_data():
    list_of_node = []
    list_of_edge = []
    list_of_nodeM = []
    list_of_edgeM = []

    csv_path = './data/DTI.csv'
    df = pd.read_csv(csv_path)

    # Resample the dataframe to balance classes
    #df = resample_dataframe(df)

    smiles = df['SMILES'].tolist()
    fasta = df['fasta'].tolist()
    df_interaction = df['label']
    bb = df['bb']

    # Load mapping dictionaries
    with open('./data/fas_dict.pickle', "rb") as f:
        fas_dict = pickle.load(f)
    with open('./data/smi_dict.pickle', "rb") as f:
        smi_dict = pickle.load(f)

    # Calculate maximum lengths
    fas_max_len = max(len(seq) for seq in fasta)
    smi_max_len = max(len(seq) for seq in smiles)

    # Cache for SMILES and FASTA conversions
    smiles_cache = {}
    fasta_cache = {}

    for item in smiles:
        if item not in smiles_cache:
            print(item)
            # Graph Neural Network features
            features, edge_tensor = smile_to_graph(item)
            features = torch.tensor(np.array(features))
            features = adjust_node(features)
            edge_tensor = torch.tensor(np.array(edge_tensor))
            edge_tensor = adjust_edge(edge_tensor)

            # Motif Graph Neural Network features
            nodem, edgem = smiles_to_Molgraph(item)
            stacked_tensor = torch.stack(list(edgem), dim=0)
            M_edge_tensor = f2f_to_adjacency_matrix(stacked_tensor)
            M_edge_tensor = adjust_Medge(M_edge_tensor)
            M_features = torch.tensor(np.array(nodem))
            z = torch.zeros(M_features.size(0), 78)
            z[:, :M_features.size(1)] = M_features
            z = adjust_Mnode(z)

            smiles_cache[item] = (features, edge_tensor, z, M_edge_tensor)

        list_of_node.append(smiles_cache[item][0])
        list_of_edge.append(smiles_cache[item][1])
        list_of_nodeM.append(smiles_cache[item][2])
        list_of_edgeM.append(smiles_cache[item][3])

    # Process FASTA sequences
    fas_input, _ = preprocess_sequences(fasta, fas_dict, ngram=3, max_len=fas_max_len)

    # Process SMILES sequences (if needed separately, though already processed above)
    smi_input, _ = preprocess_sequences(smiles, smi_dict, ngram=1, max_len=smi_max_len)

    # Return processed data
    return list_of_node, list_of_edge, list_of_nodeM, list_of_edgeM, smi_input, fas_input, df_interaction, bb


# Call the function
all_data()