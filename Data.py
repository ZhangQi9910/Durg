import torch
import dataset
class Data():
    def __init__(self):
        super(Data, self).__init__()
        list_of_node, list_of_edge, list_of_nodeM, list_of_edgeM, smi_input, fas_input, df_interaction, bb = dataset.all_data()
        self.Y = df_interaction
        dict_data = {
                     "list_of_node":list_of_node,
                     "list_of_edge":list_of_edge,
                     "list_of_nodeM":list_of_nodeM,
                     "list_of_edgeM":list_of_edgeM,
                     "smi_input": smi_input,
                     "fas_input": fas_input,
                     "df_interaction": df_interaction,
                     "bb": bb

        }
        self.dict_data = dict_data

    def __getitem__(self, idx):
        # item = {key: torch.tensor(value[idx]) for key, value in self.dict_data.items()}
        item = {
            key: torch.tensor(value[idx]) if not isinstance(value[idx], torch.Tensor) else value[idx].clone().detach()
            for key, value in self.dict_data.items()}
        return item
    def __len__(self):
        return len(self.Y)





