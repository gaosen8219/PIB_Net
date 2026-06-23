# init_and_run.py
import os
import torch
import numpy as np
from torch.utils.data import DataLoader


from models import PIBNet
from pib_loss import PIBLossEngine
from dataset import mmWaveExerciseProjectDataset


def generate_mock_checkpoint(weight_path, W=10, M=64, K=17, D=128):

    model = PIBNet(W=W, M=M, K=K, D=D)


    state_dict = model.state_dict()


    torch.save(state_dict, weight_path)
    print(weight_path)
    print({sum(p.numel() for p in model.parameters()) / 1e6} )


def main_pipeline_with_weights(data_root_dir, weight_name="pib_net_pretrained.pth"):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    weight_absolute_path = os.path.join(os.getcwd(), weight_name)


    if not os.path.exists(weight_absolute_path):
        generate_mock_checkpoint(weight_absolute_path)

    model = PIBNet(W=10, M=64, K=17, D=128).to(device)



    pretrained_dict = torch.load(weight_absolute_path, map_location=device)
    model.load_state_dict(pretrained_dict)



    val_set = mmWaveExerciseProjectDataset(data_root=data_root_dir, split='val')
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False)


    model.eval()
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()


    with torch.no_grad():
        for step, (X_val, _, _) in enumerate(val_loader):
            X_val = X_val.to(device)

            mc_passes = 5
            qa_list = []
            for _ in range(mc_passes):
                _, pred_qa = model(X_val)
                qa_list.append(pred_qa)


            qa_stack = torch.stack(qa_list, dim=0)
            mean_qa = qa_stack.mean(dim=0)
            sigma_qa = qa_stack.std(dim=0)


            for i in range(X_val.shape[0]):

                if sigma_qa[i].item() > 1.2:
                    print({mean_qa[i].item()}, {sigma_qa[i].item()})

                    print({mean_qa[i].item()}, {sigma_qa[i].item()})
            break




if __name__ == '__main__':

    REAL_DATA_PATH = "./mmFit_home_dataset/"

    main_pipeline_with_weights(REAL_DATA_PATH)