# train.py
import torch
from torch.utils.data import DataLoader
from dataset import mmWaveExerciseProjectDataset
from models import PIBNet
from pib_loss import PIBLossEngine


def run_project_pipeline(data_root_dir):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_set = mmWaveExerciseProjectDataset(data_root=data_root_dir, split='train')
    val_set = mmWaveExerciseProjectDataset(data_root=data_root_dir, split='val')

    train_loader = DataLoader(train_set, batch_size=4, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False)

    model = PIBNet().to(device)
    loss_engine = PIBLossEngine()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    model.train()
    for epoch in range(1):
        for X, pose_gt, q_gt in train_loader:
            X, pose_gt, q_gt = X.to(device), pose_gt.to(device), q_gt.to(device)

            optimizer.zero_grad()
            pred_pose, pred_qa = model(X)

            total_loss, l_pose, l_qa = loss_engine(pred_pose, pose_gt, pred_qa, q_gt)
            total_loss.backward()
            optimizer.step()

            print({total_loss.item()} , {l_pose.item()})
            break


    model.eval()

    for module in model.modules():
        if module.__class__.__name__.startswith('Dropout'):
            module.train()


    with torch.no_grad():
        for X_val, _, _ in val_loader:
            X_val = X_val.to(device)


            mc_runs = 5
            scores = []
            for _ in range(mc_runs):
                _, val_qa = model(X_val)
                scores.append(val_qa)

            scores_tensor = torch.stack(scores, dim=0)
            mean_score = scores_tensor.mean(dim=0)
            sigma_epistemic = scores_tensor.std(dim=0)

            for i in range(X_val.shape[0]):
                if sigma_epistemic[i].item() > 1.2:
                    print({sigma_epistemic[i].item()})
                else
                    print( {mean_score[i].item()}, {sigma_epistemic[i].item()})
            break


if __name__ == '__main__':

    REAL_DATA_PATH = "/mmFit_home_dataset/"
    run_project_pipeline(REAL_DATA_PATH)