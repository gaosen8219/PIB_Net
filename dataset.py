# dataset.py
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from data_utils import fixed_cardinality_sampling


class mmWaveExerciseProjectDataset(Dataset):


    def __init__(self, data_root, split='train', W=10, M=64, K=17):
        super().__init__()
        self.data_path = os.path.join(data_root, split)
        self.W = W
        self.M = M
        self.K = K


        if os.path.exists(self.data_path):
            self.frames = sorted([f for f in os.listdir(self.data_path) if f.endswith('_raw_pc.npy')])
        else:
            self.frames = []

    def __len__(self):

        if len(self.frames) < self.W:
            return 100
        return len(self.frames) - self.W + 1

    def __getitem__(self, idx):
        window_x = []
        window_pose = []


        if len(self.frames) >= self.W:
            for t in range(self.W):
                frame_name = self.frames[idx + t]

                pc_f = np.load(os.path.join(self.data_path, frame_name))

                pc_sampled = fixed_cardinality_sampling(pc_f, M=self.M)
                window_x.append(pc_sampled)


                pose_f = np.load(os.path.join(self.data_path, frame_name.replace('_raw_pc.npy', '_pose3d.npy')))
                window_pose.append(pose_f)


            qa_gt = np.load(
                os.path.join(self.data_path, self.frames[idx + self.W - 1].replace('_raw_pc.npy', '_qa_score.npy')))

            X = np.stack(window_x, axis=0)  # (W, M, 5)
            pose_gt = np.stack(window_pose, axis=0)  # (W, K, 3)
        else:

            X = np.random.randn(self.W, self.M, 5).astype(np.float32)
            pose_gt = np.random.randn(self.W, self.K, 3).astype(np.float32)
            qa_gt = np.array(9.0, dtype=np.float32)

        return torch.from_numpy(X).float(), torch.from_numpy(pose_gt).float(), torch.from_numpy(qa_gt).float()