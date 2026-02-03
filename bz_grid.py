import torch

def bz_grid_torch(b_1, b_2, Nk, device):
    # b_1, b_2를 텐서로 변환
    b1 = torch.tensor(b_1, device=device)
    b2 = torch.tensor(b_2, device=device)

    indices = torch.arange(-Nk // 2, Nk // 2, device=device)
    # meshgrid를 사용하여 루프 없이 k-grid 생성
    ikx, iky = torch.meshgrid(indices, indices, indexing='ij')

    # ( Nk*Nk, 1) * (3,)형태의 연산으로 k_list 생성
    k_list = (ikx.flatten().unsqueeze(1) / Nk) * b1 + \
             (iky.flatten().unsqueeze(1) / Nk) * b2

    return k_list  # (Nk^2, 3)