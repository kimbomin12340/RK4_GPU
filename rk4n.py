import torch
from fcn import fcn_torch

def rk4n_torch(H1, H2, H3, dt, psi):
    """
    H1, H2, H3: (nk, norb, norb) - GPU에 있는 해밀토니안 배치
    psi: (nk, norb) - 현재 파동함수 배치
    """
    h = dt

    # k1
    k1 = h * fcn_torch(H1, psi)

    # k2
    k2 = h * fcn_torch(H2, psi + 0.5 * k1)

    # k3
    k3 = h * fcn_torch(H2, psi + 0.5 * k2)

    # k4
    k4 = h * fcn_torch(H3, psi + k3)

    # 파동함수 업데이트
    psi_new = psi + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    # Norm 보존 (매우 중요)
    norm = torch.norm(psi_new, dim=1, keepdim=True)
    return psi_new / norm