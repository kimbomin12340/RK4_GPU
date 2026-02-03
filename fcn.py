import torch


def fcn_torch(H_t, psi):
    """
    H_t: (nk, norb, norb) - 모든 k점의 Hamiltonian 배치
    psi: (nk, norb) - 모든 k점의 파동함수 배치
    """
    # 1. psi의 형상을 (nk, norb) -> (nk, norb, 1)로 확장 (행렬 곱을 위해)
    psi_ext = psi.unsqueeze(-1)

    # 2. 배치 행렬 곱 수행: (nk, norb, norb) @ (nk, norb, 1) -> (nk, norb, 1)
    # torch.bmm은 'Batch Matrix Multiplication'의 약자입니다.
    res = torch.bmm(H_t, psi_ext)

    # 3. 다시 원래 파동함수 형상인 (nk, norb)로 복구하고 -i 곱하기
    return -1j * res.squeeze(-1)