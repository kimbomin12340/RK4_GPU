import torch
from hpp import hpp_torch

def genhk_torch(k_tensor, params):
    """
    k_tensor: (nk, 3) 형상의 GPU 텐서
    params: GPU 텐서들을 속성으로 가진 객체
    """
    nk = k_tensor.shape[0]
    norb = params.norb
    device = k_tensor.device

    # 1. 원자 간 거리 및 벡터 계산
    # dr_atoms: (norb, norb, 3)
    dr_atoms = params.atom_pos.unsqueeze(0) - params.atom_pos.unsqueeze(1)
    # d_vecs: (n_hop, norb, norb, 3)
    d_vecs = params.U.view(-1, 1, 1, 3) + dr_atoms.unsqueeze(0)

    # 2. 거리 d 계산 (nk와 독립적이므로 효율적)
    d_norms = torch.norm(d_vecs, dim=-1)  # (n_hop, norb, norb)
    mask = (d_norms <= params.cutoff) & (d_norms > 1e-9)

    # 3. Phase 계산 (Vectorized Inner Product)
    # k_tensor: (nk, 3), d_vecs: (n_hop, norb, norb, 3)
    # einsum을 사용하여 모든 k와 모든 d_vec 간의 내적을 한 번에 계산
    # 'at,hijn->athij' : a(nk), t(3), h(n_hop), i(norb), j(norb), n(3)
    inexp = (k_tensor.view(nk, 1, 1, 1, 3) * d_vecs.view(1, -1, norb, norb, 3)).sum(dim=-1)
    phase = torch.exp(1j * inexp)


    # 4. Hopping 계산
    # hpp_val: (n_hop, norb, norb)
    hpp_val = hpp_torch(d_vecs, params) * mask.to(torch.complex128)

    # 5. 모든 Hopping(n_hop)에 대해 합산하여 nk개의 Hamiltonian 생성
    # H_off shape: (nk, norb, norb)
    H_off = -torch.einsum('hij,ahij->aij', hpp_val, phase)

    # 6. Diagonal (On-site energy)
    # H_off의 대각 성분에 배치 연산으로 더해줌
    diag_val = params.e_fermi + params.w_func
    indices = torch.arange(norb, device=device)
    H_off[:, indices, indices] -= diag_val


    return H_off