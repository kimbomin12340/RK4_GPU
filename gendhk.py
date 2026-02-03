import torch
from hpp import hpp_torch

def gendhk_torch(k_tensor, params):
    """
    k_tensor: (nk, 3)
    반환값: (3, nk, norb, norb) - x, y, z 방향 Velocity Operator 배치
    """
    nk = k_tensor.shape[0]
    device = k_tensor.device
    norb = params.norb
    # 1. 거리 및 벡터 계산 (genhk_torch와 동일)
    dr_atoms = params.atom_pos.unsqueeze(0) - params.atom_pos.unsqueeze(1)
    d_vecs = params.U.view(-1, 1, 1, 3) + dr_atoms.unsqueeze(0)

    dx, dy, dz = d_vecs[..., 0], d_vecs[..., 1], d_vecs[..., 2]
    d_norms = torch.norm(d_vecs, dim=-1)

    # 2. 마스크 및 Hopping (nk와 무관하므로 미리 계산 가능)
    mask = (d_norms <= params.cutoff) & (d_norms > 1e-9)
    hpp_val = hpp_torch(d_vecs, params) * mask

    # 3. Phase 계산 (nk, n_hop, norb, norb)
    inexp = (k_tensor.view(nk, 1, 1, 1, 3) * d_vecs.view(1, -1, norb, norb, 3)).sum(dim=-1)
    phase = torch.exp(1j * inexp)
    # 4. dH 조립 (Velocity Operator)
    # common: (nk, n_hop, norb, norb)
    common = (hpp_val.unsqueeze(0) * phase) * mask.unsqueeze(0).to(torch.complex128)

    dH = torch.zeros((3, nk, params.norb, params.norb), dtype=torch.complex128, device=device)

    # x, y, z 방향별로 합산
    # 'ahij, hij -> aij' (h: n_hop 방향 합산)
    dH[0] = -1j * torch.sum(common * dx.to(torch.complex128), dim=1)
    dH[1] = -1j * torch.sum(common * dy.to(torch.complex128), dim=1)
    dH[2] = -1j * torch.sum(common * dz.to(torch.complex128), dim=1)

    return dH