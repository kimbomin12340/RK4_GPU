import torch
import time
from genhk import genhk_torch
from gendhk import gendhk_torch
from Atfd import Atfd_torch
from rk4n import rk4n_torch

def time_evolution_gpu(k_tensor, total_term, t_int, params):
    """
    k_tensor: (nk, 3) - GPU에 올라가 있는 k-grid
    total_term: (nt,) - 시간 배열
    params: convert_to_gpu로 변환된 GPU 냉장고
    """
    nk = k_tensor.shape[0]
    nt = len(total_term)
    device = k_tensor.device
    norb = params.norb
    Tot_time = total_term[-1] - total_term[0]

    # 1. 초기 상태 설정 (t=0 Hamiltonian 대각화)
    # 모든 k점에 대해 동시에 Hamiltonian 생성 (nk, norb, norb)
    H0 = genhk_torch(k_tensor, params)

    # CPU로 내려서 대각화
    eigvals, eigvecs = torch.linalg.eigh(H0.cpu())

    # 다시 GPU로
    eigvals = eigvals.to(device)
    eigvecs = eigvecs.to(device)


    # 파동함수 초기화 (nk, norb)
    psi_up = eigvecs[:, :, 1].clone()  # 1번 밴드
    psi_down = eigvecs[:, :, 0].clone()  # 0번 밴드

    # 페르미-디락 분포 계산 (모든 k에 대해 동시에)
    # eigvals: (nk, norb)
    x1 = (eigvals[:, 1] - params.e_fermi) / (params.kB_au * params.Temper)
    x2 = (eigvals[:, 0] - params.e_fermi) / (params.kB_au * params.Temper)
    f1 = 1.0 / (1.0 + torch.exp(x1))
    f2 = 1.0 / (1.0 + torch.exp(x2))

    # 결과 저장을 위한 텐서 (nt, 3)
    current = torch.zeros((nt, 3), dtype=torch.complex128, device=device)

    print(f"GPU 시뮬레이션 시작... (RTX 4060 가동)")
    start_time = time.time()

    # 2. 메인 타임 루프
    for it in range(nt):
        t = total_term[it] # 현 시간 t

        # 레이저 필드 적용된 k(t)
        At = Atfd_torch(t, Tot_time, params)
        kt = k_tensor + At  # (nk, 3)

        # 현재 시점의 Velocity Operator (3, nk, norb, norb)
        dHk = gendhk_torch(kt, params)


        # 페르미 분포 곱해서 전체 k-sum 결과 저장
        # (v1 * f1) 에서 f1이 (nk,)이므로 연산 시 주의: 여기서는 k-sum까지 einsum에서 끝냄
        # 수식 보정: f1을 포함한 einsum
        v1_final = torch.einsum('k, ki, dkij, kj -> d', f1, psi_up.conj(), dHk, psi_up)
        v2_final = torch.einsum('k, ki, dkij, kj -> d', f2, psi_down.conj(), dHk, psi_down)

        current[it] = (v1_final + v2_final)

        # 3. RK4 업데이트 (마지막 스텝 제외)
        if it < nt - 1:
            t_half = t + 0.5 * t_int
            t_next = t + t_int

            # 각 시점의 Hamiltonian 배치 (nk, norb, norb)
            H1 = genhk_torch(kt, params)
            H2 = genhk_torch(k_tensor + Atfd_torch(t_half, Tot_time, params), params)
            H3 = genhk_torch(k_tensor + Atfd_torch(t_next, Tot_time, params), params)

            # 배치 RK4 실행
            psi_up = rk4n_torch(H1, H2, H3, t_int, psi_up)
            psi_down = rk4n_torch(H1, H2, H3, t_int, psi_down)

            psi_up = psi_up / torch.norm(psi_up, dim=1, keepdim=True)
            psi_down = psi_down / torch.norm(psi_down, dim=1, keepdim=True)

    torch.cuda.synchronize()  # 모든 연산이 끝날 때까지 대기
    print(f"time evolution 완료! 소요 시간: {time.time() - start_time:.4f}초")

    return current.cpu().numpy()  # 최종 결과만 CPU로