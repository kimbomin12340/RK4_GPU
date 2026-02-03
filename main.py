import torch
import numpy as np
import time
import matplotlib.pyplot as plt


# 기존 사용자 모듈 임포트
from variables import initialize_params
from bz_grid import bz_grid_torch
from fourier import fourier
from tanh_window import tanh_window
from params_gpu import convert_to_gpu
from time_evolution import time_evolution_gpu

# 앞에서 우리가 정의한 GPU용 함수들 (한 파일에 모아두거나 임포트)
# from time_evolution_gpu import time_evolution_gpu, convert_to_gpu

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용 중인 장치: {device} ({torch.cuda.get_device_name(0)})")

    # 1. CPU에서 기본 파라미터 로드 및 GPU 이사
    cpu_params = initialize_params()
    params = convert_to_gpu(cpu_params)  # 모든 상수를 GPU 텐서로 변환

    # 2. 시뮬레이션 설정
    nk = 200  # GPU에서는 60~100으로 늘려도 아주 빠릅니다.
    Tot_time = 2 * np.pi / cpu_params.w0 * 20
    nstep = 6000
    total_term = np.linspace(0, Tot_time, nstep)
    t_int = total_term[1] - total_term[0]

    # 3. K-grid 생성 및 GPU 전송
    k_tensor= bz_grid_torch(b_1=cpu_params.b_1, b_2=cpu_params.b_2, Nk=nk, device=device)

    # 4. GPU Time Evolution 실행
    start = time.perf_counter()

    # [핵심] 모든 k-point를 배치 처리하는 GPU 버전 호출
    # 결과값 current_gpu는 (nt, 3) 형태의 complex128 텐서
    current= time_evolution_gpu(k_tensor, total_term, t_int, params)

    plt.plot(total_term, current[:, 0].real)
    plt.show()

    # 5. 후처리 (FFT 및 시각화 - 기존 코드 활용)
    polarization = np.array([1, 0, 0])  # 보고 싶은 편광 방향

    win_func = tanh_window(total_term, Tot_time, smoothness=100)
    current_windowed = current * win_func[:, np.newaxis]

    omega, p_fft_current = fourier(current_windowed, total_term - Tot_time / 2, polarization)
    I_current = (omega ** 2) * np.abs(p_fft_current) ** 2
    angle_w = omega / cpu_params.w0

    end = time.perf_counter()
    print(f"시뮬레이션 소요 시간: {end - start:.3f} 초 (GPU 가속)")

    mask = (angle_w > 0) & (angle_w <= 50)  # 양수 주파수만 선택

    masks = [(angle_w > 0) & (angle_w <= 50),
             (angle_w > 0) & (angle_w <= 30),
             (angle_w > 0) & (angle_w <= 10)]

    for mask in masks:
        plt.figure(figsize=(6, 4))
        plt.semilogy(angle_w[mask], I_current[mask])
        plt.xlabel("Harmonic Order")
        plt.ylabel("Intensity")
        plt.grid(True, which='both', linestyle='--', alpha=0.3)

        # 홀수 harmonic 표시
        max_order = int(angle_w[mask].max())
        for n in range(1, max_order + 1, 2):
            plt.axvline(x=n, color='gray', linestyle='--', alpha=0.5)

        plt.show()