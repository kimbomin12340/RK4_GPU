import torch

print(f"PyTorch 버전: {torch.__version__}")
print(f"CUDA 가용 여부: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU 장치 이름: {torch.cuda.get_device_name(0)}")
    print(f"현재 PyTorch가 인식한 CUDA 버전: {torch.version.cuda}")

    # 간단한 텐서 연산 테스트
    x = torch.rand(5, 3).cuda()
    print("\nGPU 텐서 연산 성공!")
else:
    print("\nGPU를 인식하지 못했습니다. 드라이버나 설치 버전을 확인하세요.")