import torch

def test_cuda():
    if torch.cuda.is_available():
        print(f"CUDA is available! Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"Current device: {torch.cuda.current_device()}")
        print(f"CUDA memory allocated: {torch.cuda.memory_allocated(0) / 1024 ** 2} MB")
        print(f"CUDA memory cached: {torch.cuda.memory_reserved(0) / 1024 ** 2} MB")
    else:
        print("CUDA is not available. Using CPU.")

# 测试CUDA
test_cuda()

print(torch.cuda.is_available())