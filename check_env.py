import torch, torchvision, sys

print("Python :", sys.version)
print("torch :", torch.__version__, "| torchvision :", torchvision.__version__)
print("MPS disponible :", torch.backends.mps.is_available())