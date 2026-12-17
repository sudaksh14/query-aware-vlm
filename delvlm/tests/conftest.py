"""The equivalence tests compare paths that may pick different GPU kernels (batch sizes differ). On Ampere and later,
PyTorch runs convolutions in TF32 by default (cudnn.allow_tf32 = True, ~1e-3 relative): enough to break fp32
tolerances through a deep convnet (MobileNetV5) or CLIP's patch-embedding conv. Tests check the logic in full fp32."""
import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
