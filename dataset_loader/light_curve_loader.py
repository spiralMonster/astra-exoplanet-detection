from diskcache import Cache
import torch
import numpy as np
from PIL import Image

raw_cache=Cache("./cache")


@raw_cache.memoize(typed=True)
def load_light_curve(filepath:str) -> torch.Tensor:
    img=Image.open(filepath)
    img=img.convert("L")
    img_numpy=np.array(img,dtype="float32")
    img_numpy/=255.0
    img_tensor=torch.tensor(img_numpy,dtype=torch.float32)
    img_tensor=img_tensor.unsqueeze(0)

    return img_tensor
