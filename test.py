import torch

q = 3
kv_len = 5
mask = torch.tril(torch.ones(q, kv_len + q, dtype=torch.bool), diagonal=kv_len)
mask = mask.unsqueeze(0).unsqueeze(0)

print(mask)