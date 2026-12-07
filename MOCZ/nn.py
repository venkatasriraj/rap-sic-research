"""
implementation NN based constellation learning
B: batch size
"""
import torch, torch.nn as nn, torch.nn.functional as F
from wirelessComm import MOCZConstellation, ChannelNN
import matplotlib.pyplot as plt

K, B, steps, snr = 16, 512, 5000, 6.0
model = MOCZConstellation(K)
chNN = ChannelNN()
opt = torch.optim.Adam(model.parameters(), lr=5e-3)

for step in range(steps):
    bits = torch.randint(0, 2, (B, K)).float()
    y = chNN.awgn(model.transmit(model.coeffs(model.zeros(bits)), E=K + 1), snr)
    logits = model.decide(y)
    loss = F.binary_cross_entropy_with_logits(logits, bits)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0:
        ber = ((logits > 0).float() != bits).float().mean().item()
        print(f"step {step}  loss {loss.item():.4f}  BER {ber:.4f}")

