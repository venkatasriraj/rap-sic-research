"""
implementation NN based constellation learning
B: batch size
- Train the model at SNR which has BER around 0.01 to 0.001

"""
import torch, torch.nn.functional as F
from wirelessComm import MOCZConstellation, ChannelNN, UtilityFunctions
import os, math

save_dir = 'results/modelParams'
os.makedirs(save_dir, exist_ok=True)

K, B, steps = 16, 512, 5000
model = MOCZConstellation(K)
chNN = ChannelNN()
helperFunctions = UtilityFunctions()
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
ENERGY = K + 1
SNR_dB = [8.0]
SNRconst = False

if SNRconst:
    for snr in SNR_dB:
        path = os.path.join(save_dir, f"mocz_K{K}_snr{snr}.npz")
        for step in range(steps):
            bits = torch.randint(0, 2, (B, K)).float()
            # y, noiseVar, phi_out = chNN( model.transmit(model.coeffs(model.zeros(bits)), ENERGY), snr, awgn=True ) 
            y, noiseVar, phi_out = chNN( model.transmit(model.coeffs(model.zeros(bits)), ENERGY), snr, awgn=False, cfo=True )
            logits = model.decide(y, noiseVar)
            loss = F.binary_cross_entropy_with_logits(logits, bits)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 1000 == 0:
                ber = ((logits > 0).float() != bits).float().mean().item()
                print(f"SNR: {snr} - step {step}  loss {loss.item():.4f}  BER {ber:.4f}")

        helperFunctions.saveConstellation(model, path, snr_dB=snr, ENERGY=ENERGY)
        print('Model saved')


phi_max_final = 2 * math.pi # math.pi / K
for step in range(steps):
    phi_max = phi_max_final * min(1.0, step / (1 * steps))     # curriculum
    bits = torch.randint(0, 2, (B, K)).float()
    x = model.transmit(model.coeffs(model.zeros(bits)), E=K + 1)
    snr = model.sample_snr(B, 25.0, 30.0)
    y, nv, phi = chNN(x, snr, cfo=True, phi_max=phi_max)
    phis = torch.linspace(-phi_max_final, phi_max_final, 33)
    logits = model.decide_cfo(y, nv, phis)                       # or model.decide(y, nv) for plain
    loss = F.binary_cross_entropy_with_logits(logits, bits)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        ber = ((logits > 0).float() != bits).float().mean().item()
        print(f"step {step}  loss {loss.item():.4f}  BER {ber:.4f}")
