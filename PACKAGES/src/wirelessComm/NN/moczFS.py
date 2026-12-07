"""
learning the constellation for MOCZ under CFO and AWGN
# the model inputs are bits and outputs the zero locations
"""
import torch, math, torch.nn as nn
import torch.nn.functional as F

class MOCZConstellation(nn.Module):

    def __init__(self, K, R = None):
        super().__init__()

        self.K = K
        R = R or math.sqrt( 1 + math.sin(math.pi/K) ) # 1 + math.sqrt(2 * math.log(K) / K)
        self.register_buffer("grid", 2 * math.pi * torch.arange(K)/K)
        self.logr = nn.Parameter(torch.stack([ torch.full( (K,), -math.log(R)),   # bit 0
                                              torch.full( (K,) , math.log(R))])) # bit 1
        self.dtheta = nn.Parameter(torch.zeros(2, K))
        self.log_alpha = nn.Parameter(torch.zeros(()))

    def candidates(self):
        return torch.polar(self.logr.exp(), self.grid + self.dtheta)

    def zeros(self, bits):
        zc = self.candidates()
        return torch.where(bits.bool(), zc[1], zc[0])

    def coeffs(self, zeros):
        N = self.K * 2
        w = torch.polar(torch.ones(N), 2*math.pi*torch.arange(N)/N)
        X = torch.prod(w[None, : , None] - zeros[:, None, :], dim=-1)
        return torch.fft.fft(X)[:, :self.K+1]/N

    def transmit(self, x, E):
        e = x.abs().pow(2).sum(1, keepdim=True)
        return x * torch.sqrt(E / e)

    def decide(self, y): # soft logits, (B,K)
        zc = self.candidates()
        V = zc[..., None] ** torch.arange(y.shape[1])  # (2,K,K+1)
        Y = torch.einsum('bm,jkm->bjk', y, V).abs()
        Y = Y / V.abs().pow(2).sum(-1).sqrt() # noise-normalised
        return self.log_alpha.exp() * (Y[:, 0] ** 2 - Y[:, 1] ** 2)  # >0 means bit 1

    

class ChannelNN:

    def awgn(self, x, snr_db):
        s = math.sqrt(10 ** (-snr_db / 10) / 2)
        return x + torch.complex(torch.randn(x.shape), torch.randn(x.shape)) * s

    # def channel(self, sigTx, snr=20, p=0.86, L=1):
    #     noiseVar = torch.tensor(10**(-snr/10))
    #     h = torch.randn((sigTx.shape[0], L)) * torch.sqrt(p**torch.arange(L) / 2)
    #     N = sigTx.shape[-1] + h.shape[-1] - 1
    #     # print(h.shape, sigTx.shape, sigTx.shape[-1], N)
    #     # sigRx = nn.functional.conv1d(sigTx, h, padding=2)
    #     sigRx = torch.fft.ifft(
    #                 torch.fft.fft(sigTx, n=N) * torch.fft.fft(h, n=N)
    #             )
    #     # print(sigRx.shape)
    #     return sigRx + (torch.randn(sigRx.shape) + 1j * torch.randn(sigRx.shape)) * torch.sqrt(noiseVar/2)