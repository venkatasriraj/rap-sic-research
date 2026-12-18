"""
learning the constellation for MOCZ under CFO and AWGN
# the model inputs are bits and outputs the zero locations
"""
import torch, math, torch.nn as nn
import torch.nn.functional as F
import numpy as np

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

    @staticmethod
    def sample_snr(B, lo, hi):
        return lo + (hi - lo) * torch.rand(B)

    def coeffs(self, zeros):
        N = self.K * 2
        w = torch.polar(torch.ones(N), 2*math.pi*torch.arange(N)/N)
        X = torch.prod(w[None, : , None] - zeros[:, None, :], dim=-1)
        return torch.fft.fft(X)[:, :self.K+1]/N

    def transmit(self, x, E):
        e = x.abs().pow(2).sum(1, keepdim=True)
        return x * torch.sqrt(E / e)

    def decide(self, y, noiseVar): # soft logits, (B,K)
        zc = self.candidates()
        V = zc[..., None] ** torch.arange(y.shape[1])  # (2,K,K+1)
        Y = torch.einsum('bm,jkm->bjk', y, V).abs()
        Y = Y / V.abs().pow(2).sum(-1).sqrt() # noise-normalised
        return self.log_alpha.exp() * (Y[:, 0] ** 2 - Y[:, 1] ** 2) / noiseVar  # >0 means bit 1

    # in MOCZConstellation
    def decide_cfo(self, y, nv, phis, tau=1.0):
        zc = self.candidates()                                        # (2,K)
        rot = torch.polar(torch.ones_like(phis), -phis)               # (Q,)  zeros move by e^{-j phi}
        zq = zc[None] * rot[:, None, None]                            # (Q,2,K)
        V = zq[..., None] ** torch.arange(y.shape[1])                 # (Q,2,K,M)
        Y = torch.einsum('bm,qjkm->bqjk', y, V).abs()
        Y = Y / V.abs().pow(2).sum(-1).sqrt()
        Y2 = Y ** 2 / nv.reshape(-1, 1, 1, 1) if torch.is_tensor(nv) and nv.ndim else Y ** 2 / nv
        resid = Y2.min(dim=2).values.sum(-1)                          # (B,Q) total residual per phi_q
        w = torch.softmax(-tau * resid, dim=1)                        # soft phi estimate
        stat = Y2[:, :, 0] - Y2[:, :, 1]                              # (B,Q,K), >0 -> bit 1
        return self.log_alpha.exp() * (w[..., None] * stat).sum(1)    # (B,K)
        






    
    


class UtilityFunctions:

    @staticmethod
    def moczDemodulate(y, zc):
        V = zc[..., None] ** np.arange(len(y))
        Y = np.abs(V @ y) / np.sqrt( np.abs(V)**2 ).sum(-1)
        return ( Y[0]**2 > Y[1]**2 ).astype(int)

    @staticmethod
    def moczModulate(bits, zc, E):
        zeros = np.where(bits.astype(bool), zc[1], zc[0])
        x = np.poly(zeros)[::-1]
        return x * np.sqrt(E / np.sum( np.abs(x)**2 ))

    @staticmethod
    def loadConstellation(path, snr=6):
        d = np.load[path]
        zc = d['candidates']
        if zc.ndim == 3:
            i = np.argmin( np.abs(d['snr'] - snr) )
            zc = zc[i]
        return zc, int(d['K']), float(d['ENERGY'])

    @staticmethod
    def saveConstellation(model, path, snr_dB, ENERGY, **meta):
        zc = model.candidates().detach().cpu().numpy()
        np.savez_compressed(
            path, 
            candidates = zc, K = model.K, 
            SNR_dB = snr_dB, 
            ENERGY = ENERGY, **meta
        )

    @staticmethod
    def saveBanks(self, models, path, snr_list, ENERGY, **meta):
        cands = np.stack( [m.candidates().detach().cpu().numpy() for m in models] )
        np.savez_compressed(
            path,
            candidates = cands, K = models[0].K, 
            SNR_dB = np.asarray(snr_list),
            ENERGY = ENERGY, **meta
        )

    @staticmethod
    def saveMOCZconstellation(system, path, **meta):
        np.savez_compressed(
            path,
            candidates = system.zeroCollection,
            K = system.K,
            R = system.R
        )


    
    
    
class ChannelNN:

    @staticmethod
    def awgn(x, snr_db):
        snr = torch.as_tensor(snr_db, dtype=torch.float32)
        nv = 10 ** (-snr / 10)
        nv = nv[:, None] if nv.ndim else nv
        noise = torch.complex(torch.randn(x.shape), torch.randn(x.shape))
        return x + noise * torch.sqrt(nv / 2), nv

    @staticmethod
    def CFO(x, phi=None, phi_max=math.pi):
        B, M = x.shape
        if phi is None:
            phi = ( 2 * torch.rand(B) - 1 ) * phi_max
        m = torch.arange(M)
        return x * torch.exp(1j * phi[:, None] * m[None, :]), phi

    def __call__(self, x, snr_db, cfo=False, phi=None, phi_max=math.pi):
        phi_out = None
        if cfo:
            x, phi_out = self.CFO(x, phi, phi_max)
        y, noiseVar = self.awgn(x, snr_db)
        return y, noiseVar, phi_out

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