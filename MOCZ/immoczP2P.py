"""
NOTE: IM-MOCZ with Pilot-Zero analysis (FLAG = 0) was done and unable 
to achieve significant results. Although the result is novel, we're aiming
to achieve significant performance compared to pilot-zero method.

We identify S additional codebooks, that is each sector is divided into 
S further sub-sectors. 
Maximum possible S = ( (K-1) - initialAsymmetry ) / 2

mode = 0: SNR
     = 1: Eb/N0
"""
import numpy as np, os
from wirelessComm import (
    IMMOCZ, PerformanceParameters, SlowFadingChannel, IndexModulation,
    IMTemplate
)
L = 1
ch = SlowFadingChannel(noise_var=10**(-10/10), taps=L)
system = IndexModulation(K=32, S=4, zeta=1.15, Rj=1.044)
perParam = PerformanceParameters()
msgTx = np.random.randint(0, 2, system.K + system.bits_cluster)
indices = system.encodeSubcarriers(msgTx[:system.bits_cluster]) + system.subCarriers
sigTx = system.coeffCon(msgTx)
# l2_norm = np.linalg.norm(sigTx, ord=2)
# sigTx = (sigTx / l2_norm) * np.sqrt(system.K + L)

sigRx = ch.CFO(sigTx, noiseFlag=False, rotation=np.random.uniform(0, 2*np.pi))
sigRx, theta_est = system.fractionalCFOcorrection(sigRx)
sigRx, rotationEst, indexBits = system.juttedDecoding(sigRx)
msgRx = system.fftDizet(sigTx)

# results = system.simulator(int(1e3), perParam, ch, FLAG='CFO', noiseFlag=False)



# save_dir = f'results/simulation/IMMOCZ'
# os.makedirs(save_dir, exist_ok=True)
# initialAsymmetry, Ns = 5, 128
# K = 31
# FLAG, mode = 'FS_CFO', 1
# zetaJ, Rj = 1.15, 1.044
# EbN0 = np.arange(-5, 41, 5)
# L, noIter = 1, int(1e0)
# perParam = PerformanceParameters()
# maxS = int( np.ceil( np.log2(( (K-1) - initialAsymmetry )/2) ) ) 
# # print(maxS,  np.log2(( (K-1) - initialAsymmetry )/2) )
# for addBits in range(1, maxS):
#     system = IMMOCZ(K, 2**addBits, zetaJ, Rj, Ns, initialAsymmetry=initialAsymmetry)
# # energy per coefficient
#     ENERGY, infoBits = K + L, K + addBits
#     Rb_BW = infoBits / ENERGY
#     ber, per, papr, goodput, rotation = [], [], [], [], []
#     for ebn0 in EbN0:
#         if mode == 0:
#             snr = ebn0
#         else:
#             snr = ebn0 + 10 * np.log10(Rb_BW)
#         ch = SlowFadingChannel(noise_var=10**(-snr/10), taps=L)
#         results = system.simulator(noIter, perParam, ch, ENERGY, FLAG=FLAG)
#         ber.append(results['ber'])
#         per.append(1 - results['pcr'])
#         papr.append(results['papr'])
#         rotation.append(results['rotationEst'])
#         goodput.append(results['pcr'] * Rb_BW)
#     np.savez_compressed(
#         os.path.join(save_dir, f'S{2**addBits}_L{L}_{FLAG}.npz'),

#         SNR_dB = EbN0,
#         mode = mode,

#         BER = ber,
#         PER = per,
#         PAPR = papr,
#         ROTATIONEST = rotation,
#         GOODPUT = goodput,

#         K = K,
#         S = 2**addBits, initialAsymmetry = initialAsymmetry,
#         L = L, Ns = Ns, 
#         Rj = Rj, zetaJ  = zetaJ,
#         noIter = noIter
#     )
#     print(f'S: {2**addBits} done')

### ----- pilot-zero based IM-MOCZ implementation for higher goodput
# M = 2**np.arange(6)
# K, Q = 16, 32
# noIter = int(1e4)
# signalPower = 1
# SNR_dB = np.arange(-5, 51, 5)
# perParam = PerformanceParameters()
# berM, perM, paprM, rotationEstM, sectorEstM, msgEstM = {}, {}, {}, {}, {}, {}
# for m in M:
#     immoczSys = IMMOCZ(K, m)
#     blockLen = K + immoczSys.addBitsLen    
#     ber_snr, per_snr, papr_snr, rotationEst_snr, sectorEst_snr, msgEst_snr = {}, {}, {}, {}, {}, {}
#     for snr in SNR_dB:
#         noiseVar = signalPower * 10**(-snr/10)
#         ch = MultiPathFading(noiseVar)
#         BER, PCR, PAPR, rotationEst, sectorEst, msgEst = 0, 0, 0, 0, 0, 0
#         for _ in range(noIter):
#             rotation = np.random.uniform(0, 2*np.pi)
#             msgTx = np.random.randint(0, 2, blockLen)
#             sector = immoczSys.bin2dec(msgTx[:immoczSys.addBitsLen])

#             sigTx = immoczSys.coeffCon(msgTx)
#             sigPower = np.mean(np.abs(sigTx)**2)
#             sigTx /= np.sqrt(sigPower)

#             sigRx = ch.transmit(sigTx, rotation)
#             msgRx, sector_hat, rotation_hat = immoczSys.imDecoder(sigRx, Q)
#             BER += perParam.ber(msgRx, msgTx)
#             PCR += perParam.pcr(msgRx, msgTx)
#             PAPR += immoczSys.PAPR(sigTx)
#             rotationEst += abs(rotation - rotation_hat) / rotation
#             sectorEst += 1 if sector_hat != sector else 0
#             msgEst += perParam.ber(msgRx[immoczSys.addBitsLen:], msgTx[immoczSys.addBitsLen:])
#         ber_snr[snr] = BER / noIter
#         per_snr[snr] = 1 - PCR/noIter
#         papr_snr[snr] = PAPR / noIter
#         rotationEst_snr[snr] = rotationEst / noIter
#         sectorEst_snr[snr] = sectorEst / noIter
#         msgEst_snr[snr] = msgEst / noIter
#     print(f"Sub-sectors: {m} done")
#     berM[m] = ber_snr
#     perM[m] = per_snr
#     paprM[m] = papr_snr
#     rotationEstM[m] = rotationEst_snr
#     sectorEstM[m] = sectorEst_snr
#     msgEstM[m] = msgEst_snr

# plt.figure(1, dpi=800)
# for k, v in berM.items():
#     plt.semilogy(v.keys(), v.values(), '-', linewidth=0.9, label=f'M = {k}')
# plt.xlabel(f"SNR(dB): {noIter} Runs per point")
# plt.ylabel("BER")
# plt.ylim(1e-5, 1)
# plt.title("IM-MOCZ BER Analysis")
# plt.grid(True, alpha=0.6, linestyle='--')
# plt.legend(loc='lower left', framealpha=0.6, fontsize=7)
# plt.tight_layout()
# plt.savefig(f"results/IMMOCZ/ber{K}.jpeg")

# plt.figure(2, dpi=800)
# for k, v in perM.items():
#     plt.semilogy(v.keys(), v.values(), '-', linewidth=0.9, label=f'M = {k}')
# plt.xlabel(f"SNR(dB): {noIter} Runs per point")
# plt.ylabel("PER")
# plt.ylim(1e-5, 1)
# plt.title("IM-MOCZ PER Analysis")
# plt.grid(True, alpha=0.6, linestyle='--')
# plt.legend(loc='lower left', framealpha=0.6, fontsize=7)
# plt.tight_layout()
# plt.savefig(f"results/IMMOCZ/per{K}.jpeg")

# plt.figure(3, dpi=800)
# for k, v in paprM.items():
#     plt.plot(v.keys(), v.values(), '-', linewidth=0.9, label=f'M = {k}')
# plt.xlabel(f"SNR(dB): {noIter} Runs per point")
# plt.ylabel("PAPR")
# plt.title("IM-MOCZ PAPR Analysis")
# plt.grid(True, alpha=0.6, linestyle='--')
# plt.legend(loc='upper left', framealpha=0.6, fontsize=7)
# plt.tight_layout()
# plt.savefig(f"results/IMMOCZ/papr{K}.jpeg")

# plt.figure(4, dpi=800)
# for k, v in rotationEstM.items():
#     plt.plot(v.keys(), v.values(), '-', linewidth=0.9, label=f'M = {k}')
# plt.xlabel(f"SNR(dB): {noIter} Runs per point")
# plt.ylabel("Normalised Rotation MAE")
# plt.title("IM-MOCZ Rotation Analysis")
# plt.grid(True, alpha=0.6, linestyle='--')
# plt.legend(loc='upper right', framealpha=0.6, fontsize=7)
# plt.tight_layout()
# plt.savefig(f"results/IMMOCZ/rotationEst{K}.jpeg")

# plt.figure(5, dpi=800)
# for k, v in sectorEstM.items():
#     plt.plot(v.keys(), v.values(), '-', linewidth=0.9, label=f'M = {k}')
# plt.xlabel(f"SNR(dB): {noIter} Runs per point")
# plt.ylabel("Sector Error Estimate")
# plt.title("IM-MOCZ Sector Est. Analysis")
# plt.grid(True, alpha=0.6, linestyle='--')
# plt.legend(loc='upper right', framealpha=0.6, fontsize=7)
# plt.tight_layout()
# plt.savefig(f"results/IMMOCZ/sectorEst{K}.jpeg")

# plt.figure(6, dpi=800)
# for k, v in msgEstM.items():
#     plt.semilogy(v.keys(), v.values(), '-', linewidth=0.9, label=f'M = {k}')
# plt.xlabel(f"SNR(dB): {noIter} Runs per point")
# plt.ylabel("Payload BER")
# plt.ylim(1e-5, 1)
# plt.title("IM-MOCZ Payload BER Analysis")
# plt.grid(True, alpha=0.6, linestyle='--')
# plt.legend(loc='lower left', framealpha=0.6, fontsize=7)
# plt.tight_layout()
# plt.savefig(f"results/IMMOCZ/payload_ber{K}.jpeg")