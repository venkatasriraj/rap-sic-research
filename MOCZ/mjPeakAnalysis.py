"""
MJ-BMOCZ simulations
mode-0: SNR
mode-1: Eb/N0
"""
import numpy as np
import os
from wirelessComm import (
    JBMOCZ, SlowFadingChannel, PerformanceParameters, BCH
)
save_dir = 'results/simulation/JBMOCZ/MJ'
os.makedirs(save_dir, exist_ok=True)

schemes = ['MJBMOCZ-BCH', 'MJBMOCZ']
FLAG = "FS_CFO"
m, t, Ns = 5, 2, 256
K = 31
EbN0_dB = np.arange(-1, 42, 2)
mode, chVar = 1, 0.86
Lh = [1, 4, 6] # np.arange(1, 11)
zeta, Rj, noIter = 1.15, 1.044, int(1e4)
peaks = {1: [0], 2: [0, 3, 7], 3: [0, 5, 10, 15], 4: [0, 7, 17, 23], 5: [0, 7, 15, 21, 27]}
perParam = PerformanceParameters()
bch = BCH(m, t)
# colors = ["tab:pink", "tab:green", "tab:blue", "black", 'tab:orange']
# linestyles = [":", "--", "-.", "-", (0, (3, 1, 2, 4))]
# markers = ["1", "s", "+", "", "*", "x", "^", 'd']
# markerColor = ["None", "None", "tab:blue", "tab:purple", ]
for l in Lh:
    ENERGY = K + l
    for scheme in schemes:
        infoBits = K if scheme != 'MJBMOCZ-BCH' else K - m * t
        Rb_BW = infoBits / ENERGY
        for PEAK in peaks.values():
            jbmcozSystem = JBMOCZ(K, zeta, Ns=Ns, Rj=Rj, mPeak=PEAK)
            ber, per, papr, goodput, rotation = [], [], [], [], []
            for ebn0 in EbN0_dB:
                if mode == 0:
                    snr = ebn0
                else:
                    snr = ebn0 + 10 * np.log10(Rb_BW)
                ch = SlowFadingChannel(noise_var=10**(-snr/10), taps=l, chVar=chVar)
                if scheme == 'MJBMOCZ-BCH':
                    results = jbmcozSystem.simulatorBCH(noIter, perParam, ch, bch, ENERGY, FLAG)
                else:
                    results = jbmcozSystem.simulator(noIter, perParam, ch, ENERGY, FLAG=FLAG)
                ber.append(results['ber'])
                per.append(1 - results['pcr'])
                goodput.append(results['pcr'] * Rb_BW)
                papr.append(results['papr'])
                rotation.append(results['rotationEst'])
            np.savez_compressed(
                os.path.join(save_dir, f"{scheme}_{PEAK}_L{l}_{FLAG}.npz"),
                
                xlabelVal = EbN0_dB,
                xlabel = 'EbN0_dB' if mode == 1 else 'SNR_dB', 
                MODE = mode, 

                BER = ber,
                PER = per,
                PAPR = papr,
                GOODPUT = goodput,
                ROTATIONEST = rotation,

                # Simulation configuration
                K = K,
                L = l,
                Ns = Ns, 
                chVar = chVar,
                zetaJ = zeta,
                Rj = Rj,
                m = m,
                t = t,
                noIter = noIter,
                peak = PEAK
            )
            print(f"L: {l}, Peak: {PEAK}, scheme: {scheme} Done")

# plt.rcParams.update({
#     "font.family": "serif",
#     # "font.size": 26,
#     "axes.labelsize": 26,
#     "xtick.labelsize": 20,
#     "ytick.labelsize": 20,
#     # "legend.fontsize": 25,
#     # "axes.titlesize": 20,
#     "pdf.fonttype": 42,
#     "ps.fonttype": 42,
# })

# plt.figure(1, dpi=800)
# for i, (k, v) in enumerate(ber.items()):
#     plt.semilogy(v.keys(), v.values(), linewidth=1.2, linestyle=linestyles[i],
#                 color=colors[i], marker=markers[i], markersize=8, label=f'{peaks[k]}')
# plt.ylim(1e-2, 1)
# plt.xlim(0, 40)
# # plt.xlabel(f"SNR(dB): {noIter} Runs per point")
# if mode == 0:
#     plt.xlabel("SNR (dB)")
# else:
#     plt.xlabel(r'$E_b / N_0 [dB]$')
# plt.ylabel("BER")
# plt.grid(True, alpha=0.6, linestyle='--')
# # plt.title(f"{FLAG} Analysis chVar-{chVar} R-{Rj}, Z-{zeta}, {Peak}")
# plt.legend(loc='best', framealpha=0.5, fontsize=18)
# plt.tight_layout()
# plt.savefig(f"results/JBMOCZ/MJ/ber_{Lh}.pdf", bbox_inches="tight")

# plt.figure(2, dpi=800)
# for i, (k, v) in enumerate(per.items()):
#     plt.semilogy(v.keys(), v.values(), linewidth=1.2, linestyle=linestyles[i],
#                 color=colors[i], marker=markers[i], markersize=8, label=f'{peaks[k]}')
# plt.ylim(1e-2, 1)
# # plt.xlabel(f"SNR(dB): {noIter} Runs per point")
# if mode == 0:
#     plt.xlabel("SNR (dB)")
# else:
#     plt.xlabel(r'$E_b / N_0 [dB]$')
# plt.ylabel("BLER")
# plt.xlim(0, 40)
# plt.grid(True, alpha=0.6, linestyle='--')
# # plt.title(f"{FLAG} Analysis chVar-{chVar} R-{Rj}, Z-{zeta} {Peak}")
# plt.legend(loc='best', framealpha=0.5, fontsize=18)
# plt.tight_layout()
# plt.savefig(f"results/JBMOCZ/MJ/per_{Lh}.pdf", bbox_inches="tight")

# plt.figure(3, dpi=800)
# for i, (k, v) in enumerate(papr.items()):
#     plt.plot(v.keys(), v.values(), linewidth=1.2, linestyle=linestyles[i],
#                 color=colors[i], marker=markers[i], markersize=8, label=f'{peaks[k]}')
# # plt.xlabel(f"SNR(dB): {noIter} Runs per point")
# if mode == 0:
#     plt.xlabel("SNR (dB)")
# else:
#     plt.xlabel(r'$E_b / N_0 [dB]$')
# plt.ylabel("PAPR (dB)")
# plt.xlim(0, 40)
# plt.grid(True, alpha=0.6, linestyle='--')
# # plt.title(f"PAPR Analysis chVar-{chVar} R-{Rj}, Z-{zeta}, {Peak}")
# plt.legend(loc='best', framealpha=0.5, fontsize=18)
# plt.tight_layout()
# plt.savefig(f"results/JBMOCZ/MJ/papr_{Lh}.pdf", bbox_inches="tight")

# plt.figure(4, dpi=800)
# for i, (k, v) in enumerate(goodput.items()):
#     plt.plot(v.keys(), v.values(), linewidth=1.2, linestyle=linestyles[i],
#                 color=colors[i], marker=markers[i], markersize=8, label=f'{peaks[k]}')
# # plt.xlabel(f"SNR(dB): {noIter} Runs per point")
# if mode == 0:
#     plt.xlabel("SNR (dB)")
# else:
#     plt.xlabel(r'$E_b / N_0 [dB]$')
# plt.ylabel("Throughput (bits/sec)")
# plt.ylim(-0.01, 1.01)
# plt.xlim(0, 40)
# plt.grid(True, alpha=0.6, linestyle='--')
# # plt.title(f"Goodput Analysis chVar-{chVar} R-{Rj}, Z-{zeta}, {Peak}")
# plt.legend(loc='best', framealpha=0.5, fontsize=18)
# plt.tight_layout()
# plt.savefig(f"results/JBMOCZ/MJ/goodput_{Lh}.pdf", bbox_inches="tight")

# plt.figure(5, dpi=800)
# for i, (k, v) in enumerate(rotation.items()):
#     plt.semilogy(v.keys(), v.values(), linewidth=1.2, linestyle=linestyles[i],
#                 color=colors[i], marker=markers[i], markersize=8, label=f'{peaks[k]}')
# plt.ylim(1e-2, 1)
# plt.xlim(0, 40)
# if mode == 0:
#     plt.xlabel("SNR (dB)")
# else:
#     plt.xlabel(r'$E_b / N_0 [dB]$')
# plt.ylabel("MNAE")
# plt.grid(True, alpha=0.6, linestyle='--')
# # plt.title(f"{FLAG} Analysis chVar-{chVar} R-{Rj}, Z-{zeta}, {Peak}")
# plt.legend(loc='best', framealpha=0.5, fontsize=18)
# plt.tight_layout()
# plt.savefig(f"results/JBMOCZ/MJ/rotation_{Lh}.pdf", bbox_inches="tight")