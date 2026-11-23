"""
Combined plots for BMOCZ and DBPSK with and without pilot 
with baseline as system performance without SIC over varied SNR
NOTE: need to modify the imports - Created a new simulator file
"""
import numpy as np
import matplotlib.pyplot as plt
from wirelessComm import (
    BMOCZ, moczSIMULATION,
    SlowFadingChannel, ChannelEstimation,
    BPSKBase, dbpskSIMULATION
)
from wirelessComm.BMOCZ.simMOCZ import simulator

# Simulation Parameters
m, n = 100, 100
degree = 2
noIter = int(1e5)
LOAD = 0.65
SNR_dB = np.arange(-5, 41, 5)
signal_power = 1
pathLoss = 1
uId = 1
Modes = ["normal", "noSIC", "CSI"]   # for SIC
packetSize = 32  # K = packetSize
colors = ["tab:blue", "tab:green", "tab:purple"]
# linestyles = ["--", "-.", "-"]
linestyles = [(0, (5, 5)), (0, (3, 1, 1, 3)), (0, (2, 2))]
markers = ["o", "s", "^"]
labels = ["MOCZ", "MOCZ-noSIC", "MOCZ-CSI", "DBPSK-pilot", "DBPSK-pilot-noSIC", "DBPSK-pilot-CSI", "DBPSK-decDir", "DBPSK-decDir-noSIC", "DBPSK-decDir-CSI"]
# BMOCZ Parameters
Q = 2
# DBPSK Parameters
accessCode = [1, 0] * 4
lenAC = 8
bmoczSystem = BMOCZ(packetSize, PZrad=0)
bpsk = BPSKBase()
chEst = ChannelEstimation()

throughput_sic = {}; per_sic = {}; ber_sic = {}; maeh_sic = {}
for mode in range(len(labels)):
    sicMode = "normal" if mode % 3 == 0 else "noSIC" if mode % 3 == 1 else "CSI"
    throughput = {}; per = {}; ber = {}; maeh = {}
    for snr in SNR_dB:
        noise_var = signal_power * 10**(-snr/10)
        ch = SlowFadingChannel(noise_var, pathLoss)
        seedNo = abs(int(LOAD * n * 3 + snr + mode))
        if mode // 3 == 2: # no-pilot DBPSK
            pilot = []
            sim = dbpskSIMULATION(bpsk, ch, chEst, m, n, degree, packetSize, pilot, seedNo)
        elif mode // 3 == 1: # 8-bit pilot
            pilot = accessCode
            sim = dbpskSIMULATION(bpsk, ch, chEst, m, n, degree, packetSize, pilot, seedNo)
        else: # MOCZ
            sim = moczSIMULATION(bmoczSystem, ch, chEst, m, n, degree, packetSize, Q, seedNo)

        if sicMode == "normal":
            PER, BER, THROUGHPUT, MAE, MAE_count = simulator(sim, LOAD, noIter, sicMode=sicMode, uId=uId)
            maeh[snr] = MAE / MAE_count
        else:
            PER, BER, THROUGHPUT = simulator(sim, LOAD, noIter, sicMode=sicMode, uId=uId)            
        per[snr] = PER / noIter
        ber[snr] = (BER / noIter).astype(float)
        throughput[snr] = THROUGHPUT / noIter
    print(f"MODE: {labels[mode]} done")
    throughput_sic[mode] = throughput
    per_sic[mode] = per
    ber_sic[mode] = ber
    if sicMode == "normal":
        maeh_sic[mode] = maeh

plt.figure(figsize=(8,6), dpi=800)
for i, (k, v) in enumerate(throughput_sic.items()):
    plt.plot(v.keys(), v.values(), color=colors[i//3], linestyle=linestyles[i%3],
                marker=markers[i%3], linewidth=1.2, markersize=0, label=labels[i])
plt.grid(True, linestyle='--', alpha=0.6)
plt.xlabel("SNR(dB)")
plt.ylabel("Throughput")
plt.ylim(0, 1.05)
plt.title(f"{noIter} frames per point at Load = {LOAD}")
plt.legend(loc='upper left', framealpha=0.6, fontsize=7)
plt.tight_layout()
plt.savefig(f"results/comPlot/thrSNR{LOAD}.jpeg")

plt.figure(figsize=(8,6), dpi=800)
for i, (k,v) in enumerate(per_sic.items()):
    plt.plot(v.keys(), v.values(), color=colors[i//3], linestyle=linestyles[i%3],
                marker=markers[i%3], markersize=0, linewidth=1.2, label=labels[i])
plt.grid(True, linestyle='--', alpha=0.6)
plt.xlabel("SNR(dB)")
plt.ylabel("PER")
plt.ylim(0, 1.05)
plt.title(f"{noIter} frames per point at Load = {LOAD}")
plt.legend(loc="upper right", framealpha=0.6, fontsize=7)
plt.tight_layout()
plt.savefig(f"results/comPlot/perSNR{LOAD}.jpeg")

plt.figure(figsize=(8,6), dpi=800)
for i, (k, v) in enumerate(ber_sic.items()):
    plt.plot(v.keys(), v.values(), color=colors[i//3], linestyle=linestyles[i%3],
                marker=markers[i%3], markersize=0, linewidth=1.2, label=labels[i])
plt.grid(True, alpha=0.6, linestyle='--')
plt.xlabel("SNR(dB)")
plt.ylabel("BER")
plt.ylim(0, 1.05)
plt.title(f"{noIter} frames per point at Load = {LOAD}")
plt.legend(loc='upper right', framealpha=0.6, fontsize=7)
plt.tight_layout()
plt.savefig(f"results/comPlot/berSNR{LOAD}.jpeg")

plt.figure(figsize=(8,6), dpi=800)
for i, (k,v) in enumerate(maeh_sic.items()):
    plt.plot(v.keys(), v.values(), color=colors[i], linestyle=linestyles[i],
                marker=markers[i], markersize=0, linewidth=1.2, label=labels[3*i])
plt.grid(True, alpha=0.6, linestyle='--')
plt.xlabel("SNR(dB)")
plt.ylim(0, 1.05)
plt.ylabel(f"User-{uId} Normalized MAE of h")
plt.title(f"{noIter} frames per point at Load = {LOAD}")
plt.legend(loc="upper right", framealpha=0.6, fontsize=7)
plt.tight_layout()
plt.savefig(f"results/comPlot/maehSNR{LOAD}.jpeg")