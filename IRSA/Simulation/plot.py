"""
Plot of simulated data
"""
import numpy as np
import os
import matplotlib.pyplot as plt

directory = 'deconvolution'
data_dir = f'results/simulation/{directory}'
plot_dir = f'results/plots/{directory}'

os.makedirs(plot_dir, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "axes.labelsize": 26,
    "xtick.labelsize": 23,
    "ytick.labelsize": 23,
    "pdf.fonttype": 42,
    'ps.fonttype': 42,
})

metrics = {
    'BER': {
        'ylabel': 'BER',
        # 'scale': 'log',
        'scale': 'linear',
        'ylim': None,
        # 'ylim': (1e-4, 1)
    },

    'PER': {
        'ylabel': 'BLER',
        # 'scale': 'log',
        'scale': 'linear',
        'ylim': None,
        # 'ylim': (1e-4, 1)
    },

    'residualErr': {
        'ylabel': 'Residual Error',
        'scale': 'linear',
        'ylim': None
    }
}

# K = np.arange(16, 33, 4)
# L = np.arange(2, 11)
K = [16]
L = [9]

data = {}
for k in K:
    dataL = {}
    for l in L:
        filepath = os.path.join(data_dir, f'K{k}_L{l}.npz')

        with np.load(filepath) as f:
            dataL[l] = { key: f[key].copy() for key in f.files }
    data[k] = dataL


for metric, config in metrics.items():

    plt.figure(figsize=(8, 6), dpi=800)

    for k in K:
        dataK = data[k]
        for l in L:
            dataL = dataK[l]

            xLabel = dataK[l]['xLabel']
            xLabelVal = dataK[l]['xLabelVal']
            if metric == 'BER' or metric =='PER':
                val1 = dataK[l][f'{metric}1']
                val2 = dataK[l][f'{metric}2']
                val3 = dataK[l][f'{metric}3']
                val4 = dataK[l][f'{metric}4']
                plt.semilogy(xLabelVal, val1, linewidth=1.2, label=f'K-{k}, L-{l}, S1')
                plt.semilogy(xLabelVal, val2, linewidth=1.2, label=f'K-{k}, L-{l}, S2(>15dB)')
                plt.semilogy(xLabelVal, val3, linewidth=1.2, label=f'K-{k}, L-{l}, S2(Recon)')
                plt.semilogy(xLabelVal, val4, linewidth=1.2, label=f'K-{k}, L-{l}, S2(NoRecon)')
                # print(val1)
                # print(val2)
                # print(val3)
                # print(val4)
            else:
                val = dataK[l][metric]
                plt.plot(xLabelVal, val, linewidth=1.2, label=f'K-{k}, L-{l}, U1')
    if config['ylim'] is not None:
        plt.ylim(*config['ylim'])
    plt.xlabel(f'{xLabel}')
    plt.ylabel(config['ylabel'])
    plt.grid(True, alpha=0.6, linestyle='--')
    plt.legend(loc='best', framealpha=0.2, fontsize=20)
    plt.tight_layout()

    # temp = 'K' if len(K)==1 else 'L'
    plt.savefig(
        os.path.join(plot_dir, f'{metric.lower()}_K{k}_L{l}.jpeg'),
        bbox_inches = 'tight'
    )

    plt.close()

print("All comparison plots generated.")