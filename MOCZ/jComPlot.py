"""
Plotting for various simulations were written here. Uncomment them 
and run the file.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "axes.labelsize": 26,
    "xtick.labelsize": 23,
    "ytick.labelsize": 23,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

colors = ["black", "tab:green", "tab:blue", 'tab:orange', "tab:cyan", "tab:purple", 'tab:brown', "tab:pink", "tab:olive", "#8B008B", "black"]
linestyles = ["-", "--", "-.", ":", (0, (3, 1, 2, 4)), (0, (5, 2)), (0, (1, 1)), (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1)), (0, (7, 2, 1, 2)), "-"]
markers = ["", "o", "d", "*", "1", "x", "1", "^", 's', 'P', ""]
markerColor = ["None", "None", "tab:blue", "tab:purple"]

"""
NOTE: combined simulation plots of multiple MOCZ schemes
"""
# data_dir = "results/conSim/heuristicsJ/simulation"
# plot_dir = "results/conSim/heuristicsJ/plots"
# os.makedirs(plot_dir, exist_ok=True)

# Lh = 6
# FLAG = 'FS_CFO'
# mode = 1

# # schemes = [ 'BMOCZ-ACPC', 'DiZeT-CFO', 'DiZeT-CFO-BCH', 'J-BMOCZ', 'MJ-BMOCZ', 'MJ-DiZeT-CFO', 'MJ-DiZeT-CFO-BCH' ]
# schemes  = ['BMOCZ-ACPC', 'J-BMOCZ', 'MJ-BMOCZ', 'DiZeT-CFO', 'MJ-DiZeT-CFO', 'DiZeT-CFO-BCH', 'MJ-DiZeT-CFO-BCH']

# data = {}
# for scheme in schemes:

#     filepath = os.path.join(data_dir, f"{scheme}_Lh{Lh}_{FLAG}.npz")

#     with np.load(filepath) as f:
#         data[scheme] = {
#             key: f[key].copy()
#             for key in f.files
#         }

# # Metrics and plotting configurations
# metrics = {
#     'BER': {
#         'ylabel': 'BER',
#         'scale': 'log',
#         'ylim': (1e-4, 1)
#     },
#     'PER': {
#         'ylabel': 'PER',
#         'scale': 'log',
#         'ylim': (1e-4, 1)
#     },
#     'PAPR': {
#         'ylabel': 'PAPR (dB)',
#         'scale': 'linear',
#         'ylim': None
#     },
#     'Goodput': {
#         'ylabel': 'Throughput (bits/sec)',
#         'scale': 'linear',
#         'ylim': (-0.01, 1.01)
#     },
#     'Rotation': {
#         'ylabel': 'MNAE',
#         'scale': 'log',
#         'ylim': (1e-4, 1)
#     }
# }

# # Plot each metric
# for metric, config in metrics.items():

#     plt.figure(figsize=(8, 6), dpi=800)

#     for i, scheme in enumerate(schemes):

#         mode = data[scheme]['mode']
#         xlabel = 'SNR_dB' if mode == 0 else 'EbN0_dB'
#         # snr = data[scheme][xlabel]
#         snr = data[scheme]['SNR_dB']
#         values = data[scheme][metric]
#         # print(data[scheme]['noIter'])

#         if config['scale'] == 'log':
#             plt.semilogy(
#                 snr, values,
#                 linewidth=1.2,
#                 linestyle=linestyles[i],
#                 color=colors[i],
#                 marker=markers[i],
#                 markersize=8,
#                 label=scheme
#             )
#         else:
#             plt.plot(
#                 snr, values,
#                 linewidth=1.2,
#                 linestyle=linestyles[i],
#                 color=colors[i],
#                 marker=markers[i],
#                 markersize=8,
#                 label=scheme
#             )

#     if config['ylim'] is not None:
#         plt.ylim(*config['ylim'])

#     plt.xlim(0, 40)
#     if mode == 0:
#         plt.xlabel("SNR (dB)")
#     else:
#         plt.xlabel(r'$E_b / N_0 [dB]$')
#     temp = config['ylabel'] if config['ylabel'] != 'PER' else 'BLER'
#     plt.ylabel(temp)
#     plt.grid(True, alpha=0.6, linestyle='--')
#     plt.legend(loc='best', framealpha=0.2, fontsize=20)
#     plt.tight_layout()

#     plt.savefig( 
#         os.path.join(plot_dir, f"{metric.lower()}_Lh{Lh}_{FLAG}.pdf"),
#         bbox_inches="tight"
#     )

#     plt.close()

"""
NOTE: plots for MJ-BMOCZ for various peaks
"""
# data_dir = "results/simulation/JBMOCZ/MJ"
# plot_dir = "results/plots/JBMOCZ/MJ"

# #-----Folder for jutted
# data_dir = "results/simulation/JBMOCZ/jutted"
# plot_dir = "results/plots/JBMOCZ/jutted"
# os.makedirs(plot_dir, exist_ok=True)

# schemes = ['MJ-BMOCZ-BCH', 'MJ-BMOCZ', 'J-BMOCZ', 'J-BMOCZ-BCH']
# # schemes = ['MJ-BMOCZ']
# FLAG = "FS_CFO"
# K, Lh = 31, 1
# prepFlags = ['prep', 'noPrep']
# # prepFlag = 'prep'
# peaks = {1: [0], 2: [0, 3, 7], 3: [0, 5, 10, 15], 4: [0, 7, 17, 23], 5: [0, 7, 15, 21, 27]}

# data = {}
# for prepFlag in prepFlags:
#     data_prep = {}
#     for scheme in schemes:
#         if prepFlag == 'prep' and ( scheme == 'J-BMOCZ' or scheme == 'J-BMOCZ-BCH' ):
#             continue 
#         data_scheme = {}
#         for PEAK in peaks.values():

#             filepath = os.path.join(data_dir, f"{scheme}_{PEAK}_L{Lh}_K{K}_{prepFlag}_{FLAG}.npz")

#             with np.load(filepath) as f:
#                 data_scheme[tuple(PEAK)] = { key: f[key].copy() for key in f.files }
#         data_prep[scheme] = data_scheme
#     data[prepFlag] = data_prep
        
# metrics = {
#     'BER': {
#         'ylabel': 'BER',
#         'scale': 'log',
#         'ylim': (1e-4, 1)
#     },
#     'PER': {
#         'ylabel': 'PER',
#         'scale': 'log',
#         'ylim': (1e-4, 1)
#     },
#     'PAPR': {
#         'ylabel': 'PAPR (dB)',
#         'scale': 'linear',
#         'ylim': None
#     },
#     'GOODPUT': {
#         'ylabel': 'Throughput (bits/sec)',
#         'scale': 'linear',
#         'ylim': (-0.01, 1.01)
#     },
#     'ROTATIONEST': {
#         'ylabel': 'MNAE',
#         'scale': 'log',
#         'ylim': (1e-4, 1)
#     }
# }

""" Scheme comparision plots """
# for metric, config in metrics.items():
    
#     for i, scheme in enumerate(schemes):
        
#         plt.figure(figsize=(8, 6), dpi=800)

#         for l, p in enumerate(prepFlags):

#             if p == 'prep' and ( scheme == 'J-BMOCZ' or scheme == 'J-BMOCZ-BCH' ):
#                 continue
#             data_prep = data[p]
#             data_scheme = data_prep[scheme]

#             for j, PEAK in enumerate(peaks.values()):
#                 t = tuple(PEAK)
#                 mode = data_scheme[t]['MODE']
#                 snr = data_scheme[t]['xlabelVal']
#                 values = data_scheme[t][metric]

#                 if config['scale'] == 'log':
#                     plt.semilogy(
#                         snr, values,
#                         linewidth=1.2,
#                         linestyle=linestyles[l],
#                         color=colors[j],
#                         marker=markers[j],
#                         markersize=8,
#                         label=f'{PEAK}-{p}'
#                     )
#                 else:
#                     plt.plot(
#                         snr, values,
#                         linewidth=1.2,
#                         linestyle=linestyles[l],
#                         color=colors[j],
#                         marker=markers[j],
#                         markersize=8,
#                         label=f'{PEAK}-{p}'
#                     )

#         if config['ylim'] is not None:
#             plt.ylim(*config['ylim'])

#         plt.xlim(0, 40)
#         if mode == 0:
#             plt.xlabel("SNR (dB)")
#         else:
#             plt.xlabel(r'$E_b / N_0 [dB]$')
#         temp = config['ylabel'] if config['ylabel'] != 'PER' else 'BLER'
#         plt.ylabel(temp)
#         plt.grid(True, alpha=0.6, linestyle='--')
#         plt.legend(loc='best', framealpha=0.2, fontsize=20)
#         plt.tight_layout()

#         plt.savefig( 
#             os.path.join(plot_dir, f"{metric.lower()}_{scheme}_L{Lh}_K{K}_{FLAG}.jpeg"),
#             bbox_inches="tight"
#         )

#         plt.close()

""" plots comparision across peaks  """
# for metric, config in metrics.items():
#     for j, PEAK in enumerate(peaks.values()):
#         t = tuple(PEAK)
        
#         plt.figure(figsize=(8, 6), dpi=800)

#         for i, scheme in enumerate(schemes):
                
#             for l, p in enumerate(prepFlags):
    
#                 if p == 'prep' and ( scheme == 'J-BMOCZ' or scheme == 'J-BMOCZ-BCH' ):
#                     continue
#                 data_prep = data[p]
#                 data_scheme = data_prep[scheme]

#                 mode = data_scheme[t]['MODE']
#                 snr = data_scheme[t]['xlabelVal']
#                 values = data_scheme[t][metric]

#                 if config['scale'] == 'log':
#                     plt.semilogy(
#                         snr, values,
#                         linewidth=1.2,
#                         linestyle=linestyles[l],
#                         color=colors[i],
#                         marker=markers[l],
#                         markersize=8,
#                         label=f'{scheme}-{p}'
#                     )
#                 else:
#                     plt.plot(
#                         snr, values,
#                         linewidth=1.2,
#                         linestyle=linestyles[l],
#                         color=colors[i],
#                         marker=markers[l],
#                         markersize=8,
#                         label=f'{scheme}-{p}'
#                     )

#         if config['ylim'] is not None:
#             plt.ylim(*config['ylim'])

#         plt.xlim(0, 40)
#         if mode == 0:
#             plt.xlabel("SNR (dB)")
#         else:
#             plt.xlabel(r'$E_b / N_0 [dB]$')
#         temp = config['ylabel'] if config['ylabel'] != 'PER' else 'BLER'
#         plt.ylabel(temp)
#         plt.grid(True, alpha=0.6, linestyle='--')
#         plt.legend(loc='best', framealpha=0.2, fontsize=20)
#         plt.tight_layout()

#         plt.savefig( 
#             os.path.join(plot_dir, f"{metric.lower()}_{PEAK}_L{Lh}_K{K}_{FLAG}.jpeg"),
#             bbox_inches="tight"
#         )

#         plt.close()




"""
NOTE: plots for IM-MOCZ
"""
# data_dir = "results/simulation/IMMOCZ"
# plot_dir = "results/plots/IMMOCZ"
# os.makedirs(plot_dir, exist_ok=True)

# schemes = ['IM-MOCZ', 'IM-MOCZ-BCH']
# FLAG = "FS_CFO"
# K, L = 29, 1
# prepFlags = ['prep', 'noPrep']

# data = {}
# for scheme in schemes:
#     data_scheme = {}
#     for prepFlag in prepFlags:
#         filepath = os.path.join(data_dir, f"{scheme}_L{L}_K{K}_{prepFlag}_{FLAG}.npz")

#         with np.load(filepath) as f:
#             data_scheme[prepFlag] = { key: f[key].copy() for key in f.files }
#     data[scheme] = data_scheme
        
# metrics = {
#     'BER': {
#         'ylabel': 'BER',
#         'scale': 'log',
#         'ylim': (1e-4, 1)
#     },
#     'PER': {
#         'ylabel': 'PER',
#         'scale': 'log',
#         'ylim': (1e-4, 1)
#     },
#     'PAPR': {
#         'ylabel': 'PAPR (dB)',
#         'scale': 'linear',
#         'ylim': None
#     },
#     'GOODPUT': {
#         'ylabel': 'Throughput (bits/sec)',
#         'scale': 'linear',
#         'ylim': (-0.01, 1.41)
#     },
#     'ROTATIONEST': {
#         'ylabel': 'MNAE',
#         'scale': 'log',
#         'ylim': (1e-4, 1)
#     }
# }

# for metric, config in metrics.items():

#     plt.figure(figsize=(8, 6), dpi=800)

#     for i, scheme in enumerate(schemes):
#         data_scheme = data[scheme]

#         for j, prepFlag in enumerate(prepFlags):
#             mode = data_scheme[prepFlag]['MODE']
#             snr = data_scheme[prepFlag]['xlabelVal']
#             values = data_scheme[prepFlag][metric]

#             if config['scale'] == 'log':
#                 plt.semilogy(
#                     snr, values,
#                     linewidth=1.2,
#                     linestyle=linestyles[j],
#                     color=colors[i],
#                     marker=markers[j],
#                     markersize=8,
#                     label=f'{prepFlag}-{scheme}'
#                 )
#             else:
#                 plt.plot(
#                     snr, values,
#                     linewidth=1.2,
#                     linestyle=linestyles[j],
#                     color=colors[i],
#                     marker=markers[i],
#                     markersize=8,
#                     label=f'{prepFlag}-{scheme}'
#                 )

#     if config['ylim'] is not None:
#         plt.ylim(*config['ylim'])

#     plt.xlim(0, 40)
#     if mode == 0:
#         plt.xlabel("SNR (dB)")
#     else:
#         plt.xlabel(r'$E_b / N_0 [dB]$')
#     temp = config['ylabel'] if config['ylabel'] != 'PER' else 'BLER'
#     plt.ylabel(temp)
#     plt.grid(True, alpha=0.6, linestyle='--')
#     plt.legend(loc='best', framealpha=0.2, fontsize=20)
#     plt.tight_layout()

#     plt.savefig( 
#         os.path.join(plot_dir, f"{metric.lower()}_L{L}_K{K}_{FLAG}.jpeg"),
#         bbox_inches="tight"
#     )

#     plt.close()


"""
NOTE: plots for HO-MOCZ (PMOCZ)
"""
data_dir = "results/simulation/PMOCZ/anchor"
plot_dir = "results/plots/PMOCZ/anchor"
os.makedirs(plot_dir, exist_ok=True)

schemes = ['HO-MOCZ', 'HO-MOCZ-BCH']
FLAG = "FS_CFO"
L, m = 6, 5
msgBits = 2**m-1
sectorIdx = [2, 4]

data = {}
for scheme in schemes:
    data_scheme = {}
    for M in sectorIdx:

        filepath = os.path.join(data_dir, f"{scheme}_L{L}_{msgBits}_M{M}_{FLAG}.npz")

        with np.load(filepath) as f:
            data_scheme[M] = { key: f[key].copy() for key in f.files }
    data[scheme] = data_scheme

metrics = { 
    'BER': {
        'ylabel': 'BER',
        'scale': 'log',
        'ylim': (1e-4, 1)
    },
    'PER': {
        'ylabel': 'PER',
        'scale': 'log',
        'ylim': (1e-4, 1)
    },
    'PAPR': {
        'ylabel': 'PAPR (dB)',
        'scale': 'linear',
        'ylim': None
    },
    'GOODPUT': {
        'ylabel': 'Throughput (bits/sec)',
        'scale': 'linear',
        'ylim': (-0.01, 3.01)
    },
    'ROTATIONEST': {
        'ylabel': 'MNAE',
        'scale': 'log',
        'ylim': (1e-4, 1)
    }
}

for metric, config in metrics.items():

    plt.figure(figsize=(8, 6), dpi=800)

    for i, scheme in enumerate(schemes):
        data_scheme = data[scheme]
        for j, M in enumerate(sectorIdx):
            mode = data_scheme[M]['MODE']
            snr = data_scheme[M]['xlabelVal']
            values = data_scheme[M][metric]

            if config['scale'] == 'log':
                plt.semilogy(
                    snr, values,
                    linewidth=1.2,
                    linestyle=linestyles[j],
                    color=colors[i],
                    marker=markers[j],
                    markersize=8,
                    label=f'M{M}-{scheme}'
                )
            else:
                plt.plot(
                    snr, values,
                    linewidth=1.2,
                    linestyle=linestyles[j],
                    color=colors[i],
                    marker=markers[j],
                    markersize=8,
                    label=f'M{M}-{scheme}'
                )

    if config['ylim'] is not None:
        plt.ylim(*config['ylim'])

    plt.xlim(0, 40)
    if mode == 0:
        plt.xlabel("SNR (dB)")
    else:
        plt.xlabel(r'$E_b / N_0 [dB]$')
    temp = config['ylabel'] if config['ylabel'] != 'PER' else 'BLER'
    plt.ylabel(temp)
    plt.grid(True, alpha=0.6, linestyle='--')
    plt.legend(loc='best', framealpha=0.2, fontsize=20)
    plt.tight_layout()

    plt.savefig( 
        os.path.join(plot_dir, f"{metric.lower()}_L{L}_{msgBits}_{FLAG}.jpeg"),
        bbox_inches="tight"
    )

    plt.close()


print("All comparison plots generated.")