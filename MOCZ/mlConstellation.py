"""
Load the saved constellation and plot it for validation.
System analysis using the learned constellation for improved performance.
"""
import numpy as np, os
import matplotlib.pyplot as plt
from wirelessComm import UtilityFunctions, BMOCZ

data_dir = 'results/modelParams'
plot_dir = 'results/plots/ML'
os.makedirs(plot_dir, exist_ok=True)

K = 16
snr = 6.0
helperFunctions = UtilityFunctions()
saveConstellation = False
angleAnalysis = False
saveBaseline = False
if saveBaseline:
    filepath = os.path.join(data_dir, f'baseline_K{K}.npz')
    helperFunctions.saveMOCZconstellation(BMOCZ(K, PZrad=0), filepath)

filepath = os.path.join(data_dir, f'baseline_K{K}.npz')
with np.load(filepath) as f:
    data = { key: f[key].copy() for key in f.files }

filepath = os.path.join(data_dir, f'mocz_K{K}_snr{snr}.npz')
with np.load(filepath) as f:
    dataML = { key: f[key].copy() for key in f.files }

zeroCodebookML = dataML['candidates']
# weight factor to manage radial and phase distortion tradeoff
lam = ( abs(zeroCodebookML[1][0])**2 - 1 ) / ( 2 * np.sin(np.pi/K) )
print(f'Lambda (weight factor): {lam}')
zeroCodebook = data['candidates']
R = data['R']

if angleAnalysis:
    
    for i in range(K):
        innerAngle = np.angle(zeroCodebookML[0][i])%(2*np.pi)
        outerAngle = np.angle(zeroCodebookML[1][i])%(2*np.pi)
        sectorAngle = 2*np.pi*i/K
        innerDeviation = np.min([np.abs(innerAngle - sectorAngle), np.abs(sectorAngle - (2*np.pi-innerAngle))])
        outerDeviation = np.min([np.abs(outerAngle - sectorAngle), np.abs(sectorAngle - (2*np.pi-outerAngle))])
        print(f'Sector-{i}, sectorAngle: {np.round( sectorAngle, 4)}\n'
            f'Inner zero angle: {np.round(innerAngle, 4)}, deviation: {innerDeviation}\n'
            f'Outer zero angle: {np.round( outerAngle, 4 )}, deviation: {outerDeviation}')
    


plt.rcParams.update({
    "font.family": "serif",
    "axes.labelsize": 23,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

if saveConstellation:

    plt.figure(1, dpi=400)
    ax = plt.gca()

    ax.add_patch( plt.Circle((0, 0), radius=1, fill=False, color='black', linestyle=(0, (2, 2))) )
    ax.add_patch( plt.Circle((0, 0), radius=R, fill=False, color='gray', linestyle=(0, (1, 1))) )
    ax.add_patch( plt.Circle((0, 0), radius=R**-1, fill=False, color='gray', linestyle=(0, (1, 1))) )

    ax.axhline(y=0, color='black', linewidth=0.6, linestyle=(0, (6, 6)))
    ax.axvline(x=0, color='black', linewidth=0.6, linestyle=(0, (6, 6)))

    plt.scatter(zeroCodebook.real, zeroCodebook.imag, marker='o', edgecolor='black', facecolor='none', alpha=0.9, s=45, label='Baseline')
    plt.scatter(zeroCodebookML[0].real, zeroCodebookML[0].imag, marker='d', edgecolor='purple', facecolor='none', alpha=0.9, s=45, label=rf'$ML-R^{-1}$')
    plt.scatter(zeroCodebookML[1].real, zeroCodebookML[1].imag, marker='s', edgecolor='indigo', facecolor='none', alpha=0.9, s=45, label='ML-R')

    plt.grid(True, alpha=0.4, linestyle='--')
    plt.xlabel("real axis")
    plt.ylabel("imaginary axis")
    plt.axis('equal')
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig(f"results/plots/ML/constellation_K{K}_snr{snr}.jpeg", bbox_inches="tight")