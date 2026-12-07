import numpy as np

def noisePower(x):
    x -= x.mean()
    return np.mean(np.abs(x)**2)

vga = np.arange(16, 64, 6)
if_gain = 40

for v in vga:
    data = np.fromfile(f'rx_if{if_gain}_vga{v}.c64', dtype=np.complex64)
    # print(len(data)//40000) # 22 sec data
    pn = noisePower(data)
    print(f'Noise power with IF-{if_gain}dB, VGA-{v}dB: {pn}, {10*np.log10(pn)} in dB')