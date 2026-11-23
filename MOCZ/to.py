"""
study of timing offset (packet detection) for MOCZ
ENERGY at x0 and xK will be same when msgTx have equal number of ones and zeros
coefficient x0 is positive while xK is negative

We consider an observation window of length Nobs = 2 * N = 2 * (K+L), when 
convolved with huffman bracket(filter), the filter output is of length = Nobs + K
As the ACF of huffman polynomial is of trident structure, we identify the samples
which has maximum combined energy of three peaks.
For K >= 2, 0.25 < ita <= 0.5
Nobs: observation window 
obsLen: to identify the peak after convolution

In maxTriED, we identify the phase 'psi' which has the maximum center energy
"""
import numpy as np
import matplotlib.pyplot as plt
from wirelessComm import (
    BMOCZ, SlowFadingChannel, PerformanceParameters, PacketDetection

)
K, Q = 4, 8
Lh, chVar = 3, 0.86
ENERGY = K + Lh
Nobs = 2 * ENERGY
psi = np.pi
P = 2
psiP = 2*np.pi*np.arange(P)/P
system = BMOCZ(K, PZrad=0, Q=Q)
ch = SlowFadingChannel(noise_var=10**(-20/10), chVar=chVar, taps=Lh)
perParam = PerformanceParameters()
pktDetect = PacketDetection(K, P, Nobs, Lh)

msgTx = np.random.randint(0, 2, K)
sigTx = system.transmitterRAP(msgTx, ENERGY=1)

acf = system.AACF(sigTx)
lags = np.arange(-(len(sigTx)-1), len(sigTx))

l1Norm = int(np.linalg.norm(msgTx, ord=1))
R = system.R
x0 = np.sqrt( ( R**(l1Norm*2) )/( 1 + R**(2*K) ) )
xK = -np.sqrt( ( R**(2*K - l1Norm*2) )/( 1 + R**(2*K) ) )
x_n = np.concatenate(([x0], np.zeros(K-1, dtype=complex), [xK]), axis=None)
print(f'x0: {x0}, xK: {xK}')
print(f'Energy of sides: {np.round(abs(x0)**2 + abs(xK)**2, 5)}')
ita = 1 / (R**K + R**(-K))
print(f'ita: {np.round(ita, 5)}, 2*ita: {np.round(2*ita, 5)}, ita**2: {ita**2}')


huffmanBracket = np.concatenate(([np.exp(-1j*psi)], np.zeros(K-1, dtype=complex), [1]), axis=None)

acfHufED = system.AACF(huffmanBracket)

detection = np.convolve(sigTx, huffmanBracket)

var = np.random.randint(0, Nobs//2)
print(var)
samplesNobs = np.concatenate(([0]*var, sigTx, [0]*(Nobs//2 - var)), axis=None)
acfP = np.convolve(samplesNobs, huffmanBracket)


sigRxM, _ = ch.frequencySelective(sigTx, noiseFlag=False)

acfM = np.convolve(sigRxM, np.conjugate(sigRxM[::-1]))










plt.figure(1, dpi=800)
markerline, stemline, baseline = plt.stem(np.arange(len(sigTx)), abs(sigTx), markerfmt='o', label='TX')
markerline.set_markerfacecolor('none')
markerline.set_markeredgecolor('C0')
plt.stem(np.arange(len(sigTx)), abs(x_n), markerfmt='x')
markerline, stemline, baseline = plt.stem(np.arange(len(huffmanBracket)), abs(huffmanBracket), markerfmt='*', label='HB' )
stemline.set_color('red')
stemline.set_linestyle('-.')
plt.xlabel('n')
plt.ylabel(r'$|x(n)|$')
plt.title(f'msgTx: {msgTx}')
plt.legend(loc='best', framealpha=0.5)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('results/TO/signal.jpeg')

plt.figure(2, dpi=800)
markerline, stemline, baseline = plt.stem(lags, abs(acf), label='Tx')
markerline.set_markerfacecolor('none')
markerline.set_markeredgecolor('C0')
markerline, stemline, baseline = plt.stem(lags, 0.5*np.abs(acfHufED), markerfmt='x', label='HB')
stemline.set_color('red')
stemline.set_linestyle('-.')
plt.xlabel('n')
plt.ylabel(r'$|a(n)|$')
plt.title(f'msgTx: {msgTx}')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='best', framealpha=0.5)
plt.tight_layout()
plt.savefig('results/TO/acf.jpeg')

plt.figure(3, dpi=800)
markerline, stemline, baseline = plt.stem(lags, np.abs(detection), markerfmt='x')
markerline.set_markerfacecolor('none')
markerline.set_markeredgecolor('C0')
plt.xlabel('n')
plt.ylabel(r'$|a_{phi}(n)|$')
plt.title(f'msgTx: {msgTx}')
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('results/TO/detection.jpeg')

plt.figure(4, dpi=800)
plt.stem(np.arange(len(sigTx)), np.real(sigTx), markerfmt='x')
plt.stem(np.arange(len(sigTx)), np.imag(sigTx), markerfmt='s')
plt.xlabel('n')
plt.ylabel(r'$x(n)$')
plt.title(f'msgTx: {msgTx}')
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('results/TO/x.jpeg')

plt.figure(5, dpi=800)
plt.stem(np.arange(len(acfP)), np.abs(acfP))
plt.xlabel('n')
plt.ylabel(r'$acf_{\psi}(n)$')
plt.title(f'msgTx: {msgTx}')
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('results/TO/toEst.jpeg')

lags = np.arange(-(len(sigRxM)-1), len(sigRxM))
plt.figure(6, dpi=800)
plt.stem(lags, abs(acfM))
plt.xlabel('n')
plt.ylabel(r'$|acf_{multipath}(n)|$')
plt.title(f'msgTx: {msgTx}')
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('results/TO/HufEDdetector.jpeg')