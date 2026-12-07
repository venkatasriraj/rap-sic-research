"""
Coding based IRO estimation for MOCZ, by leveraging the error based estimation 
Assumtions: 
- No bit errors at the rx, e = [1,0,..,0] will be added to the codeword transmitted,
    by estimating the error position we identify the integer rotation 
    NOTE: The above analysis will not work, for t=0 g(x)=1 which means every 
    codeword and its cyclic shifts are codewords
- we need to consider code which correct upto one bit error
CONCLUSIONS:
At high SNR, we may use the syndrome based IRO estimation.
List based error correction is also not possible, as it has zero syndrome for 
    all error vectors.  
"""
import numpy as np
import itertools
import galois
from wirelessComm import (
    BMOCZ, BCH, SlowFadingChannel, PerformanceParameters
)
m, t = 4, 1
K, Q =  2**m - 1, 32
L = 1
ENERGY = L + K
bch = BCH(m, t)
H = bch.H
# should enable t=0 condition in "genPolyBCH" method from BCH class

def conTsyndrome(H, t=1):
    Tsyn = {}
    codeSize = H.shape[1]
    for T in range(t+1):
        for pos in itertools.combinations(range(codeSize), T):
            e = galois.GF2.Zeros(codeSize)
            for p in pos:
                e[p] = 1
            synd = tuple(( e @ H.T ).tolist())
            Tsyn[synd] = [e] if synd not in Tsyn.keys() else Tsyn[synd]+[e]
            # print(f'Error Vec: {e}, Syndrome: {synd}')
    return Tsyn 

def rotationTable(t, H, e):

    pass

synTable1 = conTsyndrome(bch.H, t=1)
synTable2 = conTsyndrome(bch.H, t=2)
synTable3 = conTsyndrome(bch.H, t=3)

# for k, v in synTable3.items():
#     print(f'k:{k}, len(v):{len(v)}')

# To correct upto t=1 errors syndrome has one-to-one mapping for BCH(15, 11)
# To correct more than one error t>1, syndrome has one to many mapping
# So we propose an iterative error correction method relying on syndromes 
#   one to many mappings (in this case one-to-eight mappings to correct 
#   t=2, except all zero syndrome)
# For t=3 using BCH(15, 11) the mapping becomes one-to-36 even for all zero syndrome 
#   which makes it not possible for t>2 cases


infoTx = np.random.randint(0, 2, bch.B)
msgTx = bch.msgEncoding(infoTx)

e0 = galois.GF2.Zeros(K, dtype=int)
ind = [1, 3] # np.random.randint(0, K, 2)
e0[ind] = 1

msgRx = msgTx + e0
syndrome = tuple((msgRx @ H.T).tolist())
# print(syndrome, msgRx)
# print(tuple((e0 @ H.T).tolist()), e0)
roll = np.random.randint(0, K)
msgRx = np.roll(msgRx, roll)
# print(H.shape, msgRx.shape, msgTx.shape)
syndrome = tuple((msgRx @ H.T).tolist())
# print(syndrome, msgRx)
# e0 = np.roll(e0, roll)
print(tuple((np.roll(e0, roll) @ H.T).tolist()), np.roll(e0, roll))
# from the syndrome we may identify the possible error vector and 
#   identify the cyclic shift from the reference error vector(e0)
# ----- cyclic shift doesn't preserve the syndrome: "PROVE THIS" -----



val = synTable2[syndrome]
flag, iro = False, 0
for eVec in val:
    if flag:
        break
    correctedCodeword = msgRx - eVec
    # print(correctedCodeword, msgTx)
    # print(correctedCodeword == msgTx)
# we don't know the message transmitted at the receiver and all the corrected 
#   codewords are mapped to the zero syndromes -- Not PRACTICAL
# but if we know the error vector at the receiver, it is possible
    # synd = tuple((correctedCodeword @ H.T).tolist())
# we will estimate IRO by calculating the distance between nonzero elements
    # indices = np.where(eVec != 0)[0]
    # distance = np.diff(indices)
    # print(np.count_nonzero(eVec))
    if np.count_nonzero(e0) == np.count_nonzero(eVec):
        if np.diff(np.where(eVec!=0)) == np.diff(np.where(e0!=0)):
            # print(np.all(correctedCodeword == msgTx), np.all(e0 == eVec))
            # print(f'{e0}\n{eVec}')
            for j in range(K):
                if np.all(eVec == np.roll(e0, j)):
                    iro = j
                    flag = True
                    # print(f'Estimated IRO: {iro}')
                    break
# we're identifying the rotation if there are no errors in the received codeword
print(f'roll applied: {roll}, roll estimated: {iro}, Error: {abs(roll-iro)}')
# not PRACTICAL
    # if np.all(correctedCodeword == msgTx):
    #     print(f'Intro error vec: {e0}, \nIdentified vec : {eVec}')


# CAN WE IDENTIFY THE ROTATION IF THERE ARE 1-bit error using the same BCH code
errIdx = np.random.randint(0, K, 1)
errorVec = galois.GF2.Zeros(K)
errorVec[errIdx] = 1
print(f'----- Syndrome based IRO estimation and 1-bit error correction -----')
msgRx = msgTx + e0 + errorVec
msgRx1 = msgTx + e0
roll = np.random.randint(0, K)
msgRx = np.roll(msgRx, roll)
print(f'errIdx: {errIdx}, roll: {roll}')
# print(syndrome, tuple(((e0+errorVec) @ H.T).tolist()))
# print(tuple(((errorVec) @ H.T).tolist()), tuple((np.roll(errorVec, roll) @ H.T).tolist()))
for i in itertools.combinations(range(K), 1):
    errVec = galois.GF2.Zeros(K)
    errVec[i] = 1
    # print(tuple((errVec @ H.T).tolist()))
    correctedCodeword = msgRx + errVec
    syndrome = tuple((correctedCodeword @ H.T).tolist())
    if i == (errIdx+roll)%K:
    #     print(errVec, errorVec)
        print(f'i: {i}, errIdx: {errIdx}, syndrome: {syndrome}, roll: '
          f'{tuple((np.roll(e0, roll) @ H.T).tolist())}, {np.all(correctedCodeword == msgTx+e0)}')
    val = synTable2[syndrome]
    flag, iro = False, 0
    for eVec in val:
        if flag:
            break
        correctedCodeword1 = correctedCodeword + eVec
        # print(eVec, e0, np.all(eVec == e0))
        if np.count_nonzero(e0) == np.count_nonzero(eVec):
            if np.diff(np.where(eVec!=0)) == np.diff(np.where(e0!=0)):
                for j in range(K):
                    if np.all(eVec == np.roll(e0, j)):
                        iro = j
                        flag = True
                        print(f'corrected: {np.roll(correctedCodeword1, -iro)}, Tx: {msgTx}')
                        print(f'i: {i}, roll applied: {roll}, roll estimated: {iro}, Error: {abs(roll-iro)}, '
                              f'{np.all(np.roll(correctedCodeword1, -iro) == msgTx)}')
                        break    
# the above method to estimate IRO and correct one bit error is not practical, 

# here error correction should be done differently
# using all possible error Vectors we obtain the corrected codewords 
#   and the syndrome, using the syndrome we identify the corresponding 
#   error vectors and identify the possible "errorVector" for IRO estimation



# ---- ITERATIVE ERROR correction -----
# using the above BCH code which can correct upto 't' errors
#   is it possible to correct 't+1' errors using iterative corrections
errIdx = np.random.randint(0, K, 2)
errorVec = galois.GF2.Zeros(K)
errorVec[errIdx] = 1
msgRx = msgTx ^ errorVec
print(f'---- Iterative error correction (list decoding) ----')
# print(msgRx.shape, H.T.shape)
syndrome = tuple((msgRx @ H.T).tolist())
val = synTable2[syndrome]
for eVec in val:
    correctedCodeword = msgRx + eVec
    # print(msgTx, correctedCodeword)
    print(f'syndrome: {tuple((correctedCodeword @ H.T).tolist())}, '
          f'eVec: {eVec}, Diff: {np.sum(correctedCodeword != msgTx)}'
          f' {np.all(eVec == errorVec)}\n')
# ---- for this to work we need to know the 'errorVec' at the receiver 
# which is not practical, and all the correctedCodeword's have same syndrome
# IS THERE ANOTHER WAY TO PARTITION THE CODE SPACE TO HAVE DISTINCT SYNDROMES?


# np.count_nonzero(np.where(correctedCodeword != msgTx)): 
#   doesn't work if there is a non-zero element


# system = BMOCZ(K, PZrad=0)
# ch = SlowFadingChannel(noise_var=10**(-20/10), taps=L)
# noise is disabled to analyse the alogorithm in an ideal case


# infoTx = np.random.randint(0, 2, bch.B)
# msgTx = bch.msgEncoding(infoTx) + e0

# sigTx = system.coeffCon(msgTx)
# sigTx *= np.sqrt(ENERGY / np.abs(sigTx)**2)

# rotation = np.random.uniform(0, 2*np.pi)
# sigRx, h = ch.frequencySelective(sigTx, noiseFlag=False, rotation=rotation)

# # fractional offset estimation using oversampled DiZeT decoder
# sigRxFRO = system.ffoEstCor(sigRx, Q)
# msgRx = system.fftDizet(sigRxFRO)

# synd = tuple((galois.GF2(msgRx) @ bch.H.T).tolist())
# e0Hat = synTable[synd]
# ind = np.where(e0Hat == 1)
# u = rotation//(2*np.pi/K)
# print(f'rotation: {np.round(rotation, 5)}, u: {u}'
#         f'\n  fractional rotation: {rotation-u}')
# print(f'    Estimated integer rotation: {ind}, {ind[0]==u}')
# codewordHat = np.roll(msgRx, -ind[0]) - e0
# infoRx = codewordHat[-bch.B:]