import numpy as np
import pandas as pd


def init():
    wav_N = 3  # 1575
    wav_lo = 0.97  # in microns
    wav_hi = 1.4
    blaze_angle = 80.5 * np.pi / 180
    G = 13.33 * 1e-3  # lines per um
    d = 1 / G
    # n=

    ord_blu = int(2*d*np.sin(blaze_angle)/wav_lo) + 1

    ord_red = int(2*d*np.sin(blaze_angle)/wav_hi)
    #print('Creating echelle orders...')
    order = []
    wave = []
    while ord_red < ord_blu + 1:

        wav_blz = 2 * np.sin(blaze_angle) / (G * ord_red)
        wav_min = wav_blz - wav_blz / (2 * ord_red) - 0.0018
        wav_max = wav_blz + wav_blz / (2 * ord_red) + 0.0018
        dwav = (wav_max - wav_min) / wav_N
        k = 0
        dw = np.abs(wav_max - wav_min)
        print(ord_red, wav_min * 1e3, wav_max * 1e3, dw * 1e3)
        while k <= wav_N:
            order.append(ord_red)
            wave.append(wav_min)
            wav_min += dwav
            k += 1
        ord_red += 1


    specout = pd.DataFrame()
    specout['order'] = order
    specout['wave'] = wave

    return specout


def init_order(order):
    wav_N = 25
    #wav_lo = 0.97  # in microns
    #wav_hi = 1.31
    # for ilocater
    blaze_angle = 80.5 * np.pi / 180
    G = 13.33 * 1e-3  # lines per um
    d = 1 / G

    wav_blz = 2 * np.sin(blaze_angle) / (G * order)
    wav_min = wav_blz - wav_blz / (2 * order)
    wav_max = wav_blz + wav_blz / (2 * order)
    dwav = (wav_max - wav_min) / wav_N
    k = 0
    ordout = []
    wave = []
    while k <= wav_N:
        ordout.append(order)
        wave.append(wav_min)
        wav_min += dwav
        k += 1

    specout = pd.DataFrame()
    specout['order'] = ordout
    specout['wave'] = wave

    return specout


def init_order_N(order, Nwaves):
    wav_N = Nwaves
    #wav_lo = 0.97  # in microns
    #wav_hi = 1.31
    # for ilocater
    blaze_angle = 80.5 * np.pi / 180
    G = 13.33 * 1e-3  # lines per um
    d = 1 / G

    wav_blz = 2 * np.sin(blaze_angle) / (G * order)
    wav_min = wav_blz - wav_blz / (2 * order)
    wav_max = wav_blz + wav_blz / (2 * order)
    dwav = (wav_max - wav_min) / wav_N
    k = 0
    ordout = []
    wave = []
    while k <= wav_N:
        ordout.append(order)
        wave.append(wav_min)
        wav_min += dwav
        k += 1

    specout = pd.DataFrame()
    specout['order'] = ordout
    specout['wave'] = wave

    return specout


if __name__ == '__main__':

    init()
