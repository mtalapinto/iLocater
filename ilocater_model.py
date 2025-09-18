from astropy.io import fits
import pandas as pd
import zospy as zp
from matplotlib.colors import LogNorm
import clr, os, sys
import matplotlib.pyplot as plt
import numpy as np
from zospy.analyses.psf.huygens_psf import HuygensPSF
from scipy.ndimage import shift
import binary_mask
from scipy.signal import fftconvolve
from scipy.signal import convolve2d
from skimage.transform import resize
from matplotlib.colors import LogNorm  # import from colors
from scipy.ndimage import zoom
import binary_mask
import echelle_orders
import sims_analysis
import warnings
warnings.simplefilter(action='ignore', category=UserWarning)
import os
from scipy.special import erf
from scipy.interpolate import interp1d


def cte_invar_model(t, L):

    t = t + 273.15
    a = -5.265e1
    b = 1.009e-1
    c = 8.395e-4
    d = -1.973e-6
    e = 8.794e-11

    y = a + b * t + c * t ** 2 + d * t ** 3 + e * t ** 4   #  solves in m/m, adimensional for lengths in m

    deltaL = y * L * 1e-8

    return L + deltaL


def cte_silicon_model(t):
    t = t + 273.15
    a = 1.00500E-05
    b =  -5.99688E-06
    c = 1.25574E-06
    d = -1.12086E-07
    e = 3.63225E-09
    f = 2.67708E-02
    g =  -1.22829E-04
    h = 1.62544E-18
    i = 4.72374E+02
    j =  -3.58796E+04
    k =  -1.24191E+07
    l =  1.25972E+09

    #func = ((4.8 * 1e-5 * t ** 3 + (a * t ** 5 + b * t ** 5.5 + c * t ** 6 + d * t ** 6.5 + e * t ** 7) * (1 / 2 + m.erf(t - 15) / 2)) * (1 / 2 + m.erf(0.2 * (t - 52)) / 2) + ((-47.6 + f * (t - 76) ** 2 + g * (t - 76) ** 3 + h * (t - 76) ** 9) * (1 / 2 + m.erf(0.2 * (t - 52)) / 2)) * (1 / 2 - m.erf(0.1 * (t - 200)) / 2) + ((i + j / t + k / (t ** 2) + l / (t ** 3)) * (1 / 2 - m.erf(0.1 * (t - 200)) / 2)))    # 1e-8/K
    term1 = (4.8e-5 * t ** 3 +
             (a * t ** 5 + b * t ** 5.5 + c * t ** 6 + d * t ** 6.5 + e * t ** 7) *
             (0.5 + 0.5 * erf(t - 15)))

    term2 = ((-47.6 + f * (t - 76) ** 2 + g * (t - 76) ** 3 + h * (t - 76) ** 9) *
             (0.5 + 0.5 * erf(0.2 * (t - 52))))

    term3 = ((i + j / t + k / t ** 2 + l / t ** 3) *
             (0.5 - 0.5 * erf(0.1 * (t - 200))))

    func = (term1 * (0.5 + 0.5 * erf(0.2 * (t - 52))) +
            term2 * (0.5 - 0.5 * erf(0.1 * (t - 200))) +
            term3)
    return func   # solves for 1e-8/K, it is multipled to delta T, get alpha.


def linear_expansion_invar(t, L):
    t = t + 273.15   # in K
    data = pd.read_csv('mech/Invar_LE.txt', sep=',')
    cubic_interp_func = interp1d(data['t'].values, data['y'].values, kind='linear')
    y_T = cubic_interp_func(t)
    #deltaL = y_T * L * 1e-8
    Tref = 293   # in K, or 20 C
    alpha = y_T * 1e-5 / (t - Tref)
    Tsys = -193 + 273.15
    deltaL = alpha * (t - Tsys) * L
    return L + deltaL


def linear_expansion_silicon(t, L):
    t = t + 273.15
    data = pd.read_csv('mech/Siliconplot.txt', sep=',')
    cubic_interp_func = interp1d(data['t'].values, data['alpha'].values, kind='linear')
    alpha = cubic_interp_func(t)
    Tref = -193. + 273.15
    dT = (t - Tref)
    deltaL = alpha * dT * L * 1e-8
    return L + deltaL


def effective_core_size(wave):
    a = 5.8 / 2
    NA = 0.14
    V = 2 * np.pi * a * NA / wave
    w = a * (0.65 + 1.619 / (V ** (3/2)) + 2.879 / (V ** (6)))
    mfd = 2 * w

    return mfd


def ccd_imsize(wave):
    fibsize = effective_core_size(wave)  # um
    fno_coll = 4.5
    fno_cam = 16.2
    Mag_factor = fno_cam / fno_coll
    imsize = Mag_factor * fibsize
    return imsize


def rescale_psf(convolved_psf, target_size):
    """
    Rescale a convolved PSF to a given target size.

    Parameters
    ----------
    convolved_psf : 2D np.ndarray
        The PSF after convolution (larger size)
    target_size : int or tuple
        The desired output size (pixels). If int, assumes square.

    Returns
    -------
    psf_rescaled : 2D np.ndarray
        PSF resized to target_size.
    """
    if isinstance(target_size, int):
        target_size = (target_size, target_size)

    psf_rescaled = resize(convolved_psf, target_size, preserve_range=True)
    return psf_rescaled


def plot_mask(mask, axs):
    axs.imshow(mask,
               origin="lower",
               aspect='equal',  # or 'auto' if pixel aspect is not square
               cmap="inferno")
    axs.set_xlabel("x [um]")
    axs.set_ylabel("y [um]")
    axs.set_title(r"Slit mask")


def plot_psf(psf, axs):
    axs.imshow(psf,
               norm=LogNorm(vmin=1e-6),
               origin="lower",
               aspect='equal',  # or 'auto' if pixel aspect is not square
               cmap="inferno")
    axs.set_xlabel("x [um]")
    axs.set_ylabel("y [um]")
    axs.set_title(r"PSF")


def plot_img(img, axs):
    axs.imshow(img,
               norm=LogNorm(vmin=1e-6),
               origin="lower",
               aspect='equal',  # or 'auto' if pixel aspect is not square
               cmap="inferno")
    axs.set_xlabel("x [um]")
    axs.set_ylabel("y [um]")
    axs.set_title(r"Slit Mask$\ast$PSF")


def plot_img_at_det(img, axs):
    axs.imshow(img,
               norm=LogNorm(vmin=1e-6),
               origin="lower",
               aspect='equal',  # or 'auto' if pixel aspect is not square
               cmap="inferno")
    axs.set_xlabel("X [pix]")
    axs.set_ylabel("Y [pix]")
    axs.set_title("Detector")


def run_model_64(imgname):
    print('iLocater simulation started.')
    zos = zp.ZOS()

    # Attach to the running OpticStudio instance (the file open in the UI)
    # oss = zos.connect(mode="extension")            # optionally: instance_number=0,1,...
    oss = zos.connect(mode="standalone")  # optionally: instance_number=0,1,...
    filename = r"C:\Users\tala.1\Documents\iLocater\Simulations\pyzmx\iLocater_geo_defocus.zmx"  # <-- change this to your file
    print("File time creation: ", os.path.getmtime(filename))
    oss.load(filename, saveifneeded=False)
    print("Currently open file:", oss.SystemFile)  # path of the open lens file
    # Now you can use oss.LDE, oss.SystemData, analyses, etc.

    # Last surface in sequential LDE
    last_surf = oss.LDE.NumberOfSurfaces
    # print("Last surface index:", last_surf)
    system_data = oss.SystemData
    num_wav = system_data.Wavelengths.NumberOfWavelengths
    print("Number of wavelengths:", num_wav)
    wav = system_data.Wavelengths.GetWavelength(3).Wavelength
    configs = oss.MCE.NumberOfConfigurations
    # Example: choose a field index (1-based)
    hx, hy = 0., 0.
    px, py = 0., 0.
    # field_idx = 1

    # Basic optics
    npix = 4096
    pixsize = 10  # in um
    fno_coll = 4.5
    fno_cam = 16.2
    Mag_factor = fno_cam / fno_coll
    fibsize = 5.8
    fibsize_ccd = fibsize * Mag_factor
    nom_samp = fibsize_ccd / pixsize

    # Detector definition

    pixsize = 10  # um
    det_npix = 4096
    detector = np.zeros((det_npix, det_npix))
    # psf_pixel_scale = 0.015
    y_offset = 0  # offset in pixels
    x_offset = 0
    omin = 114
    omax = 152

    xout, yout = [], []
    zout, orderout, waveout = [], [], []
    cx, cy = [], []
    orders = np.arange(omin, omax + 1)
    n = 0

    print('Gettting centroids and PSF')
    for confs in range(configs - 1):
        conf = confs + 1
        oss.MCE.SetCurrentConfiguration(conf)
        spec = echelle_orders.init_order(orders[n])
        waves = spec['wave'].values
        # print(waves)
        waves = waves[:-1]

        print('Conf no. = ', conf)
        if conf != 20:
            kwave = 0
            for wave in waves:
                # print(wave)
                nwave = 1
                system_data.Wavelengths.GetWavelength(1).Wavelength = wave
                # print(nwave)
                raytrace_result = zp.analyses.raysandspots.SingleRayTrace(
                    hy=hy, py=py, wavelength=1, global_coordinates=False, field=0
                ).run(oss)

                rays = raytrace_result.data.real_ray_trace_data
                # print(rays.keys())
                # print(rays["Angle in"].values[-1])

                x_im = rays["X-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + x_offset
                y_im = rays["Y-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + y_offset

                cx.append(rays["X-coordinate"].values[-1])
                cy.append(rays["Y-coordinate"].values[-1])
                # print(x_im, y_im)

                # Set PSF settings
                img_delta = 1  # um/pixel
                psf = HuygensPSF()
                psf.settings.image_sampling = "64x64"
                psf.settings.pupil_sampling = "64x64"
                psf.settings.image_delta = img_delta  # width of sampling pixels in um
                psf.settings.wavelength = nwave
                psf.settings.field = 1
                psfres = psf.run(oss)
                z = psfres.data  # PSF data
                if z is not None:
                    # We load binary mask, 64x64, with 1um per pix
                    mask = binary_mask.do_circle_mask_per_wave(wave)
                    fig, axs = plt.subplots(1, 4, figsize=[12, 4])
                    plot_mask(mask, axs[0])
                    zz = fftconvolve(mask, z, mode="same")
                    plot_psf(z, axs[1])
                    plot_img(zz, axs[2])

                    # So far so good. PSF 64x64 1um per pixel
                    # We crop to have 60x60 array
                    cropix = 2
                    zz = zz[cropix:-cropix, cropix:-cropix]

                    Nx, Ny = zz.shape
                    scale = int(Nx / pixsize)
                    zz_det = zz.reshape(scale, pixsize, scale, pixsize).sum(axis=(1, 3))
                    plot_img_at_det(zz_det, axs[3])
                    wavetoplot = np.round(wave, 6)
                    plt.title(r"$\lambda$ = " + str(wavetoplot) + "um")
                    plt.savefig(r"output/subplots/psf_wno_" + str(int(kwave)) + ".jpg", dpi=100)
                    plt.clf()
                    plt.close()
                    kwave += 1

                    ph, pw = zz_det.shape
                    half_h, half_w = ph // 2, pw // 2

                    x_im_int, y_im_int = int(round(x_im)), int(round(y_im))
                    y_start = y_im_int - half_h
                    y_end = y_start + ph
                    x_start = x_im_int - half_w
                    x_end = x_start + pw

                    # Safety: clip to detector boundaries
                    ys0 = max(y_start, 0)
                    ys1 = min(y_end, detector.shape[0])
                    xs0 = max(x_start, 0)
                    xs1 = min(x_end, detector.shape[1])

                    # Overlapping region in PSF
                    py0 = ys0 - y_start
                    py1 = py0 + (ys1 - ys0)
                    px0 = xs0 - x_start
                    px1 = px0 + (xs1 - xs0)
                    # Place the PSF into the detector (additive, in case multiple PSFs go in)
                    if (y_start >= 0 and x_start >= 0 and
                            y_end <= detector.shape[0] and
                            x_end <= detector.shape[1]):
                        detector[y_start:y_end, x_start:x_end] += zz_det
                        orderout.append(orders[n])
                        xout.append(x_im_int)
                        yout.append(y_im_int)
                        waveout.append(wave)

                        # detector[ys0:ys1, xs0:xs1] += zz_det[py0:py1, px0:px1]

        n += 1
    #detector /= detector.max()

    outpd = pd.DataFrame()
    outpd['order'] = orderout
    outpd['wave'] = waveout
    outpd['X'] = xout
    outpd['Y'] = yout
    outpd.to_csv('output/' + imgname + '.csv', index=False, header=True)

    # Save to FITS
    hdu = fits.PrimaryHDU(detector.astype(np.float32))
    hdul = fits.HDUList([hdu])
    hdul.writeto(r"output/" + imgname + ".fits", overwrite=True)

    #plt.figure(figsize=(6, 6))
    #plt.imshow(detector, origin="lower", cmap="inferno")
    #plt.xlabel("Detector X [pixels]")
    #plt.ylabel("Detector Y [pixels]")
    #plt.title("PSFs on 2048×2048 Detector")
    #plt.colorbar(label="Intensity")
    #plt.show()


def run_model_128(imgname):
    print('iLocater simulation started.')
    zos = zp.ZOS()

    # Attach to the running OpticStudio instance (the file open in the UI)
    # oss = zos.connect(mode="extension")            # optionally: instance_number=0,1,...
    oss = zos.connect(mode="standalone")  # optionally: instance_number=0,1,...
    filename = r"C:\Users\tala.1\Documents\iLocater\Simulations\pyzmx\iLocater_geo_defocus.zmx"  # <-- change this to your file
    print("File time creation: ", os.path.getmtime(filename))
    oss.load(filename, saveifneeded=False)
    print("Currently open file:", oss.SystemFile)  # path of the open lens file
    # Now you can use oss.LDE, oss.SystemData, analyses, etc.

    # Last surface in sequential LDE
    last_surf = oss.LDE.NumberOfSurfaces
    # print("Last surface index:", last_surf)
    system_data = oss.SystemData
    num_wav = system_data.Wavelengths.NumberOfWavelengths
    print("Number of wavelengths:", num_wav)
    wav = system_data.Wavelengths.GetWavelength(3).Wavelength
    configs = oss.MCE.NumberOfConfigurations
    # Example: choose a field index (1-based)
    hx, hy = 0., 0.
    px, py = 0., 0.
    # field_idx = 1

    # Basic optics
    npix = 4096
    pixsize = 10  # in um
    fno_coll = 4.5
    fno_cam = 16.2
    Mag_factor = fno_cam / fno_coll
    fibsize = 5.8
    fibsize_ccd = fibsize * Mag_factor
    nom_samp = fibsize_ccd / pixsize

    # Detector definition

    pixsize = 10  # um
    det_npix = 4096
    detector = np.zeros((det_npix, det_npix))
    # psf_pixel_scale = 0.015
    y_offset = 0  # offset in pixels
    x_offset = 0
    omin = 114
    omax = 152

    xout, yout = [], []
    zout, orderout, waveout = [], [], []
    cx, cy = [], []
    orders = np.arange(omin, omax + 1)
    n = 0

    print('Gettting centroids and PSF')
    for confs in range(configs - 1):
        conf = confs + 1
        oss.MCE.SetCurrentConfiguration(conf)
        spec = echelle_orders.init_order(orders[n])
        waves = spec['wave'].values
        # print(waves)
        waves = waves[:-1]
        waves = np.sort(waves)
        print('Conf no. = ', conf)
        if conf != 20:
            kwave = 0
            for wave in waves:
                # print(wave)
                nwave = 1
                system_data.Wavelengths.GetWavelength(1).Wavelength = wave
                # print(nwave)
                raytrace_result = zp.analyses.raysandspots.SingleRayTrace(
                    hy=hy, py=py, wavelength=1, global_coordinates=False, field=0
                ).run(oss)

                rays = raytrace_result.data.real_ray_trace_data
                # print(rays.keys())
                # print(rays["Angle in"].values[-1])

                x_im = rays["X-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + x_offset
                y_im = rays["Y-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + y_offset

                cx.append(rays["X-coordinate"].values[-1])
                cy.append(rays["Y-coordinate"].values[-1])
                # print(x_im, y_im)

                # Set PSF settings
                img_delta = 1  # um/pixel
                psf = HuygensPSF()
                psf.settings.image_sampling = "128x128"
                psf.settings.pupil_sampling = "128x128"
                psf.settings.image_delta = img_delta  # width of sampling pixels in um
                psf.settings.wavelength = nwave
                psf.settings.field = 1
                psfres = psf.run(oss)
                z = psfres.data  # PSF data
                if z is not None:
                    # We load binary mask, 64x64, with 1um per pix
                    mask = binary_mask.do_circle_mask_per_wave_128(wave)
                    fig, axs = plt.subplots(1, 4, figsize=[12, 4])
                    #plot_mask(mask, axs[0])
                    zz = fftconvolve(mask, z, mode="same")
                    #plot_psf(z, axs[1])
                    #plot_img(zz, axs[2])

                    # So far so good. PSF 64x64 1um per pixel
                    # We crop to have 60x60 array
                    cropix = 4
                    zz = zz[cropix:-cropix, cropix:-cropix]

                    Nx, Ny = zz.shape
                    scale = int(Nx / pixsize)
                    zz_det = zz.reshape(scale, pixsize, scale, pixsize).sum(axis=(1, 3))
                    #plot_img_at_det(zz_det, axs[3])
                    wavetoplot = np.round(wave, 4)
                    #plt.suptitle(r"$\lambda$ = " + str(wavetoplot) + "um")
                    #plt.savefig(r"output/subplots/psf_wno_" + str(wavetoplot) + ".jpg", dpi=100)
                    #plt.show()
                    #plt.clf()
                    #plt.close()
                    kwave += 1

                    ph, pw = zz_det.shape
                    half_h, half_w = ph // 2, pw // 2

                    x_im_int, y_im_int = int(round(x_im)), int(round(y_im))
                    y_start = y_im_int - half_h
                    y_end = y_start + ph
                    x_start = x_im_int - half_w
                    x_end = x_start + pw

                    # Safety: clip to detector boundaries
                    ys0 = max(y_start, 0)
                    ys1 = min(y_end, detector.shape[0])
                    xs0 = max(x_start, 0)
                    xs1 = min(x_end, detector.shape[1])

                    # Overlapping region in PSF
                    py0 = ys0 - y_start
                    py1 = py0 + (ys1 - ys0)
                    px0 = xs0 - x_start
                    px1 = px0 + (xs1 - xs0)
                    # Place the PSF into the detector (additive, in case multiple PSFs go in)
                    if (y_start >= 0 and x_start >= 0 and
                            y_end <= detector.shape[0] and
                            x_end <= detector.shape[1]):
                        detector[y_start:y_end, x_start:x_end] += zz_det
                        orderout.append(orders[n])
                        xout.append(x_im_int)
                        yout.append(y_im_int)
                        waveout.append(wave)

                        # detector[ys0:ys1, xs0:xs1] += zz_det[py0:py1, px0:px1]

        n += 1
    #detector /= detector.max()

    outpd = pd.DataFrame()
    outpd['order'] = orderout
    outpd['wave'] = waveout
    outpd['X'] = xout
    outpd['Y'] = yout
    outpd.to_csv('output/' + imgname + '.csv', index=False, header=True)

    # Save to FITS
    hdu = fits.PrimaryHDU(detector.astype(np.float32))
    hdul = fits.HDUList([hdu])
    hdul.writeto(r"output/" + imgname + ".fits", overwrite=True)

    #plt.figure(figsize=(6, 6))
    #plt.imshow(detector, origin="lower", cmap="inferno")
    #plt.xlabel("Detector X [pixels]")
    #plt.ylabel("Detector Y [pixels]")
    #plt.title("PSFs on 2048×2048 Detector")
    #plt.colorbar(label="Intensity")
    #plt.show()


def run_model_256(imgname):
    print('iLocater simulation started.')
    zos = zp.ZOS()

    # Attach to the running OpticStudio instance (the file open in the UI)
    # oss = zos.connect(mode="extension")            # optionally: instance_number=0,1,...
    oss = zos.connect(mode="standalone")  # optionally: instance_number=0,1,...
    filename = r"C:\Users\tala.1\Documents\iLocater\Simulations\pyzmx\iLocater_geo.zmx"  # <-- change this to your file
    print("File time creation: ", os.path.getmtime(filename))
    oss.load(filename, saveifneeded=False)
    print("Currently open file:", oss.SystemFile)  # path of the open lens file
    # Now you can use oss.LDE, oss.SystemData, analyses, etc.

    # Last surface in sequential LDE
    last_surf = oss.LDE.NumberOfSurfaces
    # print("Last surface index:", last_surf)
    system_data = oss.SystemData
    num_wav = system_data.Wavelengths.NumberOfWavelengths
    print("Number of wavelengths:", num_wav)
    wav = system_data.Wavelengths.GetWavelength(3).Wavelength
    configs = oss.MCE.NumberOfConfigurations
    # Example: choose a field index (1-based)
    hx, hy = 0., 0.
    px, py = 0., 0.
    # field_idx = 1

    # Basic optics
    npix = 4096
    pixsize = 10  # in um
    fno_coll = 4.5
    fno_cam = 16.2
    Mag_factor = fno_cam / fno_coll
    fibsize = 5.8
    fibsize_ccd = fibsize * Mag_factor
    nom_samp = fibsize_ccd / pixsize

    # Detector definition

    pixsize = 10  # um
    det_npix = 4096
    detector = np.zeros((det_npix, det_npix))
    # psf_pixel_scale = 0.015
    y_offset = 0  # offset in pixels
    x_offset = 0
    omin = 114
    omax = 152

    xout, yout = [], []
    zout, orderout, waveout = [], [], []
    cx, cy = [], []
    orders = np.arange(omin, omax + 1)
    n = 0

    print('Gettting centroids and PSF')
    for confs in range(configs - 1):
        conf = confs + 1
        oss.MCE.SetCurrentConfiguration(conf)
        spec = echelle_orders.init_order(orders[n])
        waves = spec['wave'].values
        # print(waves)
        waves = waves[:-1]
        waves = np.sort(waves)
        print('Conf no. = ', conf)
        if conf != 20:
            kwave = 0
            for wave in waves:
                # print(wave)
                nwave = 1
                system_data.Wavelengths.GetWavelength(1).Wavelength = wave
                # print(nwave)
                raytrace_result = zp.analyses.raysandspots.SingleRayTrace(
                    hy=hy, py=py, wavelength=1, global_coordinates=False, field=0
                ).run(oss)

                rays = raytrace_result.data.real_ray_trace_data
                # print(rays.keys())
                # print(rays["Angle in"].values[-1])

                x_im = rays["X-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + x_offset
                y_im = rays["Y-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + y_offset

                cx.append(rays["X-coordinate"].values[-1])
                cy.append(rays["Y-coordinate"].values[-1])
                # print(x_im, y_im)

                # Set PSF settings
                img_delta = 1  # um/pixel
                psf = HuygensPSF()
                psf.settings.image_sampling = "256x256"
                psf.settings.pupil_sampling = "256x256"
                psf.settings.image_delta = img_delta  # width of sampling pixels in um
                psf.settings.wavelength = nwave
                psf.settings.field = 1
                psfres = psf.run(oss)
                z = psfres.data  # PSF data
                if z is not None:
                    # We load binary mask, 64x64, with 1um per pix
                    mask = binary_mask.do_circle_mask_per_wave_256(wave)
                    #fig, axs = plt.subplots(1, 4, figsize=[12, 4])
                    #plot_mask(mask, axs[0])
                    zz = fftconvolve(mask, z, mode="same")
                    #plot_psf(z, axs[1])
                    #plot_img(zz, axs[2])

                    # So far so good. PSF 64x64 1um per pixel
                    # We crop to have 60x60 array
                    cropix = 3
                    zz = zz[cropix:-cropix, cropix:-cropix]

                    Nx, Ny = zz.shape
                    scale = int(Nx / pixsize)
                    zz_det = zz.reshape(scale, pixsize, scale, pixsize).sum(axis=(1, 3))
                    #plot_img_at_det(zz_det, axs[3])
                    #wavetoplot = np.round(wave, 4)
                    #plt.suptitle(r"$\lambda$ = " + str(wavetoplot) + "um")
                    #plt.savefig(r"output/subplots/256/psf_wno_" + str(wavetoplot) + ".jpg", dpi=100)
                    #plt.show()
                    #plt.clf()
                    #plt.close()
                    kwave += 1

                    ph, pw = zz_det.shape
                    half_h, half_w = ph // 2, pw // 2

                    x_im_int, y_im_int = int(round(x_im)), int(round(y_im))
                    y_start = y_im_int - half_h
                    y_end = y_start + ph
                    x_start = x_im_int - half_w
                    x_end = x_start + pw

                    # Safety: clip to detector boundaries
                    ys0 = max(y_start, 0)
                    ys1 = min(y_end, detector.shape[0])
                    xs0 = max(x_start, 0)
                    xs1 = min(x_end, detector.shape[1])

                    # Overlapping region in PSF
                    py0 = ys0 - y_start
                    py1 = py0 + (ys1 - ys0)
                    px0 = xs0 - x_start
                    px1 = px0 + (xs1 - xs0)
                    # Place the PSF into the detector (additive, in case multiple PSFs go in)
                    if (y_start >= 0 and x_start >= 0 and
                            y_end <= detector.shape[0] and
                            x_end <= detector.shape[1]):
                        detector[y_start:y_end, x_start:x_end] += zz_det
                        orderout.append(orders[n])
                        xout.append(x_im_int)
                        yout.append(y_im_int)
                        waveout.append(wave)

                        # detector[ys0:ys1, xs0:xs1] += zz_det[py0:py1, px0:px1]

        n += 1
    #detector /= detector.max()

    outpd = pd.DataFrame()
    outpd['order'] = orderout
    outpd['wave'] = waveout
    outpd['X'] = xout
    outpd['Y'] = yout
    outpd.to_csv('output/' + imgname + '.csv', index=False, header=True)

    # Save to FITS
    hdu = fits.PrimaryHDU(detector.astype(np.float32))
    hdul = fits.HDUList([hdu])
    hdul.writeto(r"output/" + imgname + ".fits", overwrite=True)

    #plt.figure(figsize=(6, 6))
    #plt.imshow(detector, origin="lower", cmap="inferno")
    #plt.xlabel("Detector X [pixels]")
    #plt.ylabel("Detector Y [pixels]")
    #plt.title("PSFs on 2048×2048 Detector")
    #plt.colorbar(label="Intensity")
    #plt.show()


def run_model_256_test(imgname):
    print('iLocater simulation started.')
    zos = zp.ZOS()

    # Attach to the running OpticStudio instance (the file open in the UI)
    # oss = zos.connect(mode="extension")            # optionally: instance_number=0,1,...
    oss = zos.connect(mode="standalone")  # optionally: instance_number=0,1,...
    filename = r"C:\Users\tala.1\Documents\iLocater\Simulations\pyzmx\iLocater_geo.zmx"  # <-- change this to your file
    print("File time creation: ", os.path.getmtime(filename))
    oss.load(filename, saveifneeded=False)
    print("Currently open file:", oss.SystemFile)  # path of the open lens file
    # Now you can use oss.LDE, oss.SystemData, analyses, etc.

    # Last surface in sequential LDE
    last_surf = oss.LDE.NumberOfSurfaces
    # print("Last surface index:", last_surf)
    system_data = oss.SystemData
    num_wav = system_data.Wavelengths.NumberOfWavelengths
    print("Number of wavelengths:", num_wav)
    wav = system_data.Wavelengths.GetWavelength(3).Wavelength
    configs = oss.MCE.NumberOfConfigurations
    # Example: choose a field index (1-based)
    hx, hy = 0., 0.
    px, py = 0., 0.

    # Basic optics

    # Detector definition

    pixsize = 10  # um
    det_npix = 4096
    detector = np.zeros((det_npix, det_npix))
    fno_coll = 4.5
    fno_cam = 16.2
    Mag_factor = fno_cam / fno_coll
    fibsize = 5.8
    fibsize_ccd = fibsize * Mag_factor
    nom_samp = fibsize_ccd / pixsize
    print("Nominal sampling for 5.8um fiber size = ", nom_samp, ' pix')
    # psf_pixel_scale = 0.015
    y_offset = 0  # offset in pixels
    x_offset = 0
    omin = 114
    omax = 152

    xout, yout = [], []
    zout, orderout, waveout = [], [], []
    cx, cy = [], []
    orders = np.arange(omin, omax + 1)
    n = 0
    Nwaves = 4
    print('Gettting centroids and PSF')
    for confs in range(configs - 1):
        print('Conf no. = ', confs)

        conf = confs + 1
        oss.MCE.SetCurrentConfiguration(conf)
        spec = echelle_orders.init_order_N(orders[n], Nwaves)
        waves = spec['wave'].values
        # print(waves)
        waves = waves[:-1]
        waves = np.sort(waves)
        kwave = 0
        for wave in waves:
            # print(wave)
            nwave = 1
            system_data.Wavelengths.GetWavelength(1).Wavelength = wave
            # print(nwave)
            raytrace_result = zp.analyses.raysandspots.SingleRayTrace(
                hy=hy, py=py, wavelength=1, global_coordinates=False, field=0
            ).run(oss)

            rays = raytrace_result.data.real_ray_trace_data
            # print(rays.keys())
            # print(rays["Angle in"].values[-1])

            x_im = rays["X-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + x_offset
            y_im = rays["Y-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + y_offset

            cx.append(rays["X-coordinate"].values[-1])
            cy.append(rays["Y-coordinate"].values[-1])
            # print(x_im, y_im)

            # Set PSF settings
            img_delta = 1  # um/pixel
            psf = HuygensPSF()
            psf.settings.image_sampling = "256x256"
            psf.settings.pupil_sampling = "256x256"
            psf.settings.image_delta = img_delta  # width of sampling pixels in um
            psf.settings.wavelength = nwave
            psf.settings.field = 1
            psfres = psf.run(oss)
            z = psfres.data  # PSF data
            if z is not None:
                # We load binary mask, 64x64, with 1um per pix
                mask = binary_mask.do_circle_mask_per_wave_256(wave)
                # fig, axs = plt.subplots(1, 4, figsize=[12, 4])
                # plot_mask(mask, axs[0])
                zz = fftconvolve(mask, z, mode="same")
                # plot_psf(z, axs[1])
                # plot_img(zz, axs[2])

                # So far so good. PSF 64x64 1um per pixel
                # We crop to have 60x60 array
                cropix = 3
                zz = zz[cropix:-cropix, cropix:-cropix]

                Nx, Ny = zz.shape
                scale = int(Nx / pixsize)
                zz_det = zz.reshape(scale, pixsize, scale, pixsize).sum(axis=(1, 3))
                # plot_img_at_det(zz_det, axs[3])
                # wavetoplot = np.round(wave, 4)
                # plt.suptitle(r"$\lambda$ = " + str(wavetoplot) + "um")
                # plt.savefig(r"output/subplots/256/psf_wno_" + str(wavetoplot) + ".jpg", dpi=100)
                # plt.show()
                # plt.clf()
                # plt.close()
                kwave += 1

                ph, pw = zz_det.shape
                half_h, half_w = ph // 2, pw // 2

                x_im_int, y_im_int = int(round(x_im)), int(round(y_im))
                y_start = y_im_int - half_h
                y_end = y_start + ph
                x_start = x_im_int - half_w
                x_end = x_start + pw

                # Safety: clip to detector boundaries
                ys0 = max(y_start, 0)
                ys1 = min(y_end, detector.shape[0])
                xs0 = max(x_start, 0)
                xs1 = min(x_end, detector.shape[1])

                # Overlapping region in PSF
                py0 = ys0 - y_start
                py1 = py0 + (ys1 - ys0)
                px0 = xs0 - x_start
                px1 = px0 + (xs1 - xs0)
                # Place the PSF into the detector (additive, in case multiple PSFs go in)
                if (y_start >= 0 and x_start >= 0 and
                        y_end <= detector.shape[0] and
                        x_end <= detector.shape[1]):
                    detector[y_start:y_end, x_start:x_end] += zz_det
                    orderout.append(orders[n])
                    xout.append(x_im_int)
                    yout.append(y_im_int)
                    waveout.append(wave)

                    # detector[ys0:ys1, xs0:xs1] += zz_det[py0:py1, px0:px1]


        n += 1
    #detector /= detector.max()

    outpd = pd.DataFrame()
    outpd['order'] = orderout
    outpd['wave'] = waveout
    outpd['X'] = xout
    outpd['Y'] = yout
    outpd.to_csv('output/test/' + imgname + '_test.csv', index=False, header=True)

    # Save to FITS
    hdu = fits.PrimaryHDU(detector.astype(np.float32))
    hdul = fits.HDUList([hdu])
    hdul.writeto(r"output/test/" + imgname + "_test.fits", overwrite=True)

    sims_analysis.build_features_database_test(imgname)

    #plt.figure(figsize=(6, 6))
    #plt.imshow(detector, origin="lower", cmap="inferno")
    #plt.xlabel("Detector X [pixels]")
    #plt.ylabel("Detector Y [pixels]")
    #plt.title("PSFs on 2048×2048 Detector")
    #plt.colorbar(label="Intensity")
    #plt.show()


def run_model_256_focus(imgname, focus):
    print('iLocater simulation started.')
    # Connect OpticStudio
    zos = zp.ZOS()
    oss = zos.connect(mode="standalone")  # optionally: instance_number=0,1,...
    filename = r"C:\Users\tala.1\Documents\iLocater\Simulations\pyzmx\iLocater_geo.zmx"  # <-- change this to your file
    print("File time creation: ", os.path.getmtime(filename))
    oss.load(filename, saveifneeded=False)
    print("Currently open file:", oss.SystemFile)  # path of the open lens file

    # Last surface in sequential LDE
    system_data = oss.SystemData
    configs = oss.MCE.NumberOfConfigurations
    #configs =2

    # Field data
    hx, hy = 0., 0.
    px, py = 0., 0.

    # Detector definition
    pixsize = 10  # um
    det_npix = 4096
    detector = np.zeros((det_npix, det_npix))
    fno_coll = 4.5
    fno_cam = 16.2
    Mag_factor = fno_cam / fno_coll
    fibsize = 5.8
    fibsize_ccd = fibsize * Mag_factor
    nom_samp = fibsize_ccd / pixsize
    print("Nominal sampling for 5.8um fiber size = ", nom_samp, ' pix')
    # psf_pixel_scale = 0.015
    y_offset = 0  # offset in pixels
    x_offset = 0
    omin = 114
    omax = 152

    xout, yout = [], []
    zout, orderout, waveout = [], [], []
    cx, cy = [], []
    orders = np.arange(omin, omax + 1)
    n = 0
    Nwaves = 25
    print('Gettting centroids and PSF')
    focus_sf = oss.LDE.GetSurfaceAt(46)
    focus_sf.Thickness = focus[1]

    for confs in range(configs - 1):

        print('Conf no. = ', confs)
        conf = confs + 1
        oss.MCE.SetCurrentConfiguration(conf)
        spec = echelle_orders.init_order_N(orders[n], Nwaves)
        waves = spec['wave'].values
        waves = waves[:-1]
        waves = np.sort(waves)
        kwave = 0

        for wave in waves:
            # print(wave)
            nwave = 1
            system_data.Wavelengths.GetWavelength(1).Wavelength = wave
            raytrace_result = zp.analyses.raysandspots.SingleRayTrace(
                hy=hy, py=py, wavelength=1, global_coordinates=False, field=0
            ).run(oss)

            rays = raytrace_result.data.real_ray_trace_data
            # print(rays.keys())
            # print(rays["Angle in"].values[-1])

            x_im = rays["X-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + x_offset
            y_im = rays["Y-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + y_offset

            cx.append(rays["X-coordinate"].values[-1])
            cy.append(rays["Y-coordinate"].values[-1])
            # print(x_im, y_im)

            # Set PSF settings
            img_delta = 1  # um/pixel
            psf = HuygensPSF()
            psf.settings.image_sampling = "256x256"
            psf.settings.pupil_sampling = "256x256"
            psf.settings.image_delta = img_delta  # width of sampling pixels in um
            psf.settings.wavelength = nwave
            psf.settings.field = 1
            psfres = psf.run(oss)
            z = psfres.data  # PSF data
            if z is not None:
                # We load binary mask, 64x64, with 1um per pix
                mask = binary_mask.do_circle_mask_per_wave_256(wave)
                # fig, axs = plt.subplots(1, 4, figsize=[12, 4])
                # plot_mask(mask, axs[0])
                zz = fftconvolve(mask, z, mode="same")
                # plot_psf(z, axs[1])
                # plot_img(zz, axs[2])

                # So far so good. PSF 64x64 1um per pixel
                # We crop to have 60x60 array
                cropix = 3
                zz = zz[cropix:-cropix, cropix:-cropix]

                Nx, Ny = zz.shape
                scale = int(Nx / pixsize)
                zz_det = zz.reshape(scale, pixsize, scale, pixsize).sum(axis=(1, 3))
                # plot_img_at_det(zz_det, axs[3])
                # wavetoplot = np.round(wave, 4)
                # plt.suptitle(r"$\lambda$ = " + str(wavetoplot) + "um")
                # plt.savefig(r"output/subplots/256/psf_wno_" + str(wavetoplot) + ".jpg", dpi=100)
                # plt.show()
                # plt.clf()
                # plt.close()
                kwave += 1

                ph, pw = zz_det.shape
                half_h, half_w = ph // 2, pw // 2

                x_im_int, y_im_int = int(round(x_im)), int(round(y_im))
                y_start = y_im_int - half_h
                y_end = y_start + ph
                x_start = x_im_int - half_w
                x_end = x_start + pw

                # Safety: clip to detector boundaries
                ys0 = max(y_start, 0)
                ys1 = min(y_end, detector.shape[0])
                xs0 = max(x_start, 0)
                xs1 = min(x_end, detector.shape[1])

                # Overlapping region in PSF
                py0 = ys0 - y_start
                py1 = py0 + (ys1 - ys0)
                px0 = xs0 - x_start
                px1 = px0 + (xs1 - xs0)
                # Place the PSF into the detector (additive, in case multiple PSFs go in)
                if (y_start >= 0 and x_start >= 0 and
                        y_end <= detector.shape[0] and
                        x_end <= detector.shape[1]):
                    detector[y_start:y_end, x_start:x_end] += zz_det
                    orderout.append(orders[n])
                    xout.append(x_im_int)
                    yout.append(y_im_int)
                    waveout.append(wave)

                    # detector[ys0:ys1, xs0:xs1] += zz_det[py0:py1, px0:px1]

        n += 1
    #detector /= detector.max()

    outpd = pd.DataFrame()
    outpd['order'] = orderout
    outpd['wave'] = waveout
    outpd['X'] = xout
    outpd['Y'] = yout
    outdir = 'output/focus/'
    outpd.to_csv(outdir + imgname + '_' + str(focus[0]) + '.csv', index=False, header=True)

    # Save to FITS
    hdu = fits.PrimaryHDU(detector.astype(np.float32))
    hdul = fits.HDUList([hdu])
    hdul.writeto(outdir + imgname + "_" + str(focus[0]) + ".fits", overwrite=True)
    imgname = outdir + imgname
    sims_analysis.build_features_database_focus(imgname, focus)
    oss.close()
    zos.disconnect()
    #plt.figure(figsize=(6, 6))
    #plt.imshow(detector, origin="lower", cmap="inferno")
    #plt.xlabel("Detector X [pixels]")
    #plt.ylabel("Detector Y [pixels]")
    #plt.title("PSFs on 2048×2048 Detector")
    #plt.colorbar(label="Intensity")
    #plt.show()


def run_model_256_focus_thermal(imgname, focus, t):
    print('iLocater simulation started.')
    # Connect OpticStudio
    zos = zp.ZOS()
    oss = zos.connect(mode="standalone")  # optionally: instance_number=0,1,...
    filename = r"C:\Users\tala.1\Documents\iLocater\Simulations\pyzmx\iLocater_geo.zmx"  # <-- change this to your file
    print("File time creation: ", os.path.getmtime(filename))
    oss.load(filename, saveifneeded=False)
    print("Currently open file:", oss.SystemFile)  # path of the open lens file

    # Last surface in sequential LDE
    system_data = oss.SystemData
    configs = oss.MCE.NumberOfConfigurations
    #configs = 2
    Nwaves = 25

    # Field data
    hx, hy = 0., 0.
    px, py = 0., 0.

    # Detector definition
    pixsize = 10  # um
    det_npix = 4096
    detector = np.zeros((det_npix, det_npix))
    fno_coll = 4.5
    fno_cam = 16.2
    Mag_factor = fno_cam / fno_coll
    fibsize = 5.8
    fibsize_ccd = fibsize * Mag_factor
    nom_samp = fibsize_ccd / pixsize
    print("Nominal sampling for 5.8um fiber size = ", nom_samp, ' pix')
    # psf_pixel_scale = 0.015
    y_offset = 0  # offset in pixels
    x_offset = 0
    omin = 114
    omax = 152

    xout, yout = [], []
    zout, orderout, waveout = [], [], []
    cx, cy = [], []
    orders = np.arange(omin, omax + 1)
    n = 0
    print('Gettting centroids and PSF')

    for confs in range(configs - 1):
        print('Conf no. = ', confs, ', focus = ', focus[1], 'mm , temp = ', t, ' C')
        conf = confs + 1
        oss.MCE.SetCurrentConfiguration(conf)
        system_data.Environment.Temperature = t

        spec = echelle_orders.init_order_N(orders[n], Nwaves)
        waves = spec['wave'].values
        waves = waves[:-1]
        waves = np.sort(waves)
        kwave = 0

        # Set mechanical temperature adjustments
        stop = oss.LDE.GetSurfaceAt(2)
        #print(stop.Thickness)
        stop.Thickness = linear_expansion_invar(t, stop.Thickness)
        #print(stop.Thickness)

        # M1: sf 4 and 5
        m1_int = oss.LDE.GetSurfaceAt(4)
        m1_int.Radius = linear_expansion_silicon(t, m1_int.Radius)
        m1_out = oss.LDE.GetSurfaceAt(5)
        m1_out.Radius = linear_expansion_silicon(t, m1_out.Radius)
        m1_out.Thickness = linear_expansion_invar(t, m1_out.Thickness)

        # M2: sf 6 and 7
        m2_int = oss.LDE.GetSurfaceAt(6)
        m2_int.Radius = linear_expansion_silicon(t, m2_int.Radius)
        m2_out = oss.LDE.GetSurfaceAt(7)
        m2_out.Radius = linear_expansion_silicon(t, m2_out.Radius)
        m2_out.Thickness = linear_expansion_invar(t, m2_out.Thickness)

        # M3: sf 8 and 9
        m3_int = oss.LDE.GetSurfaceAt(8)
        m3_int.Radius = linear_expansion_silicon(t, m3_int.Radius)
        m3_out = oss.LDE.GetSurfaceAt(9)
        m3_out.Radius = linear_expansion_silicon(t, m3_out.Radius)
        m3_out.Thickness = linear_expansion_invar(t, m3_out.Thickness)

        # Thickness to next surface
        tofold = oss.LDE.GetSurfaceAt(11)
        tofold.Thickness = linear_expansion_invar(t, tofold.Thickness)

        toECH = oss.LDE.GetSurfaceAt(15)
        toECH.Thickness = linear_expansion_invar(t, toECH.Thickness)

        toX = oss.LDE.GetSurfaceAt(21)
        toX.Thickness = linear_expansion_invar(t, toX.Thickness)

        tofold2_A = oss.LDE.GetSurfaceAt(31)
        tofold2_B = oss.LDE.GetSurfaceAt(32)
        tofold2_A.Thickness = linear_expansion_invar(t, tofold2_A.Thickness)
        tofold2_B.Thickness = linear_expansion_invar(t, tofold2_B.Thickness)

        # Mirror camera
        # M4: sf 35 and 36
        m4_in = oss.LDE.GetSurfaceAt(35)
        m4_in.Radius = linear_expansion_silicon(t, m4_in.Radius)
        m4_out = oss.LDE.GetSurfaceAt(36)
        m4_out.Radius = linear_expansion_silicon(t, m4_out.Radius)
        m4_out.Thickness = linear_expansion_invar(t, m4_out.Thickness)

        # M5: 37 and 38
        m5_in = oss.LDE.GetSurfaceAt(37)
        m5_in.Radius = linear_expansion_silicon(t, m5_in.Radius)
        m5_out = oss.LDE.GetSurfaceAt(38)
        m5_out.Radius = linear_expansion_silicon(t, m5_out.Radius)
        m5_out.Thickness = linear_expansion_invar(t, m5_out.Thickness)

        # M6: 39 and 40
        m6_in = oss.LDE.GetSurfaceAt(39)
        m6_in.Radius = linear_expansion_silicon(t, m6_in.Radius)
        m6_out = oss.LDE.GetSurfaceAt(40)
        m6_out.Radius = linear_expansion_silicon(t, m6_out.Radius)

        # adjust thicknesses to detector
        todet = oss.LDE.GetSurfaceAt(42)
        todet.Thickness = linear_expansion_invar(t, todet.Thickness)
        todet1 = oss.LDE.GetSurfaceAt(43)
        todet1.Thickness = linear_expansion_invar(t, todet1.Thickness)
        todet2 = oss.LDE.GetSurfaceAt(44)
        todet2.Thickness = linear_expansion_silicon(t, todet2.Thickness)
        todet3 = oss.LDE.GetSurfaceAt(45)
        todet3.Thickness = linear_expansion_invar(t, todet3.Thickness)

        focus_sf = oss.LDE.GetSurfaceAt(46)
        focus_sf.Thickness = focus[1]

        for wave in waves:
            # print(wave)
            nwave = 1
            system_data.Wavelengths.GetWavelength(1).Wavelength = wave
            raytrace_result = zp.analyses.raysandspots.SingleRayTrace(
                hy=hy, py=py, wavelength=1, global_coordinates=False, field=0
            ).run(oss)

            rays = raytrace_result.data.real_ray_trace_data
            # print(rays.keys())
            # print(rays["Angle in"].values[-1])

            x_im = rays["X-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + x_offset
            y_im = rays["Y-coordinate"].values[-1] / (pixsize * 1e-3) + det_npix / 2 + y_offset

            cx.append(rays["X-coordinate"].values[-1])
            cy.append(rays["Y-coordinate"].values[-1])
            # print(x_im, y_im)

            # Set PSF settings
            img_delta = 1  # um/pixel
            psf = HuygensPSF()
            psf.settings.image_sampling = "256x256"
            psf.settings.pupil_sampling = "256x256"
            psf.settings.image_delta = img_delta  # width of sampling pixels in um
            psf.settings.wavelength = nwave
            psf.settings.field = 1
            psfres = psf.run(oss)
            z = psfres.data  # PSF data
            if z is not None:
                # We load binary mask, 64x64, with 1um per pix
                mask = binary_mask.do_circle_mask_per_wave_256(wave)
                # fig, axs = plt.subplots(1, 4, figsize=[12, 4])
                # plot_mask(mask, axs[0])
                zz = fftconvolve(mask, z, mode="same")
                # plot_psf(z, axs[1])
                # plot_img(zz, axs[2])

                # So far so good. PSF 64x64 1um per pixel
                # We crop to have 60x60 array
                cropix = 3
                zz = zz[cropix:-cropix, cropix:-cropix]

                Nx, Ny = zz.shape
                scale = int(Nx / pixsize)
                zz_det = zz.reshape(scale, pixsize, scale, pixsize).sum(axis=(1, 3))
                # plot_img_at_det(zz_det, axs[3])
                # wavetoplot = np.round(wave, 4)
                # plt.suptitle(r"$\lambda$ = " + str(wavetoplot) + "um")
                # plt.savefig(r"output/subplots/256/psf_wno_" + str(wavetoplot) + ".jpg", dpi=100)
                # plt.show()
                # plt.clf()
                # plt.close()
                kwave += 1

                ph, pw = zz_det.shape
                half_h, half_w = ph // 2, pw // 2

                x_im_int, y_im_int = int(round(x_im)), int(round(y_im))
                y_start = y_im_int - half_h
                y_end = y_start + ph
                x_start = x_im_int - half_w
                x_end = x_start + pw

                # Safety: clip to detector boundaries
                ys0 = max(y_start, 0)
                ys1 = min(y_end, detector.shape[0])
                xs0 = max(x_start, 0)
                xs1 = min(x_end, detector.shape[1])

                # Overlapping region in PSF
                py0 = ys0 - y_start
                py1 = py0 + (ys1 - ys0)
                px0 = xs0 - x_start
                px1 = px0 + (xs1 - xs0)
                # Place the PSF into the detector (additive, in case multiple PSFs go in)
                if (y_start >= 0 and x_start >= 0 and
                        y_end <= detector.shape[0] and
                        x_end <= detector.shape[1]):
                    detector[y_start:y_end, x_start:x_end] += zz_det
                    orderout.append(orders[n])
                    xout.append(x_im_int)
                    yout.append(y_im_int)
                    waveout.append(wave)

                    # detector[ys0:ys1, xs0:xs1] += zz_det[py0:py1, px0:px1]

        n += 1
    #detector /= detector.max()

    outpd = pd.DataFrame()
    outpd['order'] = orderout
    outpd['wave'] = waveout
    outpd['X'] = xout
    outpd['Y'] = yout
    outdir = 'output/' + str(int(t)) + '/'
    outpd.to_csv(outdir + imgname + '_' + str(focus[0]) + '.csv', index=False, header=True)

    # Save to FITS
    hdu = fits.PrimaryHDU(detector.astype(np.float32))
    hdul = fits.HDUList([hdu])
    hdul.writeto(outdir + imgname + "_" + str(focus[0]) + ".fits", overwrite=True)
    imgname = outdir + imgname
    sims_analysis.build_features_database_focus(imgname, focus)
    oss.close()
    zos.disconnect()
    #plt.figure(figsize=(6, 6))
    #plt.imshow(detector, origin="lower", cmap="inferno")
    #plt.xlabel("Detector X [pixels]")
    #plt.ylabel("Detector Y [pixels]")
    #plt.title("PSFs on 2048×2048 Detector")
    #plt.colorbar(label="Intensity")
    #plt.show()


def plot_single_solution(imgname, t, focus):
    #focal_position = 0.513
    #t = -193

    data = pd.read_csv("output/focal_positions/" + str(focus) + "/" + str(int(t)) + "/" + str(imgname) + "_data.csv", sep=',')
    plt.plot(data['Y'], data['samp'], 'ko')
    #plt.hist(data['samp'], bins=10)
    print(np.mean(data['samp']))
    plt.show()


def run_focus_sims():
    imgname = "iloc_focus"

    # t = -193
    focus = 0.513
    # delta = 0.4
    focii = [[0, focus - 1.2],
             [1, focus - 0.8],
             [2, focus - 0.4],
             [3, focus],
             [4, focus + 0.4],
             [5, focus + 0.8],
             [6, focus + 1.2],
             ]

    for f in focii:
        print(f)
        run_model_256_focus(imgname, f)


def run_focus_thermal_sims():
    imgname = "iloc_focus"

    # t = -193
    focus = 0.513
    # delta = 0.4
    temps = [-183., -178., -173., -168., -163.]
    focii = [[0, focus - 1.2],
             [1, focus - 0.8],
             [2, focus - 0.4],
             [3, focus],
             [4, focus + 0.4],
             [5, focus + 0.8],
             [6, focus + 1.2],
             ]

    basedir = "output/"
    for t in temps:
        tempdir = basedir + str(int(t)) + "/"
        if not os.path.exists(tempdir):
            os.mkdir(tempdir)

        for f in focii:
            print(f, t)
            run_model_256_focus_thermal(imgname, f, t)


if __name__ == '__main__':
    # run_ilocated_psf_centroid()
    # run_ilocated_slit_model()
    # run_ilocated_model_per_order()

    run_focus_thermal_sims()
    #focus = 0.513
    #temps = [-193., -188., -183., -178., -173., -168., -163.]
    #for t in temps:
    #    print('TEMPERATURE = ', t)
    #    run_model_256_focus_thermal(imgname, t)
        #plot_single_solution(imgname, t, focus)
    #run_model_256_focus_thermal(imgname)
    #for f in opt_axis:
    #temps = np.arange(80, 120, 1)
    #linear_expansion_invar(temps[0], 1)
    #linear_expansion_silicon(temps[0], 1)

    #    sims_analysis.build_features_database(imgname, f, temps[0])
    # data, results, sources = sims_analysis.process_fits(imgname, NN=25, fwhm=3.0, threshold=5.0)
    # sims_analysis.plot_full_frame(data, sources)
    # sims_analysis.plot_gaussian_profiles(results, sources, nshow=3)

