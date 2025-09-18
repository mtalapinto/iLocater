import os.path
import os
import numpy as np
import colorsys
import pandas as pd
from PIL.JpegImagePlugin import samplings
from astropy.io import fits
from photutils.detection import DAOStarFinder
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from astropy.io import fits
from photutils.detection import DAOStarFinder
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # needed for 3D plots
from scipy.spatial import cKDTree
import warnings
warnings.simplefilter(action='ignore', category=UserWarning)

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np


def random_high_contrast_colors(n, seed=None):
    """
    Generate n high-contrast random colors (hex format).

    Colors are sampled in HSV space with:
    - high saturation (0.6–1.0)
    - high value/brightness (0.7–1.0)

    Parameters
    ----------
    n : int
        Number of colors.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    list of str
        Hex color codes.
    """
    rng = np.random.default_rng(seed)
    hues = rng.random(n)  # pick n random hues
    colors = []
    for h in hues:
        s = rng.uniform(0.6, 1.0)  # keep colors saturated
        v = rng.uniform(0.7, 1.0)  # keep colors bright
        rgb = colorsys.hsv_to_rgb(h, s, v)
        colors.append(mcolors.to_hex(rgb))
    return colors


def random_colors(n, seed=None):
    """
    Generate n random colors in hex format.

    Parameters
    ----------
    n : int
        Number of colors.
    seed : int or None
        Random seed for reproducibility (default None).

    Returns
    -------
    list of str
        Hex color codes.
    """
    rng = np.random.default_rng(seed)
    colors = rng.random((n, 3))  # RGB values in [0,1]
    return [mcolors.to_hex(c) for c in colors]


def get_colors(n, cmap_name="tab20"):
    """
    Return a list of n distinct colors from a given matplotlib colormap.

    Parameters
    ----------
    n : int
        Number of colors.
    cmap_name : str
        Name of matplotlib colormap (default 'tab20').

    Returns
    -------
    list of RGB tuples
    """
    cmap = cm.get_cmap(cmap_name, n)  # sample n colors
    return [cmap(i) for i in range(n)]


def quadratic_inverse(a, b, c, y0):
    """
    Solve ax^2 + bx + c = y0 for x.

    Parameters:
        a, b, c : float
            Quadratic coefficients
        y0 : float
            Target y value

    Returns:
        list of real solutions for x (can be empty, 1, or 2 values)
    """
    # coefficients of quadratic in x
    A = a
    B = b
    C = c - y0

    # discriminant
    D = B ** 2 - 4 * A * C

    if D < 0:
        return []  # no real solution
    elif D == 0:
        return [-B / (2 * A)]  # one solution
    else:
        sqrtD = np.sqrt(D)
        x1 = (-B + sqrtD) / (2 * A)
        x2 = (-B - sqrtD) / (2 * A)
        return [x1, x2]


def gaussian_2d(coords, amplitude, xo, yo, sigma_x, sigma_y, theta, offset):
    x, y = coords
    xo, yo = float(xo), float(yo)
    a = (np.cos(theta)**2)/(2*sigma_x**2) + (np.sin(theta)**2)/(2*sigma_y**2)
    b = -(np.sin(2*theta))/(4*sigma_x**2) + (np.sin(2*theta))/(4*sigma_y**2)
    c = (np.sin(theta)**2)/(2*sigma_x**2) + (np.cos(theta)**2)/(2*sigma_y**2)
    g = offset + amplitude*np.exp(-(a*((x-xo)**2) + 2*b*(x-xo)*(y-yo) + c*((y-yo)**2)))
    return g.ravel()


def process_fits(filename, NN=26, fwhm=3.0, threshold=5.0):
    # Load FITS image
    data = fits.getdata(filename)

    # Detect sources
    daofind = DAOStarFinder(fwhm=fwhm, threshold=threshold*np.std(data))
    sources = daofind(data - np.median(data))

    results = []
    ny, nx = data.shape

    for src in sources:
        x, y = src['xcentroid'], src['ycentroid']

        # Define sub-image boundaries
        x0 = int(x - NN//2)
        x1 = int(x + NN//2)
        y0 = int(y - NN//2)
        y1 = int(y + NN//2)

        if x0 < 0 or y0 < 0 or x1 >= nx or y1 >= ny:
            continue

        sub_image = data[y0:y1, x0:x1]

        # Coordinate grid
        X, Y = np.meshgrid(np.arange(sub_image.shape[1]), np.arange(sub_image.shape[0]))

        # Initial guess
        initial_guess = (sub_image.max(), NN//2, NN//2, 2.5, 2.5, 0, np.median(sub_image))

        try:
            popt, pcov = curve_fit(
                gaussian_2d, (X, Y), sub_image.ravel(), p0=initial_guess)

            results.append({
                'x_peak': x,
                'y_peak': y,
                'fit_params': popt,
                'sub_image': sub_image
            })

        except RuntimeError:
            continue

    return data, results, sources


def plot_full_frame(data, sources):
    plt.figure(figsize=(8, 8))
    plt.imshow(data, origin="lower", cmap="inferno", vmin=np.percentile(data,5), vmax=np.percentile(data,99))
    plt.scatter(sources['xcentroid'], sources['ycentroid'], s=40, edgecolor="cyan", facecolor="none")
    plt.title("Full Frame with Detected Centroids")
    plt.xlabel("X [pix]")
    plt.ylabel("Y [pix]")
    plt.show()


def plot_gaussian_fits(results, nshow=3):
    """Show data vs fit as 3D surface plots"""
    nshow = min(nshow, len(results))

    for i, res in enumerate(results[:nshow]):
        sub_image = res['sub_image']
        popt = res['fit_params']

        X, Y = np.meshgrid(np.arange(sub_image.shape[1]), np.arange(sub_image.shape[0]))
        fit_img = gaussian_2d((X, Y), *popt).reshape(sub_image.shape)

        fig = plt.figure(figsize=(10, 4))

        # Data surface
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        ax1.plot_surface(X, Y, sub_image, cmap="inferno", edgecolor="none")
        ax1.set_title(f"Data (Peak {i+1})")

        # Fit surface
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        ax2.plot_surface(X, Y, fit_img, cmap="inferno", edgecolor="none")
        ax2.set_title("Gaussian Fit")

        plt.tight_layout()
        plt.show()


def plot_gaussian_profiles(results, sources=None, nshow=3):
    """
    Plot X and Y profiles of fitted Gaussians with high-resolution (200 pts),
    including FWHM values.

    Parameters
    ----------
    results : list
        Output from process_fits() containing sub_images and fit parameters.
    sources : QTable, optional
        Original DAOStarFinder sources (not required).
    nshow : int
        Number of sources to display.
    """
    if not isinstance(nshow, int):
        raise TypeError("nshow must be an integer.")

    nshow = min(nshow, len(results))

    for i, res in enumerate(results[:nshow]):
        sub_image = res['sub_image']
        popt = res['fit_params']
        amplitude, xo, yo, sigma_x, sigma_y, theta, offset = popt

        ny, nx = sub_image.shape

        # Compute FWHM values
        fwhm_x = 2.3548 * sigma_x
        fwhm_y = 2.3548 * sigma_y

        # High resolution grid (200 points per axis)
        x_hr = np.linspace(0, nx - 1, 200)
        y_hr = np.linspace(0, ny - 1, 200)

        # Evaluate centroid indices on native pixel grid
        xi, yi = int(round(xo)), int(round(yo))
        if xi < 0 or xi >= nx or yi < 0 or yi >= ny:
            continue

        # 1D cuts through centroid from data
        data_x = sub_image[yi, :]  # horizontal cut
        data_y = sub_image[:, xi]  # vertical cut

        # High-resolution Gaussian model cuts
        fit_x_hr = gaussian_2d((x_hr, np.full_like(x_hr, yo)), *popt)
        fit_y_hr = gaussian_2d((np.full_like(y_hr, xo), y_hr), *popt)

        plt.clf()
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        alphaval = 0.6
        # X direction
        axes[0].plot(np.arange(nx), data_x, "k.", label="Data")
        axes[0].plot(x_hr, fit_x_hr, "r-", label="Gaussian Fit (200 pts)")
        axes[0].axvline(xi, color="blue", ls="--", alpha=alphaval)
        axes[0].set_title(f"X Profile (Peak {i + 1})\nFWHM = {fwhm_x:.2f} px")
        axes[0].set_xlabel("X [pix]")
        axes[0].set_ylabel("Intensity")
        axes[0].legend()

        # Y direction
        axes[1].plot(np.arange(ny), data_y, "k.", label="Data")
        axes[1].plot(y_hr, fit_y_hr, "r-", label="Gaussian Fit (200 pts)")
        axes[1].axvline(yi, color="blue", ls="--", alpha=alphaval)
        axes[1].set_title(f"Y Profile\nFWHM = {fwhm_y:.2f} px")
        axes[1].set_xlabel("Y [pix]")
        axes[1].set_ylabel("Intensity")
        axes[1].legend()
        plt.savefig(r"output/subplots/psf_fits/psfno_" + str(int(i)) + ".jpg")
        plt.tight_layout()
        plt.clf()
        plt.close()
        #plt.show()


def get_gaussian_profiles(results, sources=None, nshow=3):
    """
    Plot X and Y profiles of fitted Gaussians with high-resolution (200 pts),
    including FWHM values.

    Parameters
    ----------
    results : list
        Output from process_fits() containing sub_images and fit parameters.
    sources : QTable, optional
        Original DAOStarFinder sources (not required).
    nshow : int
        Number of sources to display.
    """
    if not isinstance(nshow, int):
        raise TypeError("nshow must be an integer.")

    nshow = min(nshow, len(results))

    for i, res in enumerate(results[:nshow]):
        sub_image = res['sub_image']
        popt = res['fit_params']
        amplitude, xo, yo, sigma_x, sigma_y, theta, offset = popt

        ny, nx = sub_image.shape

        # Compute FWHM values
        fwhm_x = 2.3548 * sigma_x
        fwhm_y = 2.3548 * sigma_y

        # High resolution grid (200 points per axis)
        x_hr = np.linspace(0, nx - 1, 200)
        y_hr = np.linspace(0, ny - 1, 200)

        # Evaluate centroid indices on native pixel grid
        xi, yi = int(round(xo)), int(round(yo))
        if xi < 0 or xi >= nx or yi < 0 or yi >= ny:
            continue

        # 1D cuts through centroid from data
        data_x = sub_image[yi, :]  # horizontal cut
        data_y = sub_image[:, xi]  # vertical cut

        # High-resolution Gaussian model cuts
        fit_x_hr = gaussian_2d((x_hr, np.full_like(x_hr, yo)), *popt)
        fit_y_hr = gaussian_2d((np.full_like(y_hr, xo), y_hr), *popt)


        out = pd.DataFrame()
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # X direction
        axes[0].plot(np.arange(nx), data_x, "k.", label="Data")
        axes[0].plot(x_hr, fit_x_hr, "r-", label="Gaussian Fit (200 pts)")
        axes[0].axvline(xi, color="blue", ls="--", alpha=alphaval)
        axes[0].set_title(f"X Profile (Peak {i + 1})\nFWHM = {fwhm_x:.2f} px")
        axes[0].set_xlabel("X [pix]")
        axes[0].set_ylabel("Intensity")
        axes[0].legend()

        alphaval = 0.4
        # Y direction
        axes[1].plot(np.arange(ny), data_y, "k.", label="Data")
        axes[1].plot(y_hr, fit_y_hr, "r-", label="Gaussian Fit (200 pts)")
        axes[1].axvline(yi, color="blue", ls="--", alpha=alphaval)
        axes[1].set_title(f"Y Profile\nFWHM = {fwhm_y:.2f} px")
        axes[1].set_xlabel("Y [pix]")
        axes[1].set_ylabel("Intensity")
        axes[1].legend()

        plt.tight_layout()
        plt.show()


def create_summary_table(results):
    """
    Create a summary table of Gaussian fit parameters and FWHM for all peaks.

    Parameters
    ----------
    results : list
        Output from process_fits() containing sub_images and fit parameters.

    Returns
    -------
    df : pandas.DataFrame
        Table with centroid, sigma, amplitude, and FWHM values.
    """
    rows = []
    for i, res in enumerate(results):
        popt = res['fit_params']
        amplitude, xo, yo, sigma_x, sigma_y, theta, offset = popt

        fwhm_x = 2.3548 * sigma_x
        fwhm_y = 2.3548 * sigma_y

        rows.append({
            "X": res['x_peak'],
            "Y": res['y_peak'],
            #"sigma_x": sigma_x,
            #"sigma_y": sigma_y,
            "FWHM_x": fwhm_x,
            "FWHM_y": fwhm_y
        })

    df = pd.DataFrame(rows)
    return df


def merge_on_proximity(df1, df2, max_dist=1.5):
    """
    Merge df1 and df2 based on nearest (X, Y) positions.

    df1: DataFrame with ["X", "Y", "FWHM_x", "FWHM_y"]
    df2: DataFrame with ["order", "wave", "X", "Y"]
    max_dist: maximum allowed distance for matching (pixels)
    """
    # Build KDTree from df1 positions
    tree = cKDTree(df1[["X", "Y"]].values)

    # Query nearest df1 match for each df2 row
    distances, indices = tree.query(df2[["X", "Y"]].values)

    # Keep only matches within tolerance
    mask = distances <= max_dist

    # Build merged dataframe
    df_matched = pd.DataFrame({
        "order": df2.loc[mask, "order"].values,
        "wave": df2.loc[mask, "wave"].values,
        "X": df1.loc[indices[mask], "X"].values,
        "Y": df1.loc[indices[mask], "Y"].values,
        "FWHM_x": df1.loc[indices[mask], "FWHM_x"].values,
        "FWHM_y": df1.loc[indices[mask], "FWHM_y"].values,
    })

    return df_matched


def build_features_database_focus(imgname, f):
    # Process FITS
    data, results, sources = process_fits(imgname+'_'+str(int(f[0]))+'.fits', NN=25, fwhm=3.0, threshold=3.0)

    # 1. Show full frame with detected centroids
    # plot_full_frame(data, sources)
    peaks_list = create_summary_table(results)
    centroid_list = pd.read_csv(imgname+ '_' +str(int(f[0]))+ '.csv', sep=',')
    #print(peaks_list)
    #print(centroid_list)
    dfout = merge_on_proximity(peaks_list, centroid_list, max_dist=2)
    dfout["samp"] = (dfout['FWHM_y'] + dfout['FWHM_x']) / 2
    # PLOTS
    dfout.to_csv(imgname + "_data_" + str(f[0]) +".csv", index=False, header=True)


def build_features_database(imgname, focus, temp):
    # Process FITS
    outdir = 'output/focal_positions/' + str(focus) + '/' + str(int(temp)) + '/'
    fitsname = outdir + imgname + '.fits'
    data, results, sources = process_fits(fitsname, NN=25, fwhm=3.0, threshold=3.0)

    # 1. Show full frame with detected centroids
    # plot_full_frame(data, sources)
    peaks_list = create_summary_table(results)
    csvname = outdir + imgname + '.csv'
    centroid_list = pd.read_csv(csvname, sep=',')
    #print(peaks_list)
    #print(centroid_list)
    dfout = merge_on_proximity(peaks_list, centroid_list, max_dist=2)
    dfout["samp"] = (dfout['FWHM_y'] + dfout['FWHM_x']) / 2
    # PLOTS
    dataname = outdir + imgname + '_data.csv'
    dfout.to_csv(dataname, index=False, header=True)


def analysis_plots_v1():
    data = pd.read_csv('output/80K/etalon_FWHMs_cooldown9_136K.csv', sep=',')
    print(data.keys())
    data_bottom = data.loc[data[' Fiber'] == 0]
    data_top = data.loc[data[' Fiber'] == 2]
    # print(data_bottom[' FWHM_X'])
    # print(data_bottom[' FWHM_Y'])

    data_bottom['samp'] = (data_bottom[' FWHM_Y'].values + data_bottom[' FWHM_X'].values) / 2
    # data_top['samp'] = (data_top[' FWHM_Y'] + data_top[' FWHM_X']) / 2
    # print(data_bottom)
    samp_bottom = data_bottom['samp'].values

    imgnames = ['iloc_infocus',
                'iloc_defocus_400um_front',
                'iloc_defocus_800um_front',
                'iloc_defocus_1200um_front',
                'iloc_defocus_400um_back',
                'iloc_defocus_800um_back',
                'iloc_defocus_1200um_back'
                ]

    labels = ['in focus',
              '400um front',
              '800um front',
              '1200um front',
              '400um back',
              '800um back',
              '1200um back',
              ]
    axis_pos = [0., 400., 800., 1200., -400., -800., -1200.]
    samp_mean = []
    for img in imgnames:
        plt.figure(figsize=[7, 6])
        dfout = pd.read_csv(r"output/" + img + "_data.csv", sep=",")
        sc = plt.scatter(dfout['X'], dfout['Y'], c=dfout['samp'].values)
        samp_mean.append(np.median(dfout['samp'].values))
        cbar = plt.colorbar(sc)
        plt.xlabel('X [pix]')
        plt.ylabel('Y [pix]')
        plt.xlim(0, 4096)
        plt.ylim(0, 4096)
        plt.savefig('output/results/' + img + '_full_frame.png')
        plt.clf()
        plt.close()

    plt.figure(figsize=[10, 6])
    colors = get_colors(10)
    i = 0

    for imgname in imgnames:
        alphaval = 0.5
        dfout = pd.read_csv(r"output/" + imgname + "_data.csv", sep=",")
        plt.scatter(dfout['Y'], dfout['samp'], c=colors[i], alpha=alphaval, label=labels[i])

        i += 1

    plt.xlabel('Echelle dispersion direction (pix)')
    plt.ylabel('FWHM (pix)')
    plt.legend()
    plt.savefig(r"output/results/disp_vs_fwhm.png")
    #plt.ylim(2.5, 10)
    #plt.show()
    plt.clf()

    focurve = pd.DataFrame()
    focurve['position'] = axis_pos
    focurve['sampling'] = samp_mean

    focurve = focurve.sort_values(by=['position'])
    #print(axis_pos)
    # print(samp_mean)
    # Quadratic fit (degree=2)
    coeffs = np.polyfit(focurve['position'], focurve['sampling'], 2)
    a, b, c = coeffs
    p = np.poly1d(coeffs)
    # Smooth curve for plotting
    x_fit = np.linspace(focurve['position'].values.min(), focurve['position'].values.max(), 200)
    y_fit = p(x_fit)
    # Plot
    defocus = quadratic_inverse(a,b,c, np.mean(samp_bottom))
    #print(defocus)
    plt.plot(defocus[0], np.mean(samp_bottom), 'k*', markersize=12, label='iLocater current position')
    plt.plot(defocus[1], np.mean(samp_bottom), 'k*', markersize=12)
    plt.scatter(focurve['position'].values, focurve['sampling'].values, color="red", label="Data")
    plt.plot(x_fit, y_fit, color="blue", label="Quadratic fit")
    print(defocus)
    xnrange = [defocus[0], defocus[0]]
    ynrage = [2, 5]
    plt.plot(xnrange, ynrage, 'k--', linewidth=3)
    xnrange = [defocus[1], defocus[1]]
    plt.plot(xnrange, ynrage, 'k--', linewidth=3)

    plt.xlabel('Position along the optical axis [um]')
    plt.ylabel('Mean spectral sampling [pix]')
    equation = f"y = {a:.5f}x² + {b:.4f}x + {c:.4f}"
    plt.title('iLocater detector focus position curve')
    plt.legend()
    plt.savefig('output/results/focal_position.png')
    #plt.show()
    plt.clf()


    x = data_bottom[' X'].values
    y = data_bottom[' Y'].values

    imgnames = ['iloc_infocus',
                'iloc_defocus_400um_front',
                'iloc_defocus_800um_front',
                'iloc_defocus_1200um_front',
                'iloc_defocus_400um_back',
                'iloc_defocus_800um_back',
                'iloc_defocus_1200um_back'
                ]

    labels = ['in focus',
              '400um front',
              '800um front',
              '1200um front',
              '400um back',
              '800um back',
              '1200um back',
              ]


    plt.figure(figsize=[10, 6])
    colors = random_colors(10)
    colors = ['green', 'orange', 'red', 'brown', 'cornflowerblue', 'blue', 'purple']
    i = 0
    xrange = np.arange(0, 4096, 1)
    yrange = np.full(len(xrange), np.mean(samp_bottom))
    plt.plot(x, samp_bottom, 'k+', alpha=0.5, zorder=0)
    plt.plot(xrange, yrange, 'k--', zorder=40, linewidth=4,
             label = 'Bottom fiber, mean = ' + str(np.round(np.mean(samp_bottom), 2)) + 'pix')
    for imgname in imgnames:
        alphaval = 0.1
        dfout = pd.read_csv(r"output/" + imgname + "_data.csv", sep=",")
        plt.scatter(dfout['Y'], dfout['samp'], c=colors[i], alpha=alphaval,
                    #label=labels[i],
                    zorder=i+10)
        yrange = np.full(len(xrange), np.mean(dfout['samp']))
        plt.plot(xrange, yrange, '--',c=colors[i], zorder=40, linewidth=4,
                 markeredgecolor='black', markeredgewidth=3,
                 label=labels[i] + ', mean = ' + str(np.round(np.mean(dfout['samp'].values), 2)) + 'pix',
                 )
        i += 1


    plt.xlabel('Echelle dispersion direction (pix)')
    plt.ylabel('FWHM (pix)')
    plt.legend()
    plt.ylim(2, 6.2)
    plt.xlim(0, 4096)
    plt.savefig(r"output/results/disp_vs_fwhm_data.png")
    # plt.ylim(2.5, 10)
    #plt.show()
    plt.clf()


def plot_single_solution(imgname, t, focus):
    #focal_position = 0.513
    #t = -193

    #data = pd.read_csv("output/focus/" + str(focus) + "/" + str(int(t)) + "/" + str(imgname) + "_data.csv", sep=',')
    data = pd.read_csv("output/focus/" + str(imgname) + "_data.csv", sep=',')
    plt.plot(data['Y'], data['samp'], 'ko')
    #plt.hist(data['samp'], bins=10)
    print(np.mean(data['samp']))
    plt.show()


def plot_focus():
    focus = 0.513
    focii = [[0, focus - 1.2],
             [1, focus - 0.8],
             [2, focus - 0.4],
             [3, focus],
             [4, focus + 0.4],
             [5, focus + 0.8],
             [6, focus + 1.2],
             ]
    imgname = 'iloc_focus_data_'
    basedir = 'output/focus/'

    for f in focii:
        data = pd.read_csv(basedir + imgname + str(int(f[0])) + '.csv', sep=',')
        plt.plot(data['wave'], data['samp'], 'o', label='Focus no = ' + str(f[0]))

    plt.legend()
    plt.show()


def plot_test():
    data = pd.read_csv("output/-193/iloc_focus_data_3.csv",
                       sep=',')
    plt.plot(data['wave'], data['samp'], 'ko')
    # plt.hist(data['samp'], bins=10)
    print(np.mean(data['samp']))
    plt.show()


def plot_all():
    temps = [-193, -188, -183, -178, -173]
    focus = 0.513
    focii = [  # [0, focus - 1.2],
        [1, focus - 0.8],
        [2, focus - 0.4],
        [3, focus],
        [4, focus + 0.4],
        [5, focus + 0.8],
        [6, focus + 1.2],
    ]
    basedir = 'output/'
    outdir = 'output/plots/'
    i = 0
    for t in temps:

        if not os.path.exists(outdir + str(int(t))):
            os.mkdir(outdir + str(int(t)))

        for f in focii:
            data = pd.read_csv(basedir + str(int(t)) + '/' + 'iloc_focus_data_' + str(f[0]) + '.csv', sep=',')
            # print(data)
            plt.figure(figsize=[8, 6])
            sc = plt.scatter(data['X'], data['Y'], c=data['samp'].values)

            plt.colorbar(sc)
            plt.xlabel('X [pix]')
            plt.ylabel('Y [pix]')
            plt.xlim(0, 4096)
            plt.ylim(0, 4096)
            plt.savefig(outdir + str(int(t)) + '/iloc_focus_data_' + str(f[0]) + '.jpg', dpi=300)
            plt.clf()
            plt.close()

        i += 1



def focus_parabolas():
    temps = [-193, -188, -183, -178, -173]  #\, -168]
    focus = 0.513
    focii = [#[0, focus - 1.2],
             [1, focus - 0.8],
             [2, focus - 0.4],
             [3, focus],
             [4, focus + 0.4],
             [5, focus + 0.8],
             [6, focus + 1.2],
             ]
    basedir = 'output/'
    pcolors = ['red', 'orange', 'green', 'blue', 'purple']
    lcolors = ['darkred', 'gold', 'darkolivegreen', 'darkblue', 'magenta']
    i = 0
    plt.figure(figsize=[6, 4])
    for t in temps:
        position, samps = [], []
        for f in focii:
            data = pd.read_csv(basedir + str(int(t)) + '/' + 'iloc_focus_data_' + str(f[0]) + '.csv', sep=',')
            # print(data)
            position.append(f[1])
            samps.append(np.mean(data['samp'].values))

        arr = pd.DataFrame()
        arr['axis'] = position
        arr['samp'] = samps

        coeffs = np.polyfit(arr['axis'], arr['samp'], 2)
        a, b, c = coeffs
        p = np.poly1d(coeffs)
        # Smooth curve for plotting
        x_fit = np.linspace(arr['axis'].values.min(), arr['axis'].values.max(), 200)
        y_fit = p(x_fit)


        plt.plot(arr['axis'] - 0.513, arr['samp'], 'o', c=pcolors[i], label='T = ' + str(t+273) + 'K')
        plt.plot(x_fit - 0.513, y_fit, '-', c=lcolors[i])
        i += 1

    plt.xlabel('Optical axis position (mm)')
    plt.ylabel('Mean FWHM of lines (pix)')
    plt.legend()
    plt.savefig('output/focus_vs_temps.png', dpi=300)
    #plt.show()
    plt.clf()
    plt.close()


if __name__ == "__main__":
    # Process FITS
    #data, results, sources = process_fits("output\iloc_model_infocus.fits", NN=25, fwhm=3.0, threshold=5.0)

    # 1. Show full frame with detected centroids
    #plot_full_frame(data, sources)
    #peaks_list = create_summary_table(results)
    #centroid_list = pd.read_csv('output/iloc_model_infocus.csv', sep=',')
    #print(peaks_list)
    #print(centroid_list)
    #imgname = "iloc_defocus_800um_front"

    #build_features_database(imgname)
    imgname = 'iloc_model_test'
    testdir = 'output/test/'
    #plot_test()
    plot_all()
    #focus_parabolas()
    #plot_single_solution(imgname, -193, 0.513)
    #build_features_database_test(testdir+imgname)
    # 2. Show Gaussian fits for the first few peaks
    #data, results, sources = process_fits(imgname, NN=25, fwhm=3.0, threshold=3.0)
    #plot_gaussian_profiles(results, sources, nshow=len(sources))
    # print(len(sources))
    #print(sources.keys())
    #print(results)
    #plot_gaussian_profiles(results, sources, nshow=3)