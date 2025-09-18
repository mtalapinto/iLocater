import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve

def ccd_imsize(wave):
    fibsize = effective_core_size(wave)  # um
    fno_coll = 4.5
    fno_cam = 16.2
    Mag_factor = fno_cam / fno_coll
    imsize = Mag_factor * fibsize
    return imsize


def effective_core_size(wave):
    a = 5.8 / 2
    NA = 0.14
    V = 2 * np.pi * a * NA / wave
    w = a * (0.65 + 1.619 / (V ** (3/2)) + 2.879 / (V ** (6)))
    mfd = 2 * w

    return mfd


def do_circle_mask_example():
    # --- Binary circular mask ---
    def circular_mask(image_size, diameter):
        y, x = np.ogrid[:image_size, :image_size]
        center = (image_size // 2, image_size // 2)
        radius = diameter / 2.0
        mask = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2
        return mask.astype(np.float32)

    # --- 2D Gaussian PSF ---
    def gaussian_2d(size, sigma):
        ax = np.linspace(-(size // 2), size // 2, size)
        xx, yy = np.meshgrid(ax, ax)
        g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        g /= g.sum()  # normalize so total energy = 1
        return g

    # --- Convolution (simulate image formation) ---
    image_size = 100
    diameter = 80
    sigma = 5.0

    mask = circular_mask(image_size, diameter)
    psf = gaussian_2d(image_size, sigma)

    # Convolve object with PSF
    simulated_image = fftconvolve(mask, psf, mode='same')

    # --- Display results ---
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    axs[0].imshow(mask, cmap='gray')
    axs[0].set_title("Binary Mask")
    axs[0].axis('off')

    axs[1].imshow(psf / psf.max(), cmap='inferno')
    axs[1].set_title("2D Gaussian PSF")
    axs[1].axis('off')

    axs[2].imshow(simulated_image, cmap='inferno')
    axs[2].set_title("Simulated Image (Mask ⊗ PSF)")
    axs[2].axis('off')

    plt.tight_layout()
    plt.show()


def do_circle_mask():
    # --- Binary circular mask ---
    def circular_mask(image_size, diameter):
        y, x = np.ogrid[:image_size, :image_size]
        center = (image_size // 2, image_size // 2)
        radius = diameter / 2.0
        mask = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2
        return mask.astype(np.float32)

    # --- 2D Gaussian PSF ---
    def gaussian_2d(size, sigma):
        ax = np.linspace(-(size // 2), size // 2, size)
        xx, yy = np.meshgrid(ax, ax)
        g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        g /= g.sum()  # normalize so total energy = 1
        return g

    # --- Convolution (simulate image formation) ---
    image_size = 64
    diameter = 64

    mask = circular_mask(image_size, diameter)
    #plt.imshow(mask, cmap='gray')
    #plt.tight_layout()
    #plt.show()
    return mask



def do_circle_mask_per_wave(wave):
    # --- Binary circular mask ---
    def circular_mask(image_size, diameter):
        y, x = np.ogrid[:image_size, :image_size]
        center = (image_size // 2, image_size // 2)
        radius = diameter / 2.0
        mask = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2
        return mask.astype(np.float32)

    # --- 2D Gaussian PSF ---
    def gaussian_2d(size, sigma):
        ax = np.linspace(-(size // 2), size // 2, size)
        xx, yy = np.meshgrid(ax, ax)
        g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        g /= g.sum()  # normalize so total energy = 1
        return g

    # --- Convolution (simulate image formation) ---
    image_size = 64
    diameter = ccd_imsize(wave)

    mask = circular_mask(image_size, diameter)
    #plt.imshow(mask, cmap='gray')
    #plt.tight_layout()
    #plt.show()
    return mask


def do_circle_mask_per_wave_128(wave):
    # --- Binary circular mask ---
    def circular_mask(image_size, diameter):
        y, x = np.ogrid[:image_size, :image_size]
        center = (image_size // 2, image_size // 2)
        radius = diameter / 2.0
        mask = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2
        return mask.astype(np.float32)

    # --- 2D Gaussian PSF ---
    def gaussian_2d(size, sigma):
        ax = np.linspace(-(size // 2), size // 2, size)
        xx, yy = np.meshgrid(ax, ax)
        g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        g /= g.sum()  # normalize so total energy = 1
        return g

    # --- Convolution (simulate image formation) ---
    image_size = 128
    diameter = ccd_imsize(wave)

    mask = circular_mask(image_size, diameter)
    #plt.imshow(mask, cmap='gray')
    #plt.tight_layout()
    #plt.show()
    return mask


def do_circle_mask_per_wave_256(wave):
    # --- Binary circular mask ---
    def circular_mask(image_size, diameter):
        y, x = np.ogrid[:image_size, :image_size]
        center = (image_size // 2, image_size // 2)
        radius = diameter / 2.0
        mask = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2
        return mask.astype(np.float32)

    # --- 2D Gaussian PSF ---
    def gaussian_2d(size, sigma):
        ax = np.linspace(-(size // 2), size // 2, size)
        xx, yy = np.meshgrid(ax, ax)
        g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        g /= g.sum()  # normalize so total energy = 1
        return g

    # --- Convolution (simulate image formation) ---
    image_size = 256
    diameter = ccd_imsize(wave)

    mask = circular_mask(image_size, diameter)
    #plt.imshow(mask, cmap='gray')
    #plt.tight_layout()
    #plt.show()
    return mask


def do_circle_mask_fix():
    # --- Binary circular mask ---
    def circular_mask(image_size, diameter):
        y, x = np.ogrid[:image_size, :image_size]
        center = (image_size // 2, image_size // 2)
        radius = diameter / 2.0
        mask = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2
        return mask.astype(np.float32)

    # --- 2D Gaussian PSF ---
    def gaussian_2d(size, sigma):
        ax = np.linspace(-(size // 2), size // 2, size)
        xx, yy = np.meshgrid(ax, ax)
        g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        g /= g.sum()  # normalize so total energy = 1
        return g

    # --- Convolution (simulate image formation) ---
    image_size = 64
    fibsize = 6.  # um
    fno_coll = 4.5
    fno_cam = 16.2
    Mag_factor = fno_cam / fno_coll
    diameter = Mag_factor * fibsize

    mask = circular_mask(image_size, diameter)
    #plt.imshow(mask, cmap='gray')
    #plt.tight_layout()
    #plt.show()
    return mask


def do_slicer_mask():
    def side_by_side_half_moons(image_size, diameter, gap=10, y_offset_l=0, y_offset_r=0):
        """
        Create a binary mask with two half-moons:
        - top semicircle and bottom semicircle of a circle
        - placed side by side horizontally (same height by default).

        Parameters
        ----------
        image_size : int
            Size of the output square image
        diameter : int
            Diameter of the circle
        gap : int
            Horizontal gap between the flat edges
        y_offset : int
            Vertical offset (pixels) for the top half (positive = shift upward)

        Returns
        -------
        mask : 2D numpy array (uint8)
            Binary mask
        """
        y, x = np.ogrid[:image_size, :image_size]
        center = (image_size // 2, image_size // 2)
        radius = diameter / 2.0

        # Full circle
        circle = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2

        # Split into top and bottom halves
        top_half = circle & (y <= center[1])
        bottom_half = circle & (y >= center[1])

        # Blank mask
        mask = np.zeros((image_size, image_size), dtype=np.uint8)

        # Horizontal shift distance
        shift = int(radius + gap / 2)

        # Place top_half: shift left + vertical offset
        mask |= np.roll(np.roll(top_half.astype(np.uint8), -shift, axis=1), -y_offset_r, axis=0)

        # Place bottom_half: shift right (no vertical offset)
        mask |= np.roll(np.roll(bottom_half.astype(np.uint8), shift, axis=1), -y_offset_l, axis=0)

        return mask

    # --- Example usage ---
    image_size = 256
    diameter = 120.
    gap = 0
    y_offset_r = -30  # try 0 for same height, >0 to move top upward
    y_offset_l = 30
    mask = side_by_side_half_moons(image_size, diameter, gap, y_offset_l, y_offset_r)
    plt.imshow(mask, cmap='gray')
    plt.show()
    return mask


def get_limits(mask):
    positions = np.argwhere(mask == 1)
    delta_y = max(positions[:, 0]) - min(positions[:, 0])
    #print(delta_y)
    #plt.imshow(mask, cmap="gray", origin="lower")
    #plt.title(f"Two Half-Moons Side by Side")
    #plt.axis("off")
    #plt.show()
    return delta_y


def get_limits_width(mask):
    positions = np.argwhere(mask == 1)
    delta_y = max(positions[:, 1]) - min(positions[:, 1])
    #print(delta_y)
    #plt.imshow(mask, cmap="gray", origin="lower")
    #plt.title(f"Two Half-Moons Side by Side")
    #plt.axis("off")
    #plt.show()
    return delta_y


def crop_mask(mask):
    # Get the row and column indices where mask == 1
    rows = np.any(mask, axis=1)  # rows that contain a 1
    cols = np.any(mask, axis=0)  # cols that contain a 1

    # Find upper/lower row indices and left/right col indices
    row_min, row_max = np.where(rows)[0][[0, -1]]
    col_min, col_max = np.where(cols)[0][[0, -1]]

    # Crop to the bounding box
    cropped_mask = mask[row_min:row_max + 1, col_min:col_max + 1]
    #plt.imshow(cropped_mask, cmap="gray", origin="lower")
    #plt.title(f"Two Half-Moons Side by Side")
    #plt.axis("off")
    #plt.show()
    return cropped_mask


def get_mask_ratio_test(instr):
    if instr == 'fideos':
        fibsize = 100   # um
        fcam = 300   # mm
        fcol = 762   # mm
        mag = fcam / fcol
        imsize = mag * fibsize

    mask = do_slicer_mask()
    mask = crop_mask(mask)
    maskwidth = get_limits(mask)
    #print(maskwidth)
    #print(imsize)

    mask_mm_scale = imsize * 1e-3 / maskwidth    # image width size in mm / mask pixel width
    #print(mask_mm_scale)
    return mask_mm_scale


def get_mask_ratio(mask, wave):

    fibsize = effective_core_size(wave)   # um
    fno_coll = 4.5
    fno_cam = 16.2
    Mag_factor = fno_cam / fno_coll
    imsize = Mag_factor * fibsize

    maskwidth = get_limits(mask)
    #print(maskwidth)
    #print(imsize)

    mask_mm_scale = imsize / maskwidth    # image width size in mm / mask pixel width
    #print(mask_mm_scale)
    return mask_mm_scale


#get_mask_ratio('fideos')
#do_circle_mask()
#do_slicer_mask()

do_circle_mask_per_wave(1.2221)
#print(get_mask_ratio('fideos'))
