import os
import base64
import numpy as np
from astropy.io import fits
from PIL import Image
from io import BytesIO

def read_fits(path):
    hdul = fits.open(path)
    image_data = hdul[0].data
    hdul.close()
    return image_data

def remove_white_border(img, white_value=255):

    mask = (img == white_value)
    coords = np.argwhere(mask)
    if coords.size == 0:
        return img
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return img[y0:y1, x0:x1]



