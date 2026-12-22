"""Image pre-processing steps (issue #14, minimal tier: used in the DIP figures and the demo).

CLAHE (Contrast-Limited Adaptive Histogram Equalization) equalizes the histogram in small
tiles, so a faint grey plume in a hazy scene gains local contrast without the whole frame
being stretched. It works on the L channel of LAB, so colours (hue) are not shifted.
"""
import cv2

CLAHE_CLIP = 2.0      # contrast limit per tile; higher values amplify noise in flat sky
CLAHE_TILES = (8, 8)  # 8 x 8 tiles: a 1280 x 720 frame gets 160 x 90 px tiles, about plume size


def apply_clahe(img_bgr, clip=CLAHE_CLIP, tiles=CLAHE_TILES):
    """CLAHE on the L channel of LAB; returns a BGR uint8 image of the same size."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_chan = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(l_chan)
    return cv2.cvtColor(cv2.merge([l_chan, a_chan, b_chan]), cv2.COLOR_LAB2BGR)
