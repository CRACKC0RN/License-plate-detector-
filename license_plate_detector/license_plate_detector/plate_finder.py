"""
plate_finder.py
---------------
PlateFinder class: finds and validates license plate regions in an image
using contour analysis and morphological operations.
"""

import cv2
import numpy as np
from skimage import measure
import imutils


def sort_cont(character_contours):
    """Sort contours left-to-right by x position."""
    boundingBoxes = [cv2.boundingRect(c) for c in character_contours]
    (character_contours, boundingBoxes) = zip(
        *sorted(zip(character_contours, boundingBoxes),
                key=lambda b: b[1][0],   # sort by x
                reverse=False))
    return character_contours


def segment_chars(plate_img, fixed_width):
    """
    Extract individual character images from a license plate image.

    Steps:
        1. Extract the Value channel from HSV.
        2. Apply adaptive thresholding to reveal characters.
        3. Find connected components and validate each as a character.
        4. Return a list of cropped character images.
    """
    # --- 1. Threshold on Value channel ---
    V = cv2.split(cv2.cvtColor(plate_img, cv2.COLOR_BGR2HSV))[2]
    thresh = cv2.adaptiveThreshold(
        V, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2)
    thresh = cv2.bitwise_not(thresh)

    # Resize to canonical width
    plate_img = imutils.resize(plate_img, width=fixed_width)
    thresh    = imutils.resize(thresh,    width=fixed_width)
    bgr_thresh = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    # --- 2. Connected-component labelling ---
    labels = measure.label(thresh, background=0)
    charCandidates = np.zeros(thresh.shape, dtype='uint8')

    for label in np.unique(labels):
        if label == 0:          # background
            continue

        labelMask = np.zeros(thresh.shape, dtype='uint8')
        labelMask[labels == label] = 255

        cnts, _ = cv2.findContours(labelMask,
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue

        c = max(cnts, key=cv2.contourArea)
        boxX, boxY, boxW, boxH = cv2.boundingRect(c)

        aspectRatio  = boxW / float(boxH)
        solidity      = cv2.contourArea(c) / float(boxW * boxH)
        heightRatio   = boxH / float(plate_img.shape[0])

        keepAspectRatio = aspectRatio < 1.0
        keepSolidity    = solidity > 0.15
        keepHeight      = 0.5 < heightRatio < 0.95

        if keepAspectRatio and keepSolidity and keepHeight and boxW > 14:
            hull = cv2.convexHull(c)
            cv2.drawContours(charCandidates, [hull], -1, 255, -1)

    # --- 3. Extract character crops ---
    contours, _ = cv2.findContours(charCandidates,
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sort_cont(contours)
    addPixel = 4
    characters = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        y = max(0, y - addPixel)
        x = max(0, x - addPixel)
        temp = bgr_thresh[y:y + h + addPixel * 2,
                          x:x + w + addPixel * 2]
        characters.append(temp)

    return characters


class PlateFinder:
    """Detects license plate regions and extracts character images."""

    def __init__(self, minPlateArea=4100, maxPlateArea=15000):
        self.min_area = minPlateArea
        self.max_area = maxPlateArea
        # Structuring element for closing morphology
        self.element_structure = cv2.getStructuringElement(
            cv2.MORPH_RECT, (22, 3))

        # Public outputs populated by find_possible_plates()
        self.char_on_plate    = []
        self.corresponding_area = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_possible_plates(self, input_img):
        """
        Return a list of plate images found in *input_img*, or None.
        Side-effects: populates self.char_on_plate and
                      self.corresponding_area.
        """
        plates = []
        self.char_on_plate     = []
        self.corresponding_area = []

        self.after_preprocess = self.preprocess(input_img)
        possible_contours = self.extract_contours(self.after_preprocess)

        for cnt in possible_contours:
            plate, chars, coords = self.check_plate(input_img, cnt)
            if plate is not None:
                plates.append(plate)
                self.char_on_plate.append(chars)
                self.corresponding_area.append(coords)

        return plates if plates else None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def preprocess(self, img):
        """Blur → grayscale → Sobel-X edges → Otsu threshold → Close."""
        blurred   = cv2.GaussianBlur(img, (7, 7), 0)
        gray      = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        sobelx    = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
        _, thresh = cv2.threshold(sobelx, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        morphed   = thresh.copy()
        cv2.morphologyEx(thresh, cv2.MORPH_CLOSE,
                         self.element_structure, dst=morphed)
        return morphed

    def extract_contours(self, preprocessed):
        contours, _ = cv2.findContours(preprocessed,
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        return contours

    def check_plate(self, input_img, contour):
        min_rect = cv2.minAreaRect(contour)
        if not self.validateRatio(min_rect):
            return None, None, None

        x, y, w, h = cv2.boundingRect(contour)
        roi = input_img[y:y + h, x:x + w]

        cleaned, found, coords = self.clean_plate(roi)
        if not found:
            return None, None, None

        characters = self.find_characters_on_plate(cleaned)
        if characters is not None and len(characters) == 8:
            x1, y1, w1, h1 = coords
            abs_coords = (x1 + x, y1 + y)
            return cleaned, characters, abs_coords

        return None, None, None

    def clean_plate(self, plate):
        gray   = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(gray, 255,
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
        cnts, _ = cv2.findContours(thresh.copy(),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return plate, False, None

        areas     = [cv2.contourArea(c) for c in cnts]
        max_idx   = int(np.argmax(areas))
        max_cnt   = cnts[max_idx]
        max_area  = areas[max_idx]
        x, y, w, h = cv2.boundingRect(max_cnt)

        if not self.ratioCheck(max_area, plate.shape[1], plate.shape[0]):
            return plate, False, None

        return plate, True, [x, y, w, h]

    def find_characters_on_plate(self, plate):
        return segment_chars(plate, 400)

    # ------------------------------------------------------------------
    # Ratio / geometry validators
    # ------------------------------------------------------------------

    def ratioCheck(self, area, width, height):
        ratio = float(width) / float(height)
        if ratio < 1:
            ratio = 1 / ratio
        if not (self.min_area <= area <= self.max_area):
            return False
        if not (3 <= ratio <= 6):
            return False
        return True

    def preRatioCheck(self, area, width, height):
        ratio = float(width) / float(height)
        if ratio < 1:
            ratio = 1 / ratio
        if not (self.min_area <= area <= self.max_area):
            return False
        if not (2.5 <= ratio <= 7):
            return False
        return True

    def validateRatio(self, rect):
        (_, _), (width, height), rect_angle = rect
        angle = -rect_angle if width > height else 90 + rect_angle
        if angle > 15:
            return False
        if height == 0 or width == 0:
            return False
        return self.preRatioCheck(width * height, width, height)
