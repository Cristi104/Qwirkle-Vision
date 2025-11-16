import cv2 as cv
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from numpy.random import uniform
import pdb

def show_image(title, image):
    image = cv.resize(image, (0, 0), fx=0.5, fy=0.5)
    cv.imshow(title, image)
    cv.waitKey(0)
    cv.destroyAllWindows()


# %%
def extrage_careu(image):
    image_copy = image.copy()

    frame_hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)

    l_h = 25
    l_s = 20
    l_v = 0
    u_h = 255
    u_s = 255
    u_v = 255

    l = np.array([l_h, l_s, l_v])
    u = np.array([u_h, u_s, u_v])
    mask_table_hsv = cv.inRange(frame_hsv, l, u)

    image = cv.bitwise_and(image, image, mask=mask_table_hsv)
    image = image * np.array([0, 1, 0], dtype="uint8")

    # frame_hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    #
    # l_h = 0
    # l_s = 0
    # l_v = 0
    # u_h = 255
    # u_s = 255
    # u_v = 255
    #
    # l = np.array([l_h, l_s, l_v])
    # u = np.array([u_h, u_s, u_v])
    # mask_table_hsv = cv.inRange(frame_hsv, l, u)
    #
    # image = cv.bitwise_and(image, image, mask=mask_table_hsv)

    image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    image_m_blur = cv.medianBlur(image, 21)
    image_g_blur = cv.GaussianBlur(image_m_blur, (0, 0), 5)
    image_sharpened = cv.addWeighted(image_m_blur, 1.2, image_g_blur, -0.8, 0)
    # show_image('image_sharpened', image_sharpened)
    _, thresh = cv.threshold(image_sharpened, 30, 255, cv.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    thresh = cv.erode(thresh, kernel)
    # thresh = cv.dilate(thresh, kernel)
    # show_image('image_thresholded', thresh)

    edges = cv.Canny(thresh, 200, 400)
    # show_image('edges', edges)
    contours, _ = cv.findContours(edges, cv.RETR_TREE, cv.CHAIN_APPROX_NONE)
    max_area = 0

    possible_top_left = None
    possible_bottom_right = None
    possible_top_right = None
    possible_bottom_left = None
    for i in range(len(contours)):
        if (len(contours[i]) > 3):
            for point in contours[i].squeeze():
                if possible_top_left is None or point[0] + point[1] < possible_top_left[0] + possible_top_left[1]:
                    possible_top_left = point

                if possible_bottom_right is None or point[0] + point[1] > possible_bottom_right[0] + possible_bottom_right[1]:
                    possible_bottom_right = point

            diff = np.diff(contours[i].squeeze(), axis=1)
            # possible_top_right = contours[i].squeeze()[np.argmin(diff)]
            # possible_bottom_left = contours[i].squeeze()[np.argmax(diff)]
            for point in contours[i].squeeze():
                if possible_top_right is None or -point[0] + point[1] < -possible_top_right[0] + possible_top_right[1]:
                    possible_top_right = point

                if possible_bottom_left is None or -point[0] + point[1] > -possible_bottom_left[0] + possible_bottom_left[1]:
                    possible_bottom_left = point
            if cv.contourArea(np.array([[possible_top_left], [possible_top_right], [possible_bottom_right],
                                        [possible_bottom_left]])) > max_area:
                max_area = cv.contourArea(np.array(
                    [[possible_top_left], [possible_top_right], [possible_bottom_right], [possible_bottom_left]]))
                top_left = possible_top_left
                bottom_right = possible_bottom_right
                top_right = possible_top_right
                bottom_left = possible_bottom_left

    width = 16 * 100
    height = 16 * 100

    # cv.circle(image_copy, tuple(top_left), 20, (0, 0, 255), -1)
    # cv.circle(image_copy, tuple(top_right), 20, (0, 0, 255), -1)
    # cv.circle(image_copy, tuple(bottom_left), 20, (0, 0, 255), -1)
    # cv.circle(image_copy, tuple(bottom_right), 20, (0, 0, 255), -1)
    # show_image("detected corners", image_copy)
    source = np.array([top_left, bottom_left, top_right, bottom_right], dtype="float32")
    dest = np.array([[0,0], [0,height], [width, 0], [width, height]], dtype="float32")
    # completati codul aici

    M = cv.getPerspectiveTransform(source, dest)

    result = cv.warpPerspective(image_copy, M, (width, height))
    # result = cv.cvtColor(result, cv.COLOR_GRAY2BGR)

    return result
for i in range(1, 6):
    for j in range(21):
        img = cv.imread(f"./antrenare/{i}_{''.join([(x if x.isnumeric() else '0') for x in f'{j:2}'])}.jpg")
        # img = cv.resize(img, (1200, 1600))
        show_image("test", extrage_careu(img))
        # extrage_careu(img)
#
# img = cv.imread(f"./antrenare/1_00.jpg")
# show_image("test", img)
# extrage_careu(img)
