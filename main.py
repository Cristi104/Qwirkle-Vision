import cv2 as cv
import numpy as np
import params
import os
import glob
import matplotlib.pyplot as plt
from numpy.random import uniform
import pdb


piece_size = 100
templates = [cv.imread(f"template_{x}.png", cv.IMREAD_COLOR_BGR) for x in range(6)]
hsv_color_filters = [
    (0, 140, 145, 25, 240, 215),
    (20, 80, 150, 80, 255, 255),
    (60, 140, 70, 100, 255, 255),
    (70, 0, 100, 140, 90, 255),
    (90, 190, 0, 135, 255, 255),
    (115, 20, 0, 255, 255, 255)
]
circle_index = 0
clover_index = 1
romb_index = 2
square_index = 3
four_star_index = 4
eight_star_index = 5

orange_index = 0
yellow_index = 1
green_index = 2
white_index = 3
blue_index = 4
red_index = 5
index_to_color = {orange_index:"O", yellow_index:"Y", green_index:"G", white_index:"W", blue_index:"B", red_index:"R"}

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

    width = 16 * piece_size
    height = 16 * piece_size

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

def extrage_piesa(x, y, image, margin = 0):
    minx = (x * piece_size) + margin
    if minx < 0:
        minx = 0
    maxx = ((x + 1) * piece_size) - margin
    if maxx > 16 * piece_size:
        maxx = 16 * piece_size
    miny = (y * piece_size) + margin
    if miny < 0:
        miny = 0
    maxy = ((y + 1) * piece_size) - margin
    if maxy > 16 * piece_size:
        maxy = 16 * piece_size

    piesa = image[minx:maxx, miny:maxy]
    return piesa

def get_diff_coords(last_image, image):
    # print(last_image.shape)
    res = []
    diff_image = cv.absdiff(last_image, image)
    diff_image = cv.cvtColor(diff_image, cv.COLOR_BGR2GRAY)
    _, diff_image = cv.threshold(diff_image, 50, 255, cv.THRESH_BINARY)
    for x in range(16):
        for y in range(16):
            piesa = extrage_piesa(x, y, diff_image)
            # print(piesa.shape)
            # show_image("test", piesa)
            med = np.average(piesa)
            # print(med)
            if med > 70:
                res.append((x, y))
    # show_image("test", diff_image)
    return res

def match_shape(image):
    res = []
    for template in templates:
        match = cv.matchTemplate(image, template, cv.TM_CCOEFF)
        min_val, max_val, min_loc, max_loc = cv.minMaxLoc(match)

        res.append(max_val)
    return res.index(max(res))
def match_color(image):
    frame_hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    res = []
    global ok
    for i in range(6):
        (l_h, l_s, l_v, u_h, u_s, u_v) = hsv_color_filters[i]

        l = np.array([l_h, l_s, l_v])
        u = np.array([u_h, u_s, u_v])
        mask_table_hsv = cv.inRange(frame_hsv, l, u)

        result = cv.bitwise_and(image, image, mask=mask_table_hsv)
        result = cv.cvtColor(result, cv.COLOR_BGR2GRAY)
        _, result = cv.threshold(result, 30, 255, cv.THRESH_BINARY)
        # print(result.shape)
        res.append(np.average(result))
    return res.index(max(res))


def process_differences(last_image, image):
    diffs = get_diff_coords(last_image, image)

    for diff in diffs:
        piesa = extrage_piesa(diff[0], diff[1], image, -20)
        # print(piesa.shape, diff)
        shape_index = match_shape(piesa)
        color_index = match_color(piesa)
        print(diff[0] + 1, chr(65 + diff[1]), sep="", end=" ")
        print(shape_index + 1, index_to_color[color_index], sep="")

for i in range(1, params.No_of_games + 1):
    for j in range(params.game_length + 1):
        img = cv.imread(f"{params.data_dir}{i}_{''.join([(x if x.isnumeric() else '0') for x in f'{j:2}'])}.jpg")
        img = extrage_careu(img)
        if img is None:
            continue

        if j != 0:
            # cv.imshow(f"{params.data_dir}{i}_{''.join([(x if x.isnumeric() else '0') for x in f'{(j-1):2}'])}.jpg", cv.resize(last_img, (0, 0), fx=0.5, fy=0.5))
            cv.imshow(f"{params.data_dir}{i}_{''.join([(x if x.isnumeric() else '0') for x in f'{j:2}'])}.jpg", cv.resize(img, (0, 0), fx=0.5, fy=0.5))
            cv.waitKey(0)
            cv.destroyAllWindows()
            # coords = get_diff_coords(last_img, img)
            # print(coords)
            process_differences(last_img, img)

        last_img = img.copy()
        # for x in range(16):
        #     for y in range(16):
        #         piesa = extrage_piesa(x, y, img)
        #         show_image("test", piesa)
exit(0)


img = cv.imread("./antrenare/1_00.jpg")
img = extrage_careu(img)
img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
_, img = cv.threshold(img, 80, 255, cv.THRESH_BINARY)
show_image("test", img)
for i in range(24):
    roi = cv.selectROI("select roi", img, False)
    cropped_img = img[int(roi[1]):int(roi[1]+roi[3]), int(roi[0]):int(roi[0]+roi[2])]
    # cropped_img = cv.cvtColor(cropped_img, cv.COLOR_BGR2GRAY)
    # _, cropped_img = cv.threshold(cropped_img, 65, 255, cv.THRESH_BINARY)
    cv.imwrite(f"template_{i}.png", cropped_img)

for x in range(16):
    for y in range(16):
        piesa = extrage_piesa(x, y, img)
        show_image("test", piesa)
exit(0)
