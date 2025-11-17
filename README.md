# Qwirkle Vision

Qwirkle Vision is acomputer-vision powered script that automatically detects tiles and moves in the board game Qwirkle using OpenCV.
The project processes a sequence of images, identifies differences between board states and then classifies the tiles placed by shape and color, after which it outputs the tiles placed and their posion on the board.

## Running the sciprt

```shell
git clone https://github.com/Cristi104/Qwirkle-Vision
cd ./Qwirkle-Vision
pyhton -m venv ./.venv
source ./.venv/bin/activate
pip install opencv-python
pip install numpy
pip install matplotlib
python ./main.py
```

### Adding your own games
The settings to change are inside params.py. Each image is a separate file with the name in this exact format:

<Game-No>_<Image-No>.jpg (image number must be 2 digits long e.g. 00, 01, 12)

## How it works
- First the board is detected, it is cropped out of the background using the following process:
  - a hsv filter is applied to the image in order to isolate the board's edge from other elements
  - the image is then blurred to help define board's contour 
  - the biggest contour is selected as the board contour
  - a perspective transformation is used as a crop tool
  - before: ![plot](./docs/1_00.jpg)
  - after: ![plot](./docs/board_detection.png)
- then the difference between two sequential images is calculated to detect where the pieces were just placed
  - an absolute difference between each pixel is calculated
  - the resulting image is converted to gray scale and a threshold is applied
  - the result is a black and white image the white regions are the ones whit lots of changes (i.e. where pieces were placed)
  - example: ![plot](./docs/difference_detecion.png)
- now that we know where to look we can classify the piece by shape
  - each piece is compared against templates_(0-5).png for shape detection
  - the best match is assumed to be correct
  - the templates used: 
  - ![plot](./template_0.png) ![plot](./template_1.png) ![plot](./template_2.png) ![plot](./template_3.png) ![plot](./template_4.png) ![plot](./template_5.png)
- and now color classification
  - to detect the color hsv filters are used once again
  - each filter is applied one by one resulting in an image from each
  - after filtering a threshold is applied to "normalize" the brightness of each pixel
  - a brightness average is computed for each and the one with the highest average is assumed to be the correct color
  - example of each filter being applied on a blue square: 
  - <pre>orange filter:      yellow filter:       green_filter:         white filter:         blue filter:         red filter:</pre>
  - ![plot](./docs/color_filter_0.png)  ![plot](./docs/color_filter_1.png) ![plot](./docs/color_filter_2.png) ![plot](./docs/color_filter_3.png) ![plot](./docs/color_filter_4.png) ![plot](./docs/color_filter_5.png)
- now for each piece we have detected where it is placed, its shape and color, all the information needed to compute the points given by a move
- the script outputs each piece placed in the following format: "<row-No><column-letter> <shape-No><color-letter>\n" (1-circle, 2-clover 3-rhombus, 4-square, 5-four corner star, 6-eight corner star)