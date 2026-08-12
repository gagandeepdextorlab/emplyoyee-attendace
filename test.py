# # -*- coding: utf-8 -*-
# # @Time : 20-6-9 下午3:06
# # @Author : zhuying
# # @Company : Minivision
# # @File : test.py
# # @Software : PyCharm


# import os
# import cv2
# import numpy as np
# import argparse
# import warnings
# import time

# from src.anti_spoof_predict import AntiSpoofPredict
# from src.generate_patches import CropImage
# from src.utility import parse_model_name
# warnings.filterwarnings('ignore')


# SAMPLE_IMAGE_PATH = "./images/sample/"


# # 因为安卓端APK获取的视频流宽高比为3:4,为了与之一致，所以将宽高比限制为3:4
# def check_image(image):
#     height, width, channel = image.shape
#     if width/height != 3/4:
#         print("Image is not appropriate!!!\nHeight/Width should be 4/3.")
#         return False
#     else:
#         return True


# def test(image, model_dir, device_id):
#     model_test = AntiSpoofPredict(device_id)
#     image_cropper = CropImage()
#     # image = cv2.imread(SAMPLE_IMAGE_PATH + image_name)
#     image = cv2.resize(image, (int(image.shape[0] * 3 / 4), image.shape[0]))
#     result = check_image(image)
#     if result is False:
#         return
#     image_bbox = model_test.get_bbox(image)
#     prediction = np.zeros((1, 3))
#     test_speed = 0
#     # sum the prediction from single model's result
#     for model_name in os.listdir(model_dir):
#         h_input, w_input, model_type, scale = parse_model_name(model_name)
#         param = {
#             "org_img": image,
#             "bbox": image_bbox,
#             "scale": scale,
#             "out_w": w_input,
#             "out_h": h_input,
#             "crop": True,
#         }
#         if scale is None:
#             param["crop"] = False
#         img = image_cropper.crop(**param)
#         start = time.time()
#         prediction += model_test.predict(img, os.path.join(model_dir, model_name))
#         test_speed += time.time()-start

#     # draw result of prediction
#     label = np.argmax(prediction)
#     value = prediction[0][label]/2

#     return label


# if __name__ == "__main__":
#     desc = "test"
#     parser = argparse.ArgumentParser(description=desc)
#     parser.add_argument(
#         "--device_id",
#         type=int,
#         default=0,
#         help="which gpu id, [0/1/2/3]")
#     parser.add_argument(
#         "--model_dir",
#         type=str,
#         default="./resources/anti_spoof_models",
#         help="model_lib used to test")
#     parser.add_argument(
#         "--image_name",
#         type=str,
#         default="image_F1.jpg",
#         help="image used to test")
#     args = parser.parse_args()
#     test(args.image_name, args.model_dir, args.device_id)


# -*- coding: utf-8 -*-
# @Author : Minivision (Cleaned + Fixed by ChatGPT)
# @File : test.py
# Anti-Spoofing Predictor Wrapper

import os
import cv2
import numpy as np
import warnings
import time

from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name

warnings.filterwarnings('ignore')


# Android camera is 3:4 ratio → enforce same for consistency
def check_image(image):
    """
    Ensure image has the aspect ratio 3:4.
    Required by the Minivision anti-spoofing model.

    Returns:
        True if OK
        False otherwise
    """
    height, width, _ = image.shape
    if round(width / height, 2) != round(3 / 4, 2):
        print("Invalid image ratio! Expected W/H = 3/4")
        return False
    return True


def test(image, model_dir="./resources/anti_spoof_models", device_id=0):
    """
    Perform anti-spoofing prediction.

    Args:
        image: numpy image from OpenCV (BGR)
        model_dir: directory with anti-spoofing models
        device_id: GPU id (0 for CPU automatically)

    Returns:
        label:
            1 = Real face
            0 = Fake / Spoof
            2 = Unknown (rare case)
    """

    model_test = AntiSpoofPredict(device_id)
    image_cropper = CropImage()

    # adjust aspect ratio → enforce W = 3/4 * H
    image = cv2.resize(image, (int(image.shape[0] * 3 / 4), image.shape[0]))

    if not check_image(image):
        return 0  # fail-safe → treat as fake

    # detect bounding box for cropping
    image_bbox = model_test.get_bbox(image)

    prediction = np.zeros((1, 3))
    test_speed = 0

    # process each model inside model directory
    for model_name in os.listdir(model_dir):
        h_input, w_input, model_type, scale = parse_model_name(model_name)

        param = {
            "org_img": image,
            "bbox": image_bbox,
            "scale": scale,
            "out_w": w_input,
            "out_h": h_input,
            "crop": True
        }

        if scale is None:
            param["crop"] = False

        # crop patch
        img = image_cropper.crop(**param)

        # run model
        start = time.time()
        prediction += model_test.predict(img, os.path.join(model_dir, model_name))
        test_speed += time.time() - start

    # get final decision
    label = np.argmax(prediction)

    # apply confidence normalization
    score = prediction[0][label] / 2

    # return only the label for easy integration
    return int(label)
