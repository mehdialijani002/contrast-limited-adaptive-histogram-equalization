# CLAHE Assignment

Due to the upload size limitation in iLearn, the `results` folder is not included in the submission. Once the code is executed, the result images and plots will be generated automatically inside the `results` folder.

Moreover, the complete repository containing all files is available on GitLab:

**Git repository:** [https://mygit.th-deg.de/nn05426/contrast-limited-adaptive-histogram-equalization#](https://mygit.th-deg.de/nn05426/contrast-limited-adaptive-histogram-equalization#)

This project implements **Contrast-Limited Adaptive Histogram Equalization (CLAHE)** from scratch using **NumPy** and compares the result with OpenCV's CLAHE output.



---

## Motivation & Goal

The goal of this assignment is to understand how CLAHE works by implementing the algorithm manually instead of directly using the built-in OpenCV solution.

The project focuses on:

- local contrast enhancement
- histogram clipping
- lookup table generation
- bilinear interpolation between neighboring tiles
- comparison with OpenCV CLAHE

---

## 1. Running the Script

Open the repository folder in VS Code or a terminal, then run:

```powershell
python clahe_assignment.py
```

The script automatically reads all `.jpg` images from the `images` directory and processes them one by one.

**Main file:**

- `clahe_assignment.py`

---

## 2. Input Data

The repository uses only `.jpg` images.

The input images are organized into the following categories:

- `images/aerial`
- `images/astronomy`
- `images/medical`
- `images/misc`

Each category contains sequentially numbered images such as:

- `aerial_1.jpg`
- `astronomy_1.jpg`
- `medical_1.jpg`
- `misc_1.jpg`

---

## 3. Algorithm Overview

The implemented CLAHE pipeline consists of the following steps:

1. Read the input image in color
2. Convert the image from `BGR` to `YCrCb`
3. Apply CLAHE only on the luminance channel `Y`
4. Divide the image into an `8 x 8` tile grid
5. Compute a local histogram for each tile
6. Clip the histogram using a clip limit
7. Redistribute clipped values
8. Build a cumulative distribution function (CDF)
9. Convert the CDF into a lookup table (LUT)
10. Map the pixel intensities using the local LUT
11. Bilinearly interpolate between neighboring tiles
12. Convert the image back to `BGR`

---

## 4. Output

The generated files are stored in the `results` folder.

### 4.1 Result Images

Processed comparison images are saved in:

- `results/images`

For each input image, the script saves:

- `<name>_numpy.jpg`
- `<name>_opencv.jpg`
- `<name>_heat.jpg`

Where:

- `_numpy` is the custom NumPy-based CLAHE result
- `_opencv` is the OpenCV CLAHE result
- `_heat` is the difference heatmap between both outputs

### 4.2 Histogram Plots

Additional histogram/CDF plots are saved in:

- `results/plots`

For each input image, the script saves:

- `<name>_original.png`
- `<name>_numpy.png`
- `<name>_opencv.png`

These plots are used to compare the intensity distribution before and after enhancement.

---

## 5. Comparison with OpenCV

To evaluate the correctness of the implementation, the custom CLAHE result is compared against OpenCV CLAHE.

The comparison is based on:

- visual inspection of the enhanced images
- histogram and CDF plots
- difference heatmaps

The outputs are visually similar, which supports the correctness of the implemented algorithm.

---

## 6. Notes & Limitations

- The implementation processes only `.jpg` files
- CLAHE is applied only to the luminance channel, not directly to each color channel
- The grid size and clip limit are fixed in the current implementation
---

## Author

This project was developed as part of the Computer Vision (SS26) course at Deggendorf Institute of Technology.

**Implementation by:**
(listed in the order used for the presentation on 27.04.2026)

- **Mehdi Alijanibaei**  
  mehdi.alijanibaei@stud.th-deg.de
  Marticulation Number: 12617270
 

- **Nima Nikkhah**  
  nima.nikkhah@stud.th-deg.de
  Marticulation Number: 12503426




  
