from pathlib import Path

import cv2
import numpy as np


INPUT_DIR = Path("images")
OUTPUT_DIR = Path("results/images")
PLOT_DIR = Path("results/plots")
IMAGE_EXTENSIONS = {".jpg"}


def clip_hist(hist: np.ndarray, limit: int) -> np.ndarray:
    clipped = np.minimum(hist, limit)
    extra = int(np.sum(hist - clipped))

    if extra > 0:
        add_value = extra // 256
        rest = extra % 256
        clipped += add_value
        clipped[:rest] += 1

    return clipped


def make_lut(tile: np.ndarray, clip_limit: float) -> np.ndarray:
    hist = np.bincount(tile.ravel(), minlength=256).astype(np.int32)
    pixels = tile.size
    limit = max(1, int(clip_limit * pixels / 256.0))
    hist = clip_hist(hist, limit)

    cdf = hist.cumsum().astype(np.float64)
    cdf_min = cdf[np.nonzero(cdf)][0]
    lut = np.round((cdf - cdf_min) / max(1.0, pixels - cdf_min) * 255.0)
    return np.clip(lut, 0, 255).astype(np.uint8)


def clahe_gray(gray: np.ndarray, grid: tuple[int, int] = (8, 8), clip_limit: float = 2.0) -> np.ndarray:
    gray = gray.astype(np.uint8)
    grid_y, grid_x = grid
    rows, cols = gray.shape

    y_edges = np.linspace(0, rows, grid_y + 1, dtype=np.int32)
    x_edges = np.linspace(0, cols, grid_x + 1, dtype=np.int32)
    luts = np.zeros((grid_y, grid_x, 256), dtype=np.uint8)

    # Build one lookup table for each tile.
    for gy in range(grid_y):
        for gx in range(grid_x):
            tile = gray[y_edges[gy]:y_edges[gy + 1], x_edges[gx]:x_edges[gx + 1]]
            luts[gy, gx] = make_lut(tile, clip_limit)

    result = np.empty_like(gray)

    # Blend neighboring tiles so we do not get visible block borders.
    for gy in range(grid_y):
        y0, y1 = y_edges[gy], y_edges[gy + 1]
        wy = np.linspace(0.0, 1.0, y1 - y0, endpoint=False, dtype=np.float32).reshape(-1, 1)

        for gx in range(grid_x):
            x0, x1 = x_edges[gx], x_edges[gx + 1]
            wx = np.linspace(0.0, 1.0, x1 - x0, endpoint=False, dtype=np.float32).reshape(1, -1)

            tile = gray[y0:y1, x0:x1]
            bottom = min(gy + 1, grid_y - 1)
            right = min(gx + 1, grid_x - 1)

            tl = luts[gy, gx][tile].astype(np.float32)
            tr = luts[gy, right][tile].astype(np.float32)
            bl = luts[bottom, gx][tile].astype(np.float32)
            br = luts[bottom, right][tile].astype(np.float32)

            top_mix = (1.0 - wx) * tl + wx * tr
            bottom_mix = (1.0 - wx) * bl + wx * br
            mixed = (1.0 - wy) * top_mix + wy * bottom_mix
            result[y0:y1, x0:x1] = np.clip(mixed, 0, 255).astype(np.uint8)

    return result


def clahe_color(image: np.ndarray, grid: tuple[int, int] = (8, 8), clip_limit: float = 2.0) -> np.ndarray:
    # Apply CLAHE only to brightness, not to the color channels directly.
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = clahe_gray(ycrcb[:, :, 0], grid=grid, clip_limit=clip_limit)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def opencv_clahe(image: np.ndarray, grid: tuple[int, int] = (8, 8), clip_limit: float = 2.0) -> np.ndarray:
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid)
    ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def diff_heatmap(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    diff = cv2.absdiff(img1, img2)
    diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.applyColorMap(diff, cv2.COLORMAP_JET)


def draw_histogram_plot(hist: np.ndarray, cdf: np.ndarray, hist_label: str, cdf_label: str) -> np.ndarray:
    panel_width = 520
    chart_height = 280
    panel = np.full((chart_height, panel_width, 3), 255, dtype=np.uint8)
    left = 55
    right = 20
    top = 20
    bottom = 40
    plot_w = panel_width - left - right
    plot_h = chart_height - top - bottom

    cv2.rectangle(panel, (left, top), (left + plot_w, top + plot_h), (0, 0, 0), 2)

    hist_max = max(1, int(hist.max()))
    cdf_max = max(1, int(cdf.max()))
    prev_cdf = None

    for i in range(256):
        x = left + int(i * (plot_w - 1) / 255)
        hist_y = top + plot_h - int(hist[i] / hist_max * (plot_h - 1))
        cdf_y = top + plot_h - int(cdf[i] / cdf_max * (plot_h - 1))

        cv2.line(panel, (x, top + plot_h), (x, hist_y), (0, 0, 255), 1)

        if prev_cdf is not None:
            cv2.line(panel, prev_cdf, (x, cdf_y), (255, 0, 0), 2)

        prev_cdf = (x, cdf_y)

    cv2.rectangle(panel, (left + 18, top + 12), (left + 240, top + 70), (245, 245, 245), -1)
    cv2.rectangle(panel, (left + 18, top + 12), (left + 240, top + 70), (180, 180, 180), 1)
    cv2.line(panel, (left + 32, top + 30), (left + 72, top + 30), (255, 0, 0), 2)
    cv2.putText(panel, cdf_label, (left + 82, top + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (left + 32, top + 44), (left + 72, top + 56), (0, 0, 255), -1)
    cv2.putText(panel, hist_label, (left + 82, top + 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1, cv2.LINE_AA)

    return panel


def save_images(relative_path: Path, ours: np.ndarray, reference: np.ndarray, heatmap: np.ndarray) -> None:
    name = relative_path.stem.replace("_from_", "_")
    out_folder = OUTPUT_DIR / relative_path.parent
    out_folder.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out_folder / f"{name}_numpy.jpg"), ours)
    cv2.imwrite(str(out_folder / f"{name}_opencv.jpg"), reference)
    cv2.imwrite(str(out_folder / f"{name}_heat.jpg"), heatmap)


def save_histogram_plots(relative_path: Path, original: np.ndarray, ours: np.ndarray, reference: np.ndarray) -> None:
    name = relative_path.stem.replace("_from_", "_")
    out_folder = PLOT_DIR / relative_path.parent
    out_folder.mkdir(parents=True, exist_ok=True)

    original_y = cv2.cvtColor(original, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    ours_y = cv2.cvtColor(ours, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    reference_y = cv2.cvtColor(reference, cv2.COLOR_BGR2YCrCb)[:, :, 0]

    original_hist = np.bincount(original_y.ravel(), minlength=256)
    ours_hist = np.bincount(ours_y.ravel(), minlength=256)
    reference_hist = np.bincount(reference_y.ravel(), minlength=256)
    original_cdf = original_hist.cumsum()
    ours_cdf = ours_hist.cumsum()
    reference_cdf = reference_hist.cumsum()

    cv2.imwrite(
        str(out_folder / f"{name}_original.png"),
        draw_histogram_plot(original_hist, original_cdf, "histogram", "cdf"),
    )
    cv2.imwrite(
        str(out_folder / f"{name}_numpy.png"),
        draw_histogram_plot(ours_hist, ours_cdf, "histogram_numpy", "cdf_numpy"),
    )
    cv2.imwrite(
        str(out_folder / f"{name}_opencv.png"),
        draw_histogram_plot(reference_hist, reference_cdf, "histogram_opencv", "cdf_opencv"),
    )


def show_images(relative_path: Path, images: dict[str, np.ndarray]) -> None:
    cv2.imshow(f"{relative_path} - numpy_clahe", images["numpy_clahe"])
    cv2.waitKey(400)
    cv2.destroyWindow(f"{relative_path} - numpy_clahe")


def process(path: Path) -> None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    ours = clahe_color(image)
    reference = opencv_clahe(image)
    heatmap = diff_heatmap(ours, reference)

    relative_path = path.relative_to(INPUT_DIR)

    save_images(relative_path, ours, reference, heatmap)
    save_histogram_plots(relative_path, image, ours, reference)
    show_images(relative_path, {"numpy_clahe": ours})


def main() -> None:
    image_paths = sorted(
        path for path in INPUT_DIR.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    for path in image_paths:
        print(f"Processing {path}")
        process(path)

    cv2.destroyAllWindows()

    print()
    print(f"Processed {len(image_paths)} image(s).")
    print(f"Saved result images to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
