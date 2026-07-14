"""Assembles the individual plots into a single composite dashboard image."""
from PIL import Image

OUT_DIR = "/Users/mohith/cancer/outputs/plots"

PANELS = [
    f"{OUT_DIR}/part2_regularization_loss.png",  # wide: spans full width
    f"{OUT_DIR}/part4_accuracy_curves.png",
    f"{OUT_DIR}/part4_confusion_matrix.png",
    f"{OUT_DIR}/part4_roc_curve.png",
]


def build_dashboard():
    top = Image.open(PANELS[0])  # wide loss-curve comparison image
    bottoms = [Image.open(p) for p in PANELS[1:]]

    bottom_height = max(im.height for im in bottoms)
    bottoms_resized = []
    for im in bottoms:
        scale = bottom_height / im.height
        bottoms_resized.append(im.resize((int(im.width * scale), bottom_height)))
    bottom_row_width = sum(im.width for im in bottoms_resized)

    canvas_width = max(top.width, bottom_row_width)
    canvas = Image.new("RGB", (canvas_width, top.height + bottom_height), "white")

    top_x = (canvas_width - top.width) // 2
    canvas.paste(top, (top_x, 0))

    x = (canvas_width - bottom_row_width) // 2
    for im in bottoms_resized:
        canvas.paste(im, (x, top.height))
        x += im.width

    out_path = f"{OUT_DIR}/dashboard.png"
    canvas.save(out_path)
    print(f"Saved dashboard to {out_path}")
    return out_path


if __name__ == "__main__":
    build_dashboard()
