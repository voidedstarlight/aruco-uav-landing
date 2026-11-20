"""Generate a true-size ChArUco calibration target. Print at 100% scale."""
import argparse
from io import BytesIO
from pathlib import Path

import cv2


SQUARES = (6, 8)
SQUARE_MM = 30
MARKER_MM = 20
DICTIONARY = "DICT_5X5_100"


def make_board():
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    return cv2.aruco.CharucoBoard(SQUARES, SQUARE_MM / 1000, MARKER_MM / 1000, dictionary)


def write_pdf(path, paper):
    from reportlab.lib.pagesizes import A4, letter
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    # Twelve pixels per mm makes both square and marker widths integral.
    width, height = (n * SQUARE_MM for n in SQUARES)
    target = make_board().generateImage((width * 12, height * 12), marginSize=0, borderBits=1)
    ok, png = cv2.imencode(".png", target)
    if not ok:
        raise RuntimeError("OpenCV could not encode the board")
    page_width, page_height = A4 if paper == "a4" else letter
    x = (page_width - width * mm) / 2
    y = (page_height - height * mm) / 2
    pdf = canvas.Canvas(str(path), pagesize=(page_width, page_height))
    pdf.setTitle("Basler ChArUco calibration board")
    pdf.drawImage(ImageReader(BytesIO(png.tobytes())), x, y, width * mm, height * mm)
    pdf.setFont("Helvetica", 9)
    pdf.drawCentredString(page_width / 2, y + (height + 5) * mm,
                          f"ChArUco   |   {DICTIONARY}   |   {SQUARES[0]} x {SQUARES[1]} squares")
    pdf.drawCentredString(page_width / 2, y - 6 * mm,
                          f"Print at 100%. Check {width} x {height} mm. "
                          f"Square {SQUARE_MM} mm. Marker {MARKER_MM} mm.")
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output PDF path")
    parser.add_argument("--paper", choices=["letter", "a4"], default="letter")
    args = parser.parse_args()
    write_pdf(args.output, args.paper)
