from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import RecordingPen
import matplotlib.pyplot as plt


def quadratic_bezier(p0, p1, p2, t):
    """Evaluate a point on a quadratic Bézier curve at time t (0 <= t <= 1)."""
    return (
        (1 - t)**2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0],
        (1 - t)**2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1],
    )

def approximate_glyph_coords(ttf_path, text, steps_per_curve=20, line_spacing=1.2):
    font = TTFont(ttf_path)
    glyph_set = font.getGlyphSet()
    cmap = font['cmap'].getBestCmap()
    hmtx = font['hmtx']

    units_per_em = font['head'].unitsPerEm
    ascender = font['OS/2'].sTypoAscender
    descender = font['OS/2'].sTypoDescender
    line_height = line_spacing * (ascender - descender)

    contours_all = []
    cursor_y = 0
    min_y = float("inf")

    lines = text.split("\n")

    for line in lines:
        # Step 1: compute total width of line
        line_width = 0
        for char in line:
            glyph_name = cmap.get(ord(char))
            if glyph_name:
                advance_width, _ = hmtx[glyph_name]
                line_width += advance_width

        # Step 2: center by offsetting start position
        cursor_x = -line_width / 2

        for char in line:
            glyph_name = cmap.get(ord(char))
            if not glyph_name:
                continue

            pen = RecordingPen()
            glyph_set[glyph_name].draw(pen)

            glyph_contours = []
            current_pos = (0, 0)
            current_contour = []

            for cmd, args in pen.value:
                if cmd == "moveTo":
                    if current_contour:
                        glyph_contours.append(current_contour)
                    current_pos = args[0]
                    current_contour = [current_pos]

                elif cmd == "lineTo":
                    current_pos = args[0]
                    current_contour.append(current_pos)

                elif cmd == "qCurveTo":
                    points = list(args)

                    # Handle implicit closing with None
                    is_closed = False
                    if points[-1] is None:
                        points = points[:-1]
                        is_closed = True

                    # Handle implied on-curve points
                    all_points = [current_pos] + points
                    n = len(all_points)

                    i = 0
                    while i + 2 <= n - 1:
                        p0 = all_points[i]
                        p1 = all_points[i + 1]
                        p2 = all_points[i + 2]
                        for j in range(steps_per_curve + 1):
                            t = j / steps_per_curve
                            current_contour.append(quadratic_bezier(p0, p1, p2, t))
                        i += 2

                    # For leftover segment (odd number of points), assume implied on-curve midpoint
                    if i + 1 == n - 1:
                        p0 = all_points[i]
                        p1 = all_points[i + 1]
                        p2 = all_points[0] if is_closed else p1
                        for j in range(steps_per_curve + 1):
                            t = j / steps_per_curve
                            current_contour.append(quadratic_bezier(p0, p1, p2, t))

                    current_pos = all_points[-1] if not is_closed else all_points[0]


                elif cmd == "curveTo":
                    pass

            if current_contour:
                glyph_contours.append(current_contour)

            # Update global min y
            for contour in glyph_contours:
                if contour:
                    _, ys = zip(*contour)
                    min_y = min(min_y, min(ys))

            # Shift both x and y
            shifted = [[(x + cursor_x, y + cursor_y) for x, y in contour] for contour in glyph_contours]
            contours_all.extend(shifted)

            advance_width, _ = hmtx[glyph_name]
            cursor_x += advance_width

        cursor_y -= line_height

    # Final vertical bottom-align
    contours_aligned = [[(x, y - min_y) for x, y in contour] for contour in contours_all]
    return contours_aligned




def plot_combined_glyphs(contours):
    plt.figure(figsize=(40, 8))
    for contour in contours:
        if not contour:
            continue

        # Ensure contour is closed by connecting last to first
        if contour[0] != contour[-1]:
            contour.append(contour[0])

        xs, ys = zip(*contour)
        plt.plot(xs, ys, color='black', linewidth=0.5)

    plt.title("Combined Glyph Outlines (Bottom-Aligned)")
    plt.axis('equal')
    plt.grid(True)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.savefig("combined_glyphs.png", dpi=600)
    # plt.show()



if __name__ == '__main__':
    # Example usage
    font_path = "./stardos-stencil.regular.ttf"
    text = """Numerical Approaches to
Uncertainty Quantification
in PDEs with Parameterized Shapes"""

    coords = approximate_glyph_coords(font_path, text, steps_per_curve=5, line_spacing=0.7)
    plot_combined_glyphs(coords)
