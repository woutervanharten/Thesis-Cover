from datetime import datetime
import math
import os
import sys

import gmsh
import meshio
import numpy as np
from dolfinx import io
from mpi4py import MPI

import functions
from letters_coordinates import approximate_glyph_coords, plot_combined_glyphs

# saveloc_loc = f"/scratch/wvharten/thesis_cover/{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}/"
# if MPI.COMM_WORLD.rank == 0:
#     os.mkdir(saveloc_loc)
saveloc_loc = "results/"

class Label:
    shift = 1000
    INNER_BOUNDARY = 1 + shift
    OUTER_BOUNDARY = 2 + shift
    IN_SCATTERER = 3 + shift
    OUT_SCATTER = 4 + shift


def add_contour_points(points, tag_start, h=1):
    """Add points and lines for one closed contour; returns point tags and line tags."""
    point_tags = []
    line_tags = []
    if MPI.COMM_WORLD.rank == 0:
        print(points)
    for i, (x, y) in enumerate(points):
        if MPI.COMM_WORLD.rank == 0:
            print(f"x={x}, y={y}")
        point_tags.append(gmsh.model.geo.addPoint(x, y, 0, 0.5 * h))
    n = len(points)
    for i in range(n):
        start = point_tags[i]
        end = point_tags[(i + 1) % n]
        if MPI.COMM_WORLD.rank == 0:
            print(f"start={start}, end={end}")
        line_tags.append(gmsh.model.geo.addLine(start, end))
    return point_tags, line_tags

def create_mesh(mesh, cell_type, prune_z=False, tag=False):
    cells = mesh.get_cells_type(cell_type)
    cell_data = mesh.get_cell_data("gmsh:physical", cell_type)

    points2 = mesh.points
    cells2 = cells
    cell_data2 = cell_data

    if tag:
        filt = np.isin(cell_data, tag)
        cells = cells[filt]
        cell_data2 = cell_data[filt]
        retained_cells = np.unique(cells)
        points_filter = np.isin(range(mesh.points.shape[0]), retained_cells)
        arr = np.empty(retained_cells.max() + 1, dtype=retained_cells.dtype)
        arr[retained_cells] = np.array(range(len(retained_cells)))
        cells2 = arr[cells]
        points2 = mesh.points[points_filter, :]

    out_mesh = meshio.Mesh(points=points2, cells={cell_type: cells2}, cell_data={"name_to_read": [cell_data2]})

    if prune_z:
        out_mesh.prune_z_0()
    return out_mesh

def create_text_with_holes_mesh(contours, bounding_box_or_radius, lc=2, circle=False, filename="", h=1):

    if MPI.COMM_WORLD.rank == 0 and len(sys.argv) == 1:
        gmsh.initialize()
        print(f"initialize gmsh")
        # gmsh.model.add("text_holes")
        lc *= h
        # center = gmsh.model.geo.addPoint(0, 0, 0, tag=123456789)

        # 1. Outer circle points and lines (approximated with 100 segments)
        circle_points = []
        circle_lines = []
        if circle:
            # 1. Outer circle points and lines (approximated with 100 segments)
            n_circle = 4
            center = gmsh.model.geo.addPoint(0, 0, 0, tag=123456789)
            for i in range(n_circle):
                angle = 2 * math.pi * i / n_circle
                x = bounding_box_or_radius * math.cos(angle)
                y = bounding_box_or_radius * math.sin(angle)
                circle_points.append(gmsh.model.geo.addPoint(x, y, 0, lc))
            for i in range(4):
                start = circle_points[i]
                end = circle_points[(i + 1) % 4]
                circle_lines.append(gmsh.model.geo.addCircleArc(start, center, end))
        else:
            circle_points.append(gmsh.model.geo.addPoint(bounding_box_or_radius[0], bounding_box_or_radius[1], 0, lc))
            circle_points.append(gmsh.model.geo.addPoint(bounding_box_or_radius[2], bounding_box_or_radius[1], 0, lc))
            circle_points.append(gmsh.model.geo.addPoint(bounding_box_or_radius[2], bounding_box_or_radius[3], 0, lc))
            circle_points.append(gmsh.model.geo.addPoint(bounding_box_or_radius[0], bounding_box_or_radius[3], 0, lc))
            for i in range(4):
                start = circle_points[i]
                end = circle_points[(i + 1) % 4]
                circle_lines.append(gmsh.model.geo.addLine(start, end))
        # Create circle line loop
        outer_loop = gmsh.model.geo.addCurveLoop(circle_lines)

        # 2. Create loops for each text contour (holes)
        hole_loops = []
        hole_curves = []
        hole_tags = []
        for contour in contours:
            _, line_tags = add_contour_points(contour, tag_start=0, h=h)
            hole_curves.extend(line_tags)
            hole_loop = gmsh.model.geo.addCurveLoop(line_tags)
            hole_loops.append(hole_loop)
            hole_tags.append(gmsh.model.geo.addPlaneSurface([hole_loop]))


        # 3. Create plane surface with holes (outer boundary minus holes)
        surface = gmsh.model.geo.addPlaneSurface([outer_loop] + hole_loops)

        # Synchronize CAD kernel with Gmsh model
        gmsh.model.geo.synchronize()

        # Add Physical Surface (give an integer tag and optional name)
        domain_tag = gmsh.model.addPhysicalGroup(2, [surface], Label.OUT_SCATTER)
        domain_scat_tag = gmsh.model.addPhysicalGroup(2, hole_tags, Label.IN_SCATTERER)
        gmsh.model.addPhysicalGroup(1, hole_curves, Label.INNER_BOUNDARY)
        gmsh.model.addPhysicalGroup(1, circle_lines, Label.OUTER_BOUNDARY)
        gmsh.model.setPhysicalName(2, domain_tag, "Domain")
        if MPI.COMM_WORLD.rank == 0:
            print("start generating mesh")
        # Specify the algorithm
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)

        # specify the constant mesh size
        constant_field = gmsh.model.mesh.field.add("Constant")
        gmsh.model.mesh.field.setNumber(constant_field, "VOut", h)
        gmsh.model.mesh.field.setAsBackgroundMesh(constant_field)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.optimize("Netgen")

        gmsh.write(f"{saveloc_loc}t1.msh")
        # mesh_from_file = meshio.read(f"{saveloc}t1.msh")
        # line_mesh = create_mesh(mesh_from_file, "line", prune_z=True)
        # meshio.write(f"{saveloc}facet_mesh_{filename}.xdmf", line_mesh)

        gmsh.finalize()

    MPI.COMM_WORLD.Barrier()

    saveloc_rank_zero = MPI.COMM_WORLD.bcast(saveloc_loc, root=0)

    functions.saveloc = saveloc_rank_zero

    if MPI.COMM_WORLD.rank == 0:
        print("finished generating mesh, start model to mesh")
    # Convert the model to a dolfinx mesh
    # mesh, ct, ft = model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
    if len(sys.argv) > 1:
        if MPI.COMM_WORLD.rank == 0:
            print("start loading mesh from arguments")
        a = io.gmshio.read_from_msh(sys.argv[1], MPI.COMM_WORLD, gdim=2)
        mesh, ct, ft = a[:3]
    else:
        if MPI.COMM_WORLD.rank == 0:
            print("start loading mesh just generated")
        a= io.gmshio.read_from_msh(f"{saveloc_rank_zero}t1.msh", MPI.COMM_WORLD, gdim=2)
        print(a)
        mesh, ct, ft = a[:3]


    return mesh, ct, ft


def remove_consecutive_duplicates(points):
    filtered_glyphs = []
    for glyph in points:
        filtered = []
        for pt in glyph:
            # if not filtered or pt != filtered[-1]:
            if pt not in filtered:
                filtered.append(pt)
            else:
                ...
                # if MPI.COMM_WORLD.rank == 0:
                #     print(f"removed: {pt}")
        filtered_glyphs.append(filtered)
    return filtered_glyphs

def rescale_contours(points, scaling=1.0):
    filtered_glyphs = []
    for glyph in points:
        filtered = []
        for pt in glyph:
            filtered.append((pt[0] * scaling, pt[1] * scaling))
        filtered_glyphs.append(filtered)
    return filtered_glyphs



def find_bounding_box(points):
    smallest_x = np.inf
    smallest_y = np.inf
    largest_x = -np.inf
    largest_y = -np.inf
    for glyph in points:
        for pt in glyph:
            smallest_x = min(smallest_x, pt[0])
            smallest_y = min(smallest_y, pt[1])
            largest_x = max(largest_x, pt[0])
            largest_y = max(largest_y, pt[1])
    return smallest_x, smallest_y, largest_x, largest_y


def generate_mesh(text, circle=False, h=1):
    font_path = "./stardos-stencil.regular.ttf"
    # font_path = "./palatinolinotype_roman.ttf"
    # text = """West
    # test"""
    # print(f"computing contours")
    contours = approximate_glyph_coords(font_path, text, steps_per_curve=3, line_spacing=0.7)
    # print(f"plotting glyphs")
    plot_combined_glyphs(contours)
    # print(f"removing duplicate nodes")
    contours2 = remove_consecutive_duplicates(contours)
    # print(f"rescaling contours")
    contours3 = rescale_contours(contours2, 1 / 300)
    # bounding_box = find_bounding_box(contours3)
    bounding_box = [-220, -140, 70, 30]

    maximal_radius = max(np.sqrt(bounding_box[0] ** 2 + bounding_box[1] ** 2),
                         np.sqrt(bounding_box[2] ** 2 + bounding_box[3] ** 2))
    if MPI.COMM_WORLD.rank == 0:
        print(f"maximal radius: {maximal_radius}")
    if MPI.COMM_WORLD.rank == 0:
        print(bounding_box)


    if circle:
        return create_text_with_holes_mesh(contours3, maximal_radius + 40, circle=True, filename="circle", h=h)
    else:
        scaling_factor = 0
        bounding_box = (bounding_box[0] - scaling_factor, bounding_box[1] - scaling_factor,
                    bounding_box[2] + scaling_factor, bounding_box[3] + scaling_factor)
        return create_text_with_holes_mesh(contours3, bounding_box, circle=False, filename="square", h=h)

if __name__ == "__main__":
    text = """Numerical Approaches to
Uncertainty Quantification
in PDEs with Parameterized Shapes"""
    mesh, cell_tags, facet_tags = generate_mesh(text, circle=True)
