"""
Generates 3D-printable, self-standing, camera-optimized street signs
(STOP, LEFT, RIGHT) for the 4WD ESP32 + ESP32-CAM AI Obstacle-Avoiding Car.

Outputs into `street_signs/`:
  1. Zero-support print-flat STLs (sign + integrated post, raised +2.0mm text/arrow for filament swap):
       - stl/sign_STOP_print_flat.stl
       - stl/sign_LEFT_print_flat.stl
       - stl/sign_RIGHT_print_flat.stl
       - stl/stand_base_universal.stl        (print 3x; 0.25mm FDM clearance snap-fit socket)
  2. One-piece standing upright STLs (for reference or tree-support printing):
       - stl/assembled_STOP_upright.stl
       - stl/assembled_LEFT_upright.stl
       - stl/assembled_RIGHT_upright.stl
  3. Full-color PBR 3D Showcase GLB (all 3 signs standing side-by-side):
       - street_signs_showcase.glb
  4. High-contrast 300-DPI printable 1:1 color decals + A4/Letter PDF:
       - printable_2d/STOP_115mm.png
       - printable_2d/LEFT_115mm.png
       - printable_2d/RIGHT_115mm.png
       - printable_2d/street_signs_1to1_color_sheet.pdf
"""

import math
from pathlib import Path
import numpy as np
import shapely.geometry as sg
import shapely.ops as sops
import shapely.affinity as saff
import trimesh
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
STL_DIR = ROOT / "stl"
PRINT2D_DIR = ROOT / "printable_2d"
STL_DIR.mkdir(parents=True, exist_ok=True)
PRINT2D_DIR.mkdir(parents=True, exist_ok=True)

# ===================== Parametric Engineering Dimensions (mm) =====================
SIGN_SIZE = 115.0         # 115 x 115 mm big signboard face (highly visible to OV2640 at 25 cm)
SIGN_CENTER_Y = 132.0     # 132 mm above floor -> centered for ESP32-CAM (142mm) & HC-SR04 (95mm)
BOARD_THICK = 4.0         # Rigid backplate thickness (Z = 0..4 mm when flat)
EMBOSS_H = 2.0            # Raised graphics height (Z = 4..6 mm -> easy filament swap at 4.2 mm!)

POST_W = 18.0             # Sturdy vertical post width
POST_THICK = 6.0          # Flat-backed post thickness (Z = 0..6 mm)
TENON_DEPTH = 16.0        # Snap-fit insertion depth into base socket
FDM_CLEARANCE = 0.25      # 0.25 mm clearance per side for snug FDM fit

BASE_W = 112.0            # Wide self-standing weighted foot width
BASE_D = 78.0             # Front-to-back stability depth
BASE_H = 10.0             # Solid base slab thickness
COLLAR_H = 18.0           # Reinforced socket collar rising above base slab (total socket = 24 mm)


def regular_octagon(flat_to_flat: float) -> sg.Polygon:
    """Regular octagon with flat horizontal/vertical top, bottom, left, right edges."""
    r_in = flat_to_flat / 2.0
    r_out = r_in / math.cos(math.pi / 8.0)
    pts = []
    for k in range(8):
        ang = math.radians(22.5 + k * 45.0)
        pts.append((r_out * math.cos(ang), r_out * math.sin(ang)))
    return sg.Polygon(pts)


def rounded_square(size: float, radius: float) -> sg.Polygon:
    half = size / 2.0 - radius
    return sg.box(-half, -half, half, half).buffer(radius, quad_segs=16)


def circle_poly(diameter: float) -> sg.Polygon:
    return sg.Point(0, 0).buffer(diameter / 2.0, resolution=48)


def text_to_shapely(text: str, target_width: float, target_y: float = 0.0) -> sg.base.BaseGeometry:
    """Converts bold sans-serif text into clean Shapely polygons (preserving inner holes like O, P)."""
    fp = FontProperties(family="DejaVu Sans", weight="bold")
    tp = TextPath((0, 0), text, size=100.0, prop=fp)
    polys_raw = tp.to_polygons()

    # Classify outer rings vs holes by area & containment
    ring_polys = []
    for p in polys_raw:
        if len(p) >= 3:
            poly = sg.Polygon(p).buffer(0)
            if not poly.is_empty and poly.area > 1.0:
                ring_polys.append(poly)

    # Sort largest area first; subtract holes contained inside larger polygons
    ring_polys.sort(key=lambda g: g.area, reverse=True)
    result = sg.GeometryCollection()
    acc = None
    for p in ring_polys:
        if acc is None:
            acc = p
        else:
            # If p is mostly inside acc, it's a hole -> difference; otherwise union
            inter = acc.intersection(p)
            if inter.area > 0.85 * p.area:
                acc = acc.difference(p)
            else:
                acc = acc.union(p)

    if acc is None or acc.is_empty:
        raise ValueError(f"Failed to build polygons for text: {text}")

    minx, miny, maxx, maxy = acc.bounds
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0
    scale = target_width / (maxx - minx)
    acc = saff.translate(acc, -cx, -cy)
    acc = saff.scale(acc, xfact=scale, yfact=scale, origin=(0, 0))
    acc = saff.translate(acc, 0.0, target_y)
    return acc.buffer(0)


def arrow_polygon(direction: str = "LEFT", width: float = 68.0, height: float = 54.0, y_offset: float = 10.0) -> sg.Polygon:
    """Clean, ultra-bold MUTCD-style directional arrow polygon pointing LEFT or RIGHT."""
    hw = width / 2.0
    hh = height / 2.0
    shaft_h = height * 0.34
    head_x = -hw + width * 0.44  # Neck of arrow head when pointing LEFT

    pts_left = [
        (-hw, 0.0),               # Sharp bold tip
        (head_x, hh),             # Top wing
        (head_x + 9.0, hh),       # Flat chamfered wing back
        (head_x - 3.5, shaft_h / 2.0),
        (hw, shaft_h / 2.0),      # Tail top
        (hw, -shaft_h / 2.0),     # Tail bottom
        (head_x - 3.5, -shaft_h / 2.0),
        (head_x + 9.0, -hh),
        (head_x, -hh),            # Bottom wing
    ]
    poly = sg.Polygon(pts_left).buffer(1.4, join_style=2)  # Slight clean corner fillet
    if direction.upper() == "RIGHT":
        poly = saff.scale(poly, xfact=-1.0, yfact=1.0, origin=(0, 0))
    return saff.translate(poly, 0.0, y_offset)


def extrude_geom(geom: sg.base.BaseGeometry, height: float, z_offset: float = 0.0) -> trimesh.Trimesh:
    """Extrudes any Shapely Polygon or MultiPolygon into a watertight Trimesh."""
    if geom.is_empty:
        return trimesh.Trimesh()
    geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    meshes = []
    for g in geoms:
        if isinstance(g, sg.Polygon) and g.area > 0.05:
            m = trimesh.creation.extrude_polygon(g, height=height, engine="earcut")
            if z_offset != 0.0:
                m.apply_translation([0.0, 0.0, z_offset])
            meshes.append(m)
    if not meshes:
        return trimesh.Trimesh()
    if len(meshes) == 1:
        return meshes[0]
    return trimesh.boolean.union(meshes, engine="manifold")


def build_sign_spec(kind: str):
    """Returns (board_poly, raised_graphics_geom, base_rgba, raised_rgba) in centered 2D coords."""
    if kind == "STOP":
        outer = regular_octagon(SIGN_SIZE)
        border = outer.buffer(-2.2).difference(outer.buffer(-6.8))
        letters = text_to_shapely("STOP", target_width=82.0, target_y=0.0)
        raised = border.union(letters)
        return outer, raised, [208, 28, 36, 255], [248, 250, 252, 255]

    elif kind == "LEFT":
        outer = rounded_square(SIGN_SIZE, radius=12.0)
        border = outer.buffer(-2.6).difference(outer.buffer(-6.8))
        arrow = arrow_polygon("LEFT", width=74.0, height=48.0, y_offset=14.0)
        label = text_to_shapely("LEFT", target_width=56.0, target_y=-26.0)
        raised = border.union(arrow).union(label)
        return outer, raised, [16, 98, 204, 255], [248, 250, 252, 255]

    elif kind == "RIGHT":
        outer = rounded_square(SIGN_SIZE, radius=12.0)
        border = outer.buffer(-2.6).difference(outer.buffer(-6.8))
        arrow = arrow_polygon("RIGHT", width=74.0, height=48.0, y_offset=14.0)
        label = text_to_shapely("RIGHT", target_width=64.0, target_y=-26.0)
        raised = border.union(arrow).union(label)
        return outer, raised, [16, 98, 204, 255], [248, 250, 252, 255]

    raise ValueError(kind)


def build_sign_print_flat(kind: str):
    """
    Builds the zero-support print-flat sign + integrated post (lies flat in XY plane, Z=0 on bed).
    Returns:
      - combined_watertight_stl: single manifold mesh (Z = 0..6 mm)
      - color_parts: list of (trimesh, rgba) for multi-color GLB showcase
    """
    board_poly, raised_geom, base_rgba, raised_rgba = build_sign_spec(kind)

    # Shift sign board center to Y = SIGN_CENTER_Y so bottom of tenon sits at Y = BASE_H - 4.0 = 6.0 mm
    board_y = saff.translate(board_poly, 0.0, SIGN_CENTER_Y)
    raised_y = saff.translate(raised_geom, 0.0, SIGN_CENTER_Y)

    # Integrated post spans from bottom of tenon (Y = 6.0) up into behind-board spine (Y = SIGN_CENTER_Y)
    # Tapered bottom tip for easy insertion into the base socket
    post_y0 = 6.0
    post_y1 = SIGN_CENTER_Y + 8.0
    post_poly = sg.Polygon([
        (-POST_W / 2.0 + 1.0, post_y0),
        (POST_W / 2.0 - 1.0, post_y0),
        (POST_W / 2.0, post_y0 + 3.0),
        (POST_W / 2.0, post_y1),
        (-POST_W / 2.0, post_y1),
        (-POST_W / 2.0, post_y0 + 3.0),
    ])

    # Small triangular gusset shoulders where post meets bottom of signboard for rigidity
    board_bot_y = SIGN_CENTER_Y - SIGN_SIZE / 2.0
    shoulder_poly = sg.Polygon([
        (-POST_W / 2.0 - 9.0, board_bot_y + 8.0),
        (POST_W / 2.0 + 9.0, board_bot_y + 8.0),
        (POST_W / 2.0, board_bot_y - 10.0),
        (-POST_W / 2.0, board_bot_y - 10.0),
    ])

    # Backplate + post base (Z = 0 .. BOARD_THICK)
    body_2d = board_y.union(post_poly).union(shoulder_poly)
    mesh_board = extrude_geom(body_2d, height=BOARD_THICK, z_offset=0.0)

    # Post extra reinforcement rib on front below the signboard (Z = BOARD_THICK .. POST_THICK)
    # Stops cleanly below signboard bottom so it never interferes with sign graphics
    post_rib_2d = post_poly.intersection(sg.box(-POST_W, post_y0, POST_W, board_bot_y - 2.0))
    mesh_post_rib = extrude_geom(post_rib_2d, height=POST_THICK - BOARD_THICK, z_offset=BOARD_THICK)

    # Raised 3D typography + border + arrow (Z = BOARD_THICK .. BOARD_THICK + EMBOSS_H)
    mesh_raised = extrude_geom(raised_y, height=EMBOSS_H, z_offset=BOARD_THICK)

    # Exact manifold boolean union for watertight 3D printing
    # Overlap slightly (-0.05 mm) so manifold union has zero coplanar ambiguity
    mesh_raised_union = extrude_geom(raised_y, height=EMBOSS_H + 0.08, z_offset=BOARD_THICK - 0.08)
    mesh_rib_union = extrude_geom(post_rib_2d, height=(POST_THICK - BOARD_THICK) + 0.08, z_offset=BOARD_THICK - 0.08)
    combined = trimesh.boolean.union([mesh_board, mesh_rib_union, mesh_raised_union], engine="manifold")

    # Also build separate clean colored parts for the GLB showcase
    mesh_post_only = extrude_geom(
        post_poly.difference(board_y), height=POST_THICK, z_offset=0.0
    )
    mesh_board_only = extrude_geom(board_y, height=BOARD_THICK, z_offset=0.0)
    color_parts = [
        (mesh_board_only, base_rgba),
        (mesh_raised, raised_rgba),
        (mesh_post_only, [52, 58, 68, 255]),
    ]
    return combined, color_parts


def build_universal_stand_base() -> trimesh.Trimesh:
    """
    Weighted self-standing pedestal base (prints flat with Z=0 on bed, zero supports).
    In base coordinates: X = width (112mm), Y = front/back depth (78mm), Z = height (0..28mm).
    Mortise socket is centered at X=0, Y=0, spanning Z = 6.0 .. 28.0 mm.
    """
    # Chamfered rectangular pedestal footprint
    foot_2d = rounded_square(BASE_W, radius=10.0)
    # Scale Y to BASE_D
    foot_2d = saff.scale(foot_2d, xfact=1.0, yfact=BASE_D / BASE_W, origin=(0, 0))
    mesh_foot = extrude_geom(foot_2d, height=BASE_H, z_offset=0.0)

    # Upper stepped collar around the socket (34 x 22 mm with rounded corners)
    collar_2d = sg.box(-17.0, -11.0, 17.0, 11.0).buffer(4.0, quad_segs=12)
    mesh_collar = extrude_geom(collar_2d, height=COLLAR_H + 1.0, z_offset=BASE_H - 1.0)

    # Front & back stiffening buttress ribs along Y
    rib_2d = sg.box(-6.0, -BASE_D * 0.42, 6.0, BASE_D * 0.42).buffer(1.5, quad_segs=8)
    mesh_rib = extrude_geom(rib_2d, height=COLLAR_H * 0.55 + 1.0, z_offset=BASE_H - 1.0)

    solid_base = trimesh.boolean.union([mesh_foot, mesh_collar, mesh_rib], engine="manifold")

    # Precision mortise socket matching the post (POST_W x POST_THICK) + 0.25 mm FDM clearance per side
    sock_w = POST_W + 2.0 * FDM_CLEARANCE
    sock_d = POST_THICK + 2.0 * FDM_CLEARANCE
    socket_2d = sg.box(-sock_w / 2.0, -sock_d / 2.0, sock_w / 2.0, sock_d / 2.0)
    socket_cutter = extrude_geom(socket_2d, height=COLLAR_H + 8.0, z_offset=BASE_H - 4.0)

    final_base = trimesh.boolean.difference([solid_base, socket_cutter], engine="manifold")
    return final_base


def stand_upright_transform(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Rotates a flat-printed sign (XY plane, Z=0..6mm) upright so it stands on Z=0 facing +Y (Z-up)."""
    m = mesh.copy()
    # Center thickness around Z=0 first (post thickness = POST_THICK -> center at Z = POST_THICK/2)
    m.apply_translation([0.0, 0.0, -POST_THICK / 2.0])
    # Rotate +90 deg around X: (x, y, z) -> (x, -z, y), so Y_height becomes +Z_up and +Z_front becomes -Y_front
    # Rotate around Z by 180 deg so front faces +Y (or keep front facing +Y via rotX(+90) then rotZ(180))
    rot_x = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0])
    rot_z = trimesh.transformations.rotation_matrix(math.pi, [0, 0, 1])
    m.apply_transform(rot_x)
    # Wait: with rotX(+pi/2), (x, y, z) -> (x, -z, y):
    #   +X stays +X (so LEFT arrow still points -X when viewed from -Y!), +Y becomes +Z (up), +Z (front) becomes -Y!
    #   Viewing from -Y looking toward +Y: right is +X, left is -X -> wait: if facing -Y, viewer's left is +X!
    #   To keep viewer's left = -X when looking at the front face, front face must face +Y? No:
    #   Looking from +Z toward -Z (standard XY plane): +X is right, -X is left, +Y is up.
    #   When we rotate by rotX(+pi/2): (x, y, z) -> (x, -z, y). Viewer standing at -Y looking toward +Y sees:
    #   Up = +Z, Right = +X, Left = -X! Let's verify: cross(forward=+Y, up=+Z) = +X (Right!). YES!
    #   So rotX(+pi/2) ALONE puts the sign standing upright (+Z up), facing -Y, with LEFT pointing -X (viewer's left) and STOP reading left-to-right!
    return m


def generate_printable_2d_decals():
    """Generates 300-DPI 1:1 (115x115 mm) color sign face PNGs + a ready-to-print A4 PDF sheet."""
    dpi = 300
    px_per_mm = dpi / 25.4
    img_px = int(round(SIGN_SIZE * px_per_mm)) + 40  # small white cut margin
    cx = cy = img_px / 2.0

    def poly_to_px(geom):
        geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        out = []
        for g in geoms:
            if isinstance(g, sg.Polygon):
                ext = [(cx + x * px_per_mm, cy - y * px_per_mm) for x, y in g.exterior.coords]
                holes = [
                    [(cx + x * px_per_mm, cy - y * px_per_mm) for x, y in intr.coords]
                    for intr in g.interiors
                ]
                out.append((ext, holes))
        return out

    sign_imgs = {}
    for kind in ("STOP", "LEFT", "RIGHT"):
        board_poly, raised_geom, base_rgba, raised_rgba = build_sign_spec(kind)
        im = Image.new("RGB", (img_px, img_px), (255, 255, 255))
        draw = ImageDraw.Draw(im)

        # Draw base board polygon
        for ext, _ in poly_to_px(board_poly):
            draw.polygon(ext, fill=tuple(base_rgba[:3]), outline=(30, 30, 30))

        # Draw white border, arrow, and typography (filling holes back with base color!)
        for ext, holes in poly_to_px(raised_geom):
            draw.polygon(ext, fill=tuple(raised_rgba[:3]))
            for h in holes:
                draw.polygon(h, fill=tuple(base_rgba[:3]))

        out_png = PRINT2D_DIR / f"{kind}_115mm_300dpi.png"
        im.save(out_png, dpi=(dpi, dpi))
        sign_imgs[kind] = im
        print(f"[2D ] Saved {out_png.name} ({img_px}x{img_px} px @ 300 DPI = {SIGN_SIZE}mm)")

    # Compose A4 300-DPI print sheet (210 x 297 mm -> 2480 x 3508 px) with all 3 signs 1:1
    a4_w, a4_h = int(round(210 * px_per_mm)), int(round(297 * px_per_mm))
    page1 = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))
    d1 = ImageDraw.Draw(page1)

    # Fit STOP + LEFT on Page 1, RIGHT + calibration ruler on Page 2 (exact 1:1 115mm scale!)
    page1.paste(sign_imgs["STOP"], ((a4_w - img_px) // 2, 180))
    page1.paste(sign_imgs["LEFT"], ((a4_w - img_px) // 2, 180 + img_px + 180))

    page2 = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))
    d2 = ImageDraw.Draw(page2)
    page2.paste(sign_imgs["RIGHT"], ((a4_w - img_px) // 2, 180))

    # Draw 100 mm calibration scale bar on Page 2 so user can confirm 100% print scale
    bar_x0 = (a4_w - int(round(100 * px_per_mm))) // 2
    bar_y0 = 180 + img_px + 260
    bar_x1 = bar_x0 + int(round(100 * px_per_mm))
    d2.rectangle([bar_x0, bar_y0, bar_x1, bar_y0 + 36], fill=(20, 24, 32))
    d2.text((bar_x0, bar_y0 + 52), "100 mm SCALE CHECK (Print at 100% / Actual Size)  |  Sign face = 115 x 115 mm", fill=(30, 30, 30))

    pdf_path = PRINT2D_DIR / "street_signs_1to1_color_sheet.pdf"
    page1.save(pdf_path, "PDF", resolution=dpi, save_all=True, append_images=[page2])
    print(f"[PDF] Saved 2-page 1:1 A4 PDF -> {pdf_path.name}")


def main():
    print("Building universal weighted self-standing base...")
    base_mesh = build_universal_stand_base()
    base_stl = STL_DIR / "stand_base_universal.stl"
    base_mesh.export(base_stl)
    print(
        f"[STL] {base_stl.name} | watertight={base_mesh.is_watertight} | "
        f"vol={base_mesh.volume/1000:.1f} cm3 | dims={np.round(base_mesh.extents, 1).tolist()} mm"
    )

    showcase_scene = trimesh.Scene()
    x_positions = {"STOP": -160.0, "LEFT": 0.0, "RIGHT": 160.0}

    for kind in ("STOP", "LEFT", "RIGHT"):
        print(f"Building {kind} sign...")
        flat_mesh, color_parts = build_sign_print_flat(kind)
        flat_stl = STL_DIR / f"sign_{kind}_print_flat.stl"
        flat_mesh.export(flat_stl)
        print(
            f"[STL] {flat_stl.name} | watertight={flat_mesh.is_watertight} | "
            f"vol={flat_mesh.volume/1000:.1f} cm3 | dims={np.round(flat_mesh.extents, 1).tolist()} mm"
        )

        # Build one-piece upright assembled STL (sign fused solidly into base)
        upright_sign = stand_upright_transform(flat_mesh)
        assembled = trimesh.boolean.union([base_mesh, upright_sign], engine="manifold")
        asm_stl = STL_DIR / f"assembled_{kind}_upright.stl"
        assembled.export(asm_stl)
        print(
            f"[STL] {asm_stl.name} | watertight={assembled.is_watertight} | "
            f"vol={assembled.volume/1000:.1f} cm3 | dims={np.round(assembled.extents, 1).tolist()} mm"
        )

        # Add full-color standing assembly to GLB showcase (rotated to Y-up for Three.js/GemCAD viewer)
        x_off = x_positions[kind]
        z_to_y = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1, 0, 0])

        base_colored = base_mesh.copy()
        base_colored.visual = trimesh.visual.ColorVisuals(base_colored, face_colors=[30, 34, 42, 255])
        base_colored.apply_translation([x_off, 0.0, 0.0])
        base_colored.apply_transform(z_to_y)
        showcase_scene.add_geometry(base_colored, node_name=f"{kind}_base")

        for p_idx, (part_m, rgba) in enumerate(color_parts):
            pm = stand_upright_transform(part_m)
            pm.visual = trimesh.visual.ColorVisuals(pm, face_colors=rgba)
            pm.apply_translation([x_off, 0.0, 0.0])
            pm.apply_transform(z_to_y)
            showcase_scene.add_geometry(pm, node_name=f"{kind}_part_{p_idx}")

    glb_path = ROOT / "street_signs_showcase.glb"
    showcase_scene.export(glb_path)
    print(f"[GLB] Saved full-color 3D showcase -> {glb_path.name} ({glb_path.stat().st_size/1024:.1f} KB)")

    generate_printable_2d_decals()
    print("ALL STREET SIGNS GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
