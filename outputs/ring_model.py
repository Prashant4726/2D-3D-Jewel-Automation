import cadquery as cq
import math
import numpy as np
from cadquery import Vector

# ============================================================
# SPEC EXTRACTION
# ============================================================
inner_diameter = 18.0
inner_r = inner_diameter / 2.0  # 9.0
band_width = 2.5
thickness = 1.8
taper_ratio = 0.85
profile = "comfort_fit"

# Center stone
cs_present = True
cs_girdle = 8.0
cs_depth = 5.0
cs_seat_depth = 1.5
cs_table_pct = 57.0
cs_pavilion_angle = 40.75

# Prongs
prong_count = 6
prong_style = "claw"
prong_height_above = 3.5
prong_diameter = 1.0
prong_taper = True
prong_base_spread = 1.8
inward_tilt_deg = 10.0
seat_inset_mm = 0.3
stone_contact_level = "full"

# Side stones
side_present = True
side_stone_diam = 3.5
stones_per_side = 1
side_setting_depth = 1.0

# Head basket
head_height = 7.0
head_width = 9.5
has_gallery_rail = True
gallery_height_mm = 2.0
has_cutouts = True
head_overlap = 1.0

# Derived
outer_r = inner_r + thickness
shank_top_z = inner_r + thickness  # top of revolved shank
head_top_z = shank_top_z + head_height
girdle_r = cs_girdle / 2.0
table_diameter = cs_girdle * cs_table_pct / 100.0
table_r = table_diameter / 2.0
pavilion_height = girdle_r * math.tan(math.radians(cs_pavilion_angle))
crown_height = cs_depth - pavilion_height if cs_depth > pavilion_height else 1.2
stone_clearance = thickness * 0.03

# ============================================================
# STEP 1 - SHANK (comfort fit, revolved around Y axis)
# ============================================================
hw = band_width / 2.0
top_hw = hw * taper_ratio  # tapered top
comfort_bulge = thickness * 0.7

shank_profile = (
    cq.Workplane("XY")
    .moveTo(outer_r, -hw)
    .lineTo(outer_r, hw)
    .lineTo(outer_r - thickness, top_hw)
    .threePointArc(
        (outer_r - thickness - comfort_bulge, 0),
        (outer_r - thickness, -top_hw)
    )
    .close()
)

shank = shank_profile.revolve(360, (0, 0, 0), (0, 1, 0))

# ============================================================
# STEP 2 - CENTER STONE SEAT (void)
# ============================================================
seat_z = head_top_z - cs_seat_depth

# Seat cylinder
seat_cyl = (
    cq.Workplane("XY")
    .workplane(offset=seat_z)
    .circle(girdle_r)
    .extrude(cs_seat_depth)
)

# Pavilion cone (wide at seat_z, narrow tip down)
pavilion_cone_solid = cq.Solid.makeCone(0.15, girdle_r, pavilion_height)
pavilion_void = (
    cq.Workplane("XY")
    .add(pavilion_cone_solid)
    .translate((0, 0, seat_z - pavilion_height))
)

# Crown cone
crown_cone_solid = cq.Solid.makeCone(table_r, girdle_r, crown_height)
crown_void = (
    cq.Workplane("XY")
    .add(crown_cone_solid)
    .translate((0, 0, head_top_z))
)

stone_void = seat_cyl.union(pavilion_void).union(crown_void).clean()

# ============================================================
# FACETED CENTER STONE SOLID (preview)
# ============================================================
facet_count = 16
sc = stone_clearance

girdle_poly = (
    cq.Workplane("XY")
    .workplane(offset=seat_z)
    .polygon(facet_count, 2 * (girdle_r - sc))
)
girdle_poly_top = (
    cq.Workplane("XY")
    .workplane(offset=seat_z + 0.3)
    .polygon(facet_count, 2 * (girdle_r - sc))
)
table_poly = (
    cq.Workplane("XY")
    .workplane(offset=head_top_z + crown_height * 0.85)
    .polygon(facet_count, 2 * (table_r - sc))
)
culet_poly = (
    cq.Workplane("XY")
    .workplane(offset=seat_z - pavilion_height)
    .polygon(facet_count, 2 * max(0.12, 0.15))
)

crown_solid = (
    cq.Workplane("XY")
    .workplane(offset=seat_z + 0.3)
    .polygon(facet_count, 2 * (girdle_r - sc))
    .workplane(offset=crown_height * 0.85 + head_top_z - seat_z - 0.3)
    .polygon(facet_count, 2 * (table_r - sc))
    .loft()
)

pavilion_solid = (
    cq.Workplane("XY")
    .workplane(offset=seat_z - pavilion_height)
    .polygon(facet_count, 2 * max(0.12, 0.15))
    .workplane(offset=pavilion_height)
    .polygon(facet_count, 2 * (girdle_r - sc))
    .loft()
)

girdle_band = (
    cq.Workplane("XY")
    .workplane(offset=seat_z)
    .polygon(facet_count, 2 * (girdle_r - sc))
    .extrude(0.3)
)

stone_solid = pavilion_solid.union(girdle_band).union(crown_solid).clean()

# ============================================================
# STEP 3 - PRONGS (6 claw prongs for round stone)
# ============================================================
prong_angles = [0, 60, 120, 180, 240, 300]
prong_base_d = prong_base_spread
prong_tip_d = prong_diameter * 0.65
prong_total_h = prong_height_above + cs_seat_depth

z_base = shank_top_z + head_height - cs_seat_depth - seat_inset_mm * 0.5
base_r = girdle_r - seat_inset_mm - (prong_base_d * 0.45)
tip_r = base_r - max(prong_diameter * 0.35, 0.25)

# Extra overlap for "full" contact
contact_extra = 0.12 if stone_contact_level == "full" else 0.08
tip_r_final = tip_r - contact_extra

tilt_rad = math.radians(inward_tilt_deg)

all_prongs = None

for angle_deg in prong_angles:
    a_rad = math.radians(angle_deg)
    bx = base_r * math.cos(a_rad)
    by = base_r * math.sin(a_rad)
    bz = z_base

    tx = tip_r_final * math.cos(a_rad)
    ty = tip_r_final * math.sin(a_rad)
    tz = z_base + prong_total_h

    # Direction vector from base to tip
    dx = tx - bx
    dy = ty - by
    dz = tz - bz
    length = math.sqrt(dx * dx + dy * dy + dz * dz)

    # Build prong as a tapered cylinder along Z, then position
    prong_body = (
        cq.Workplane("XY")
        .circle(prong_base_d / 2.0)
        .workplane(offset=prong_total_h)
        .circle(prong_tip_d / 2.0)
        .loft()
    )

    # Claw tip: hemisphere tilted inward
    claw_sphere = cq.Workplane("XY").workplane(offset=prong_total_h).sphere(prong_diameter / 2.0 * 0.8)
    prong_body = prong_body.union(claw_sphere).clean()

    # Tilt prong inward by inward_tilt_degrees
    # Tilt axis is perpendicular to radial direction in XY plane
    # For angle a_rad, radial direction is (cos(a), sin(a))
    # Tilt axis is (-sin(a), cos(a), 0)
    # We rotate around base point
    tilt_axis_x = -math.sin(a_rad)
    tilt_axis_y = math.cos(a_rad)

    # Translate to base position, then tilt
    prong_body = prong_body.translate((bx, by, bz))

    # Apply tilt by rotating around base point
    prong_body = prong_body.rotate((bx, by, bz), (bx + tilt_axis_x, by + tilt_axis_y, bz), inward_tilt_deg)

    if all_prongs is None:
        all_prongs = prong_body
    else:
        all_prongs = all_prongs.union(prong_body).clean()

# ============================================================
# STEP 4 - SIDE STONES (three-stone: 1 per side)
# ============================================================
side_stone_r = side_stone_diam / 2.0
side_stone_offset_x = girdle_r + side_stone_diam * 0.65  # distance from center along X
side_stone_z = head_top_z - side_setting_depth

side_stones_solid = None
side_stone_voids = []
side_prongs_solid = None

for sign in [-1, 1]:
    sx = sign * side_stone_offset_x
    sy = 0
    sz = side_stone_z

    # Faceted side stone
    ss_facets = 12
    ss_girdle_r = side_stone_r - stone_clearance
    ss_table_r = ss_girdle_r * 0.55
    ss_pav_h = side_stone_r * 1.2
    ss_crown_h = side_stone_r * 0.4

    ss_pav = (
        cq.Workplane("XY")
        .workplane(offset=-ss_pav_h)
        .polygon(ss_facets, 2 * 0.1)
        .workplane(offset=ss_pav_h)
        .polygon(ss_facets, 2 * ss_girdle_r)
        .loft()
    )
    ss_crown = (
        cq.Workplane("XY")
        .polygon(ss_facets, 2 * ss_girdle_r)
        .workplane(offset=ss_crown_h)
        .polygon(ss_facets, 2 * ss_table_r)
        .loft()
    )
    ss_solid = ss_pav.union(ss_crown).clean().translate((sx, sy, sz))

    if side_stones_solid is None:
        side_stones_solid = ss_solid
    else:
        side_stones_solid = side_stones_solid.union(ss_solid).clean()

    # Void for side stone seat
    ss_void = (
        cq.Workplane("XY")
        .workplane(offset=sz - side_setting_depth * 0.3)
        .circle(side_stone_r + 0.05)
        .extrude(side_setting_depth + ss_crown_h + 0.5)
        .translate((sx, sy, 0))
    )
    side_stone_voids.append(ss_void)

    # Shared prongs for side stones (2 prongs per side stone)
    for sp_angle in [-90, 90]:
        sp_rad = math.radians(sp_angle)
        sp_bx = sx + (side_stone_r - 0.15) * math.cos(sp_rad)
        sp_by = sy + (side_stone_r - 0.15) * math.sin(sp_rad)
        sp_bz = sz - side_setting_depth * 0.3
        sp_h = side_setting_depth + ss_crown_h + 0.8

        sp_body = (
            cq.Workplane("XY")
            .circle(prong_diameter * 0.4)
            .workplane(offset=sp_h)
            .circle(prong_diameter * 0.3)
            .loft()
        )
        sp_tip = cq.Workplane("XY").workplane(offset=sp_h).sphere(prong_diameter * 0.35)
        sp_body = sp_body.union(sp_tip).clean().translate((sp_bx, sp_by, sp_bz))

        if side_prongs_solid is None:
            side_prongs_solid = sp_body
        else:
            side_prongs_solid = side_prongs_solid.union(sp_body).clean()

# ============================================================
# STEP 6 - HEAD BASKET (open basket with posts and rails)
# ============================================================
basket_bottom_z = shank_top_z - head_overlap
basket_height = head_height + head_overlap
basket_outer_r = head_width / 2.0
basket_inner_r = basket_outer_r - 0.8
basket_wall = 0.8

# 4 corner posts
post_angles = [45, 135, 225, 315]
post_r = basket_outer_r - basket_wall / 2.0
post_radius = basket_wall / 2.0

posts_solid = None
for pa_deg in post_angles:
    pa_rad = math.radians(pa_deg)
    px = post_r * math.cos(pa_rad)
    py = post_r * math.sin(pa_rad)

    post = (
        cq.Workplane("XY")
        .workplane(offset=basket_bottom_z)
        .center(px, py)
        .circle(post_radius)
        .extrude(basket_height)
    )
    if posts_solid is None:
        posts_solid = post
    else:
        posts_solid = posts_solid.union(post).clean()

# Upper rail (ring at top of basket)
upper_rail_z = head_top_z - cs_seat_depth - 0.3
upper_rail = (
    cq.Workplane("XY")
    .workplane(offset=upper_rail_z)
    .circle(basket_outer_r)
    .circle(basket_inner_r)
    .extrude(0.8)
)

# Lower rail / gallery rail
gallery_z = basket_bottom_z + gallery_height_mm
gallery_rail = (
    cq.Workplane("XY")
    .workplane(offset=gallery_z)
    .circle(basket_outer_r)
    .circle(basket_inner_r)
    .extrude(0.8)
)

# Base plate (thin ring at bottom for structural connection)
base_plate = (
    cq.Workplane("XY")
    .workplane(offset=basket_bottom_z)
    .circle(basket_outer_r)
    .circle(basket_inner_r)
    .extrude(0.6)
)

# Side stone platforms (extensions along X axis for side stones)
side_platform_len = side_stone_offset_x + side_stone_r + 0.5
side_platform_width = side_stone_diam + 1.0
side_platform_height = 1.2
side_platform_z = side_stone_z - side_setting_depth * 0.5

side_platform = (
    cq.Workplane("XY")
    .workplane(offset=side_platform_z)
    .box(side_platform_len * 2, side_platform_width, side_platform_height, centered=True)
)

# Combine basket
head_basket = posts_solid.union(upper_rail).clean()
head_basket = head_basket.union(gallery_rail).clean()
head_basket = head_basket.union(base_plate).clean()
head_basket = head_basket.union(side_platform).clean()

# ============================================================
# SHOULDERS (smooth spline-based bridges from shank to head)
# ============================================================
shoulder_profile_r = thickness * 0.35

for sign in [-1, 1]:
    # Path points in XZ plane, Y near 0
    p0_x = sign * (inner_r * 0.78)
    p0_z = shank_top_z - thickness * 0.12
    p1_x = sign * (head_width * 0.35)
    p1_z = shank_top_z + head_height * 0.25
    p2_x = sign * (head_width * 0.28)
    p2_z = shank_top_z + head_height * 0.55

    path = (
        cq.Workplane("XZ")
        .moveTo(p0_x, p0_z)
        .spline([(p1_x, p1_z), (p2_x, p2_z)], includeCurrent=True)
    )
    path_wire = path.val()

    shoulder = (
        cq.Workplane("XY")
        .workplane(offset=p0_z)
        .center(p0_x, 0)
        .circle(shoulder_profile_r)
        .sweep(cq.Workplane("XZ").add(path_wire))
    )

    head_basket = head_basket.union(shoulder).clean()

# Cut stone void from basket
head_basket = head_basket.cut(stone_void).clean()

# Cut side stone voids
for sv in side_stone_voids:
    head_basket = head_basket.cut(sv).clean()

# Cutouts in basket (horizontal windows between posts)
if has_cutouts:
    for cut_angle in [0, 90, 180, 270]:
        ca_rad = math.radians(cut_angle)
        cx = (basket_outer_r + 0.5) * math.cos(ca_rad)
        cy = (basket_outer_r + 0.5) * math.sin(ca_rad)
        cutout_z = gallery_z + 0.8 + 0.2
        cutout_h = upper_rail_z - cutout_z - 0.2
        if cutout_h > 0.5:
            cutout_box = (
                cq.Workplane("XY")
                .workplane(offset=cutout_z)
                .center(cx, cy)
                .rect(2.5, 2.5)
                .extrude(cutout_h)
            )
            head_basket = head_basket.cut(cutout_box).clean()

# ============================================================
# STEP 7 - BOOLEAN ASSEMBLY
# ============================================================
metal = shank.union(head_basket).clean()
metal = metal.union(all_prongs).clean()

if side_prongs_solid is not None:
    metal = metal.union(side_prongs_solid).clean()

# Enforce single connected metal body
solids = metal.solids().vals()
if len(solids) > 1:
    solids = sorted(solids, key=lambda s: s.Volume(), reverse=True)
    main = cq.Workplane("XY").add(solids[0])
    for s in solids[1:]:
        candidate = main.union(cq.Workplane("XY").add(s)).clean()
        main = candidate
    metal = main.clean()

# Add visible stones
ring = metal
if stone_solid is not None:
    ring = ring.union(stone_solid).clean()
if side_stones_solid is not None:
    ring = ring.union(side_stones_solid).clean()

# Clean up any remaining fragments
ring_solids = ring.solids().vals()
if len(ring_solids) > 1:
    ring_solids = sorted(ring_solids, key=lambda s: s.Volume(), reverse=True)
    base = cq.Workplane("XY").add(ring_solids[0])
    for s in ring_solids[1:]:
        merged = base.union(cq.Workplane("XY").add(s)).clean()
        base = merged
    ring = base.clean()

ring = ring.clean()

# ============================================================
# STEP 8 - EXPORT
# ============================================================
cq.exporters.export(ring, "outputs/ring.stl")
cq.exporters.export(ring, "outputs/ring.step")
print("Exported ring.stl and ring.step")