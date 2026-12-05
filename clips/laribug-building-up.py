"""Clip config: laribug, "building up" stream, the two-turn shoulder-hoop loop at 3:20:00.

Everything that is particular to this clip and this emote lives here; the code is in ../make_toon_hoop.py,
../measure.py and ../toonlib.py. Copy this file to start a new clip (see the steps in ../measure.py).

Coordinates are video pixels (1920x1080). Frame numbers are 0-based.
"""

# ---------------------------------------------------------------- source and output (paths relative to this file)
VIDEO = "../../lari/26 07 25 laribug - building up (2026).mp4"
CLIP_START = 12000            # seconds into the recording (3:20:00)
FRAME_STEP = 2                # every second frame from there: the same frames as laribug-hoop-dark.gif
NF = 56                       # frames in the loop; the frame after the last matches the first
FRAME_MS = 80                 # as laribug-hoop-dark.gif
OUT_DIR = "../../lari"
OUT_STEM = "laribug-hoop-toon-v1"
FRAMES_DIR = "laribug-frames-toon-v1"

# ---------------------------------------------------------------- framing
MATTE_CROP = (150, -259, 1440)  # cut her out of a 1440-wide window: left edge at frame 0, how far it moves over the loop, width
VIEW = 1200                   # side of the square view. Its bottom edge is the bottom of the video, where she is cut off
VIEW_X0 = 350.0               # left edge of the view at frame 0
VIEW_DRIFT = -314.0           # she walks this far (left) over the loop; the view follows so the loop closes

# ---------------------------------------------------------------- the hoop
HOOP_RADIUS = (420, 600)      # the hoop's half-length is somewhere in this range in every frame (it is ~1000 px across)
HOOP_SCALE = 0.85             # wider than the view at full size, so it is drawn a little smaller about her chest
# hand estimates for the frames where the automatic fit went wrong (motion blur, hoop edge-on), read off the
# gridded review sheets: centre x, y, half-length, half-width, angle of the long axis in DEGREES.
# measure.py refines each against the footage and keeps it close to the estimate.
HOOP_HINTS = {
    0: (1155, 636, 462, 60, 10), 4: (786, 620, 435, 55, -5), 5: (1155, 640, 425, 40, 17), 8: (750, 690, 505, 135, -13),
    9: (684, 618, 440, 90, -11), 11: (963, 570, 450, 15, 6), 12: (1080, 648, 457, 170, 13.7), 25: (1011, 565, 421, 75, 9),
    26: (1050, 660, 465, 30, 21), 32: (1080, 705, 430, 200, 12), 33: (990, 810, 465, 320, 15), 48: (600, 880, 500, 380, 15),
    49: (330, 760, 485, 360, 0), 51: (744, 666, 430, 130, 3), 52: (840, 790, 440, 300, 15), 53: (750, 870, 480, 300, 10),
}
# the result, one ellipse per frame: centre x, centre y, half-length, half-width, angle of the long axis in RADIANS.
# These are the numbers the emote is drawn from. They came from an earlier version of "measure.py hoop" (which masked
# her out with the cut-out GIF instead of the matte), so a fresh run gives slightly different ones.
HOOP = [
    (1140.9, 638.0, 458.4, 58.6, 0.173), (1120.9, 742.9, 518.6, 172.5, 3.400), (728.9, 822.3, 541.6, 270.3, 3.100),
    (657.6, 678.9, 466.2, 159.4, 3.000), (773.0, 615.2, 432.9, 62.8, -0.096), (1159.3, 616.4, 428.5, 4.8, 0.319),
    (1288.4, 742.8, 483.9, 99.9, 3.500), (950.4, 761.7, 517.0, 249.7, 3.300), (733.3, 669.8, 494.4, 171.8, -0.157),
    (684.4, 599.3, 437.3, 86.4, -0.175), (902.4, 548.8, 440.7, 3.0, 3.100), (970.1, 566.0, 425.9, 9.8, 0.110),
    (1070.6, 674.8, 454.4, 140.2, 0.298), (940.5, 741.1, 501.0, 268.2, 3.400), (739.3, 700.7, 491.8, 312.3, 3.100),
    (682.9, 461.4, 418.8, 76.4, 3.000), (856.0, 420.0, 428.4, 51.8, 3.200), (1082.8, 465.3, 394.3, 91.5, 3.400),
    (1237.2, 555.1, 432.2, 131.6, 3.500), (1258.0, 686.7, 468.7, 201.5, 3.600), (994.5, 792.7, 492.0, 345.4, 3.600),
    (734.9, 792.2, 499.2, 413.4, 3.200), (566.1, 627.2, 466.3, 258.1, 2.900), (632.6, 549.9, 444.3, 169.9, 3.000),
    (753.7, 506.8, 422.8, 122.0, 3.100), (1006.4, 559.6, 426.9, 61.5, 0.093), (1088.5, 586.2, 431.1, 4.6, 0.367),
    (956.9, 884.6, 462.5, 259.0, 3.700), (723.8, 846.8, 465.7, 382.4, 3.400), (645.7, 747.1, 442.9, 318.8, 3.000),
    (784.6, 579.0, 429.8, 100.4, 2.800), (919.3, 585.2, 395.9, 40.8, 3.200), (1088.7, 728.3, 429.5, 164.5, 0.290),
    (1000.0, 821.2, 473.7, 259.8, 0.260), (629.9, 814.1, 498.6, 345.4, 2.700), (536.0, 657.5, 462.4, 206.4, 2.900),
    (623.5, 529.8, 432.2, 118.0, 3.000), (819.5, 465.0, 411.5, 59.2, 3.200), (1019.5, 560.7, 431.8, 130.4, 3.500),
    (1067.2, 751.4, 471.4, 264.6, 3.700), (888.7, 861.4, 512.4, 407.5, 3.600), (656.2, 918.5, 563.1, 536.3, 3.100),
    (384.1, 725.6, 503.0, 364.9, 2.600), (371.2, 590.4, 508.9, 228.6, 2.700), (515.8, 453.2, 431.1, 115.2, 3.100),
    (666.7, 444.7, 439.5, 116.6, 3.300), (782.8, 525.7, 457.2, 172.9, 3.400), (798.5, 740.2, 486.4, 302.5, 3.500),
    (607.7, 868.2, 507.3, 393.7, 0.236), (316.3, 777.5, 490.9, 384.9, -0.054), (463.7, 645.6, 480.7, 241.7, 3.000),
    (741.4, 658.3, 429.9, 129.4, 0.068), (858.1, 846.5, 456.5, 250.3, 0.305), (732.1, 921.0, 488.4, 295.1, 0.176),
    (411.8, 867.5, 564.9, 289.6, 2.800), (436.1, 807.4, 565.4, 258.4, 2.800),
]

# ---------------------------------------------------------------- her head and hair
# head on every second frame (one past the end too): centre x, y and the radius inside which dark pixels are hair
# rather than her top. Frames in between are interpolated.
HEADS = {0: (952, 262, 150), 2: (962, 268, 150), 4: (962, 270, 150), 6: (915, 270, 150), 8: (900, 275, 150),
         10: (905, 290, 150), 12: (897, 270, 150), 14: (862, 268, 150), 16: (1000, 325, 135), 18: (1058, 517, 112),
         20: (1022, 525, 108), 22: (1018, 495, 108), 24: (1045, 520, 110), 26: (1065, 525, 112), 28: (1040, 410, 125),
         30: (870, 345, 145), 32: (835, 285, 150), 34: (825, 280, 150), 36: (765, 300, 150), 38: (820, 455, 120),
         40: (775, 380, 105), 42: (895, 470, 110), 44: (850, 435, 125), 46: (800, 340, 140), 48: (680, 320, 150),
         50: (560, 275, 150), 52: (560, 270, 150), 54: (608, 262, 150), 56: (645, 300, 150)}
# her ponytail whipping out behind her at the end of the last turn, too motion-blurred to tell from skin by colour:
# frame -> centre x, y, radius of a circle inside which everything is hair
HAIR_PATCHES = {49: (235, 330, 110), 50: (335, 305, 105), 51: (330, 280, 80)}

# ---------------------------------------------------------------- colours of the footage
# colour clusters of her pixels (Lab, OpenCV 8-bit), k-means over the whole loop, sorted dark to light:
# 0 black (top, dark hair, skirt shadow)  1 skirt blue  2 hair brown  3-5 skin in shade (4 is also the hoop's grey)  6-8 lit skin
CENTERS = [(13, 130, 125), (35, 160, 83), (49, 129, 135), (100, 136, 135), (137, 121, 131),
           (140, 150, 150), (177, 155, 153), (180, 171, 99), (234, 128, 128)]
# which cluster is which. dark: her top (and anything else black). skirt, hair: their own colours.
# The *_from ones mean "this cluster and every lighter one": shade_from skin of any kind, flesh_from skin too
# warm to be the grey hoop, lit_from skin in the light.
CLUSTERS = dict(dark=0, skirt=1, hair=2, shade_from=3, flesh_from=5, lit_from=6)

# ---------------------------------------------------------------- the look
# lbnothing's palette and Gwen's (Total Drama Island): blue-black hair with teal ends, teal lips, pale skin,
# black top, midnight-teal skirt. Anything left out falls back to the defaults in make_toon_hoop.py.
PALETTE = dict(
    INK=(24, 20, 38),
    SKIN=(255, 236, 224), SKIN_SH=(236, 196, 198),
    HAIR=(46, 52, 88), HAIR_HI=(84, 98, 150),         # Gwen: blue-black
    TIP=(38, 192, 178), TIP_SH=(20, 132, 134),        # lbnothing: teal ends. TIP=None for hair of one colour
    TOP=(46, 42, 62),
    SKIRT=(38, 100, 122), SKIRT_SH=(26, 60, 86),
    LIP=(20, 118, 130),
    SILVER=(236, 240, 250), SILVER_SH=(150, 168, 202), SILVER_HI=(255, 255, 255), SILVER_BACK_HI=(190, 204, 230),
    HOLO=[(255, 170, 224), (150, 240, 232)],          # the two glints of holographic tape on the hoop
)
