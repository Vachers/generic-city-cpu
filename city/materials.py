"""Material palette shared by the city generator (material ids) and the renderer (looks).

General-purpose city palette with an Ottoman warm stone / timber flavour, kept as plain arrays so
a later Bursa 1900 theme can simply pass a different table.
"""

import numpy as np

# material ids
M_GROUND = 0       # cobbled / asphalt street
M_SIDEWALK = 1     # pale stone pavement
M_WATER = 2
M_WALL_A = 3       # warm ochre plaster
M_WALL_B = 4       # dirty cream plaster
M_WALL_C = 5       # brick
M_WALL_D = 6       # timber frame dark
M_ROOF = 7         # terracotta tiles
M_WINDOW = 8       # emissive window pane
M_WOOD = 9
M_TREE = 10
M_LEAF = 11
M_METAL = 12
M_LAMP = 13        # street lantern glass
M_BEACON = 14
M_STONE = 15
M_MARBLE = 16
M_DOME = 17        # lead / dark dome
M_GRASS = 18
M_BARK = 19
M_BOAT = 20
M_SAIL = 21
M_MOUNTAIN = 22
M_HAZE_TREE = 23

# per-material: linear rgb, roughness, kind (0 diffuse, 1 water, 2 emissive, 3 glass-ish window)
MAT_RGB = np.array([
    [0.080, 0.076, 0.070],   # ground (wet dark cobble)
    [0.24, 0.22, 0.20],      # sidewalk
    [0.010, 0.020, 0.030],   # water
    [0.42, 0.30, 0.17],      # wall ochre
    [0.46, 0.41, 0.32],      # wall cream
    [0.32, 0.14, 0.09],      # brick
    [0.10, 0.07, 0.05],      # timber
    [0.26, 0.10, 0.055],     # roof tiles
    [0.90, 0.55, 0.25],      # window glow (emissive)
    [0.11, 0.075, 0.045],    # wood
    [0.05, 0.10, 0.035],     # tree canopy dark
    [0.07, 0.13, 0.04],      # leaf
    [0.09, 0.09, 0.10],      # metal
    [0.95, 0.65, 0.30],      # lamp glass
    [0.90, 0.12, 0.06],      # beacon
    [0.38, 0.36, 0.32],      # stone
    [0.52, 0.50, 0.46],      # marble
    [0.08, 0.10, 0.13],      # dome lead
    [0.05, 0.085, 0.03],     # grass
    [0.09, 0.065, 0.045],    # bark
    [0.16, 0.11, 0.06],      # boat wood
    [0.55, 0.48, 0.36],      # sail
    [0.030, 0.045, 0.075],   # mountain
    [0.05, 0.10, 0.035],     # placeholder/cypress
], dtype=np.float64)

MAT_ROUGH = np.array([0.55, 0.6, 0.03, 0.85, 0.85, 0.85, 0.8, 0.7, 0.2, 0.8, 0.9, 0.9,
                      0.35, 0.3, 0.3, 0.8, 0.6, 0.45, 0.9, 0.9, 0.7, 0.8, 1.0, 0.9], dtype=np.float64)
MAT_KIND = np.array([0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
MAT_EMIT = np.zeros(len(MAT_RGB), dtype=np.float64)
MAT_EMIT[M_WINDOW] = 0.0   # glass towers are patterned in the shader, not a flat emitter
MAT_EMIT[M_LAMP] = 1.0
MAT_EMIT[M_BEACON] = 1.0
