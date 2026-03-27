# Loggerhead Sea Turtle (Caretta caretta) Head Anatomy

Reference document for parameterized 3D head mesh construction.

## Species Identification

Loggerheads are distinguished from other sea turtles by having **two pairs
of prefrontal scutes** (4 total). Other species (green, hawksbill) have only
one pair. This is the primary species diagnostic.

## Head Scute Layout

### Dorsal View (top of head)

```
              [BEAK TIP]
                 ╱╲
                ╱  ╲
       ┌───────────────────┐
       │   Ant. Prefrontal  │  2 scutes (L + R)
       │     L    │    R    │
       ├──────────┼─────────┤
       │  Post. Prefrontal  │  2 scutes (L + R)
       │     L    │    R    │
       ├─────┬────┴────┬────┤
       │ Sup │ Frontal │ Sup│  1 midline frontal
       │ ocul│         │ocul│  2 supraocular (above eyes)
       │  L  │         │  R │
       ├─────┴─────────┴────┤
       │     Parietals      │  3–8 scutes (variable)
       │  (variable mosaic) │
       └────────────────────┘
              [NECK]
```

### Lateral View (side of head)

```
        Beak hook
         ↓
        ╱‾‾╲___Prefrontals___Supraocular___Parietals
       │       ○ EYE         │
       │       │  Postocular │  Temporal scutes
        ╲_____╱   (2–3)      │  (2–5)
         Jaw    Tympanic     │
                region       [NECK]
```

### Scute Regions

| Region | Named Scutes | Count | Variation |
|--------|-------------|-------|-----------|
| **Prefrontals** | Anterior + posterior pairs | 4 (2 pairs) | Boundary shape is individually unique |
| **Frontal** | Single midline | 1 | Shape varies |
| **Supraocular** | Above each eye | 2 | Rounded vs angular edges |
| **Parietals** | Posterior dorsal | 3–8 | **Highly variable** — primary ID feature |
| **Postocular** | Behind each eye | 2–4 per side | Variable |
| **Temporal** | Between eye and neck | 2–5 per side | Variable |
| **Tympanic** | Over ear region | 2–3 per side | Less variable |

### What Makes Individuals Unique

The **prefrontal boundary geometry** and **parietal mosaic pattern** are the
primary identification features — analogous to fingerprints. Scute patterns
are established at hatching and remain stable throughout life (with minor
wear and scarring).

## Morphometric Measurements

### Standard Measurements (Bolten 1999, Wyneken 2001)

| Measurement | Abbrev | Definition |
|-------------|--------|------------|
| Head Length | HL | Beak tip to posterior skull margin |
| Head Width | HW | Maximum width (at tympanic region) |
| Head Height | HH | Dorsoventral depth at orbit level |
| Interorbital Width | IOW | Minimum distance between orbits (dorsal) |
| Orbit Diameter | OD | Maximum eye opening diameter |
| Upper Jaw Length | UJL | Beak tip to mouth corner |
| Beak Width | BW | Width of upper beak at widest |

### Typical Proportions (Adult Loggerheads)

| Ratio | Value | Notes |
|-------|-------|-------|
| HW / HL | 0.75–0.90 | Head is ~80% as wide as long |
| HH / HL | 0.55–0.70 | Head is ~60% as tall as long |
| IOW / HW | 0.40–0.50 | Eyes spaced at ~45% of head width |
| OD / HW | 0.15–0.20 | Eye is ~17% of head width |
| Eye position (from snout) | 0.40–0.50 × HL | Eyes at midpoint of head length |
| Eye height | slightly above center | ~55% of head height |
| Beak / HL | 0.25–0.35 | Beak is ~30% of total head length |

### Sexual Dimorphism

| Feature | Males | Females |
|---------|-------|---------|
| HW/SCL ratio | 0.17–0.19 | 0.15–0.17 |
| Head shape | Wider, more "blocky" | Narrower, more tapered |
| Temporal bulge | More pronounced (jaw muscles) | Less pronounced |
| Beak width | Slightly broader | Slightly narrower |

Only reliable in mature adults (SCL > ~75 cm).

### Ontogenetic (Age) Changes

- Hatchlings: head is ~25% of body length (vs ~15% in adults)
- Juveniles → adults: head proportionally narrower, jaw muscles more massive
- Beak becomes more robust and hooked with age
- Beak tip wears with age (blunting)

## Deformation Parameters for 3D Mesh

Based on the above anatomy, 9 continuous parameters capture the meaningful
shape variation:

| # | Parameter | Default | Range | Biological Basis |
|---|-----------|---------|-------|-----------------|
| 1 | `head_length` | 1.0 | 0.85–1.15 | HL: anterior-posterior extent |
| 2 | `head_width` | 0.82 | 0.68–0.95 | HW: based on HW/HL ≈ 0.82 |
| 3 | `head_height` | 0.62 | 0.50–0.75 | HH: based on HH/HL ≈ 0.62 |
| 4 | `beak_length` | 0.30 | 0.20–0.40 | Beak/HL ≈ 0.30 |
| 5 | `beak_hook` | 0.08 | 0.02–0.15 | Hook curvature (age/wear) |
| 6 | `beak_width` | 0.35 | 0.25–0.45 | Rhamphotheca width |
| 7 | `interorbital_width` | 0.37 | 0.30–0.45 | IOW: ~45% of HW |
| 8 | `temporal_bulge` | 0.05 | 0.00–0.15 | Jaw muscle mass (sex dimorphism) |
| 9 | `top_flatness` | 0.20 | 0.05–0.40 | Crown compression |

Default values produce an "average adult loggerhead" head shape.

### Coordinate System

- **X**: left-right (turtle's left is +X)
- **Y**: up-down (dorsal is +Y)
- **Z**: front-back (beak points toward +Z)

Head length is normalized to 1.0 along the Z axis. All other measurements
are expressed as ratios of head length.

## UV Allocation

Based on which scute regions carry identification information:

| UV Region | Scutes | % of UV Area | Priority |
|-----------|--------|-------------|----------|
| Center | Prefrontals + frontal (dorsal front) | 30% | Highest — primary ID |
| Left | Left cheek (postocular + temporal) | 20% | High — side-view ID |
| Right | Right cheek (postocular + temporal) | 20% | High — side-view ID |
| Top | Supraocular + parietals (crown) | 20% | Medium — top-view ID |
| Bottom | Chin + throat | 5% | Low — rarely visible |
| Back | Neck transition | 5% | Low — usually occluded |

## References

- Bolten, A.B. (1999). "Techniques for Measuring Sea Turtles." IUCN/SSC.
- Wyneken, J. (2001). "The Anatomy of Sea Turtles." NOAA Tech Memo NMFS-SEFSC-470.
- Pritchard & Mortimer (1999). "Taxonomy, External Morphology, and Species
  Identification." IUCN/SSC.
