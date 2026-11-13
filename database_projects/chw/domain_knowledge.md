### Domain knowledge: the Coastal Hazard Wheel

The Coastal Hazard Wheel (CHW) is a coastal classification and multi-hazard assessment method. A coastline
is divided into segments; each segment is classified by its physical characteristics, and the resulting
coastal type determines a hazard profile.

**Classification characteristics** (the "rings" of the wheel), in the order they are assessed:

| Characteristic | Meaning |
|---|---|
| Geological layout | Landform and material. The database has 8: Barrier, Sediment plain, Delta/low estuary island, Flat hard rock, Sloping soft rock, Coral island, Sloping hard rock, River mouth |
| Wave exposure | Exposed, moderately exposed or protected coast |
| Tidal range | Micro-, meso- or macrotidal |
| Flora and fauna | Presence of e.g. coral reefs, mangroves, salt marsh or vegetated dunes |
| Sediment balance | Whether the segment has a sediment surplus or deficit (balance/deficit) |
| Storm climate | Whether the coast is exposed to tropical cyclones (storm climate present/absent) |

**Hazards** assessed for every coastal type:

| Hazard | Meaning |
|---|---|
| Ecosystem disruption | Damage to or loss of coastal ecosystems |
| Gradual inundation | Permanent flooding of low-lying land, mainly due to sea-level rise |
| Salt water intrusion | Salinisation of groundwater, soils and surface water |
| Erosion | Loss of land through coastline retreat |
| Flooding | Temporary flooding during storms and extreme water levels |

**Hazard levels**: 1 = low, 2 = moderate, 3 = high, 4 = very high (the same labels as the CHW web application,
openearth/chw3.0-wps). A *hazard profile* is the set of five hazard levels of a coastal type.

**What this database holds**

- The wheel: 131 CHW codes (for example `FR-10`, `PL-1`, `R-1`, `TSR`) in `chw.decision_wheel`, each with its five
  hazard levels and the classification conditions. Management measures per code and hazard are in `management.*`.
- The classified coastline of the Small Island Developing States (SIDS) in `sids_product_ai.cl500hazards_sids_5`:
  about 4 million segments of about 500 m, with the CHW code and the five hazard levels. Country polygons are in
  `public.sids_dis` (41 SIDS; `name_0`, `iso3`).
- Not in the database: the coastline outside the SIDS, population and assets, future projections, and the
  classification of a new site from elevation or wave data (that needs the CHW classification service).
  Say so instead of estimating.

**Interpretation rules**

- A CHW code identifies a coastal type (a combination of classification characteristics). Always decode codes
  and hazard levels with the lookup/classification tables in the database; the descriptions above explain the
  concepts but are not a substitute for the stored values.
- Hazard levels are ordinal categories, not measurements: report counts or distributions per level, and do
  not average levels unless the user explicitly asks for it.
- A classification belongs to a dataset and version. The SIDS table is the 2026 product (`_5`); name it when
  reporting results.
- Country attribution: the SIDS table has no country column. Join to `public.sids_dis` with `ST_Intersects`,
  count each segment once, and filter on `iso3` (only the 41 SIDS rows, `id < 42`, have one). The saved query
  `country_hazard_summary` does this.
- Length: each segment is about 500 m, so a segment count times 0.5 km is only approximate. For real lengths use
  `ST_Length(geom::geography)`; do not use EPSG:3857, which overstates length away from the equator.
- A point search that crosses the 180° meridian (Fiji, Kiribati) can miss segments on the other side.
- The CHW indicates inherent hazard from coastal characteristics; it is not a site-specific risk or damage
  estimate. Say so when users ask about risk, damage or probabilities.
