# Coastal Hazard Wheel — table notes

<!-- Loaded via data_sources[].table_notes_file in project.yaml. One "## <table>" section per table          -->
<!-- (schema-qualified or bare name; case-insensitive). Text outside "## <table>" sections is ignored.        -->
<!-- Facts read from the live database on 2026-10-15; to be reviewed by the project owner (see T13, T17).     -->

## sids_product_ai.cl500hazards_sids_5
The classified coastline of the Small Island Developing States (SIDS): about 4.07 million segments of about
500 m. Use this table for every SIDS hazard question. Geometry `geom`: MultiLineString, EPSG:4326 (lon/lat).
- `gid`: segment id. `coast_env`: CHW code, joins to `chw.decision_wheel.code`.
- `ecosystem_disruption`, `gradual_inundation`, `salt_water_intrusion`, `erosion`, `flooding`: hazard levels 1-4
  (1 = lowest, 4 = highest; confirm with the owner), already copied from the wheel for this segment.
- There is no country column. Attribute a segment to a country with a spatial join to `public.sids_dis`.
- A spatial (GiST) index exists on `geom`: filter with `ST_DWithin` or `ST_Intersects` so it is used.
- Never select the full table or the geometry of many rows; aggregate or use LIMIT.

## chw.decision_wheel
The Coastal Hazard Wheel itself: one row per CHW code (131 codes). `code` (primary key) is a short code such as
`FR-10`, `PL-1` or `R-1`.
- `geological_layout`: Barrier, Sediment plain, Delta/low estuary island, Flat hard rock, Sloping soft rock,
  Coral island, Sloping hard rock, River mouth.
- `wave_exposure`, `tidal_range`, `flora_fauna`, `sediment_balance`, `storm_climate`: the classification
  conditions that lead to the code. Each is a text array (a code can match several values).
- `ecosystem_disruption`, `gradual_inundation`, `salt_water_intrusion`, `erosion`, `flooding`: hazard level 1-4
  for the code.

## chw.coast_env_description
One row per CHW code (131 rows): `coast_env` (the code) and `coast_env_description` (only the geological layout
name). Joins to `chw.decision_wheel.code`. For more than the layout name use `chw.decision_wheel`.

## management.hazards
The five hazard types: `hid` 1 = Ecosystem disruption, 2 = Erosion, 3 = Flooding, 4 = Gradual inundation,
5 = Salt water intrusion. Columns: `hazard`, `hid`.

## management.measures
The 24 management measures, such as Beach nourishment or Breakwaters. Columns: `mid` (measure id) and
`managementoption` (measure name).

## management.managementoptions
Link table (about 4,015 rows): which measure (`mid`) is suggested for which CHW code (`code`) and which hazard
(`hid`). To list measures for a code: join `mid` to `management.measures` and `hid` to `management.hazards`.
Example: `code = 'PL-1'`, `hid = 1` returns the measures for ecosystem disruption.

## public.sids_dis
Country polygons of the SIDS (126 rows, 43 distinct `name_0`). The 41 SIDS are the rows with `id < 42`, one row
each, with a unique `iso3` and `name_0`. The remaining 85 rows (`id` 42 and higher) have no `iso3` (72 also have no
name) and are extra polygons: ignore them for country statistics. Geometry `geom`: MultiPolygon, EPSG:4326.
- `name_0`: country name, `iso3`: ISO country code, `name_1`: sub-region, `sidcountry`, `faofocus`.
- Join to coastline segments with `ST_Intersects(segment.geom, country.geom)`, filter on `iso3` and count each
  segment once; segments on a border can match two countries.
- Name quirks: `Bahrain` and `Bahrein`, `Singapore` and `SingaporeEO` among the extra rows, and accents in
  `São Tomé and Príncipe` may be garbled. Prefer `iso3`, or search names with ILIKE.

## public.sids
Detailed SIDS polygons (about 2,233 rows, one per island or part), same attributes as `public.sids_dis`.
Geometry: MultiPolygon, EPSG:4326. Use `public.sids_dis` for country statistics.
