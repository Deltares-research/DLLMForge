-- Number of SIDS coastline segments (about 500 m each) and their length per hazard level for one country.
-- Parameters (bound by the database driver, declared in project.yaml):
--   iso3:   ISO country code in public.sids_dis, for example 'FJI'.
--   hazard: ecosystem_disruption, gradual_inundation, salt_water_intrusion, erosion or flooding.
-- A segment touching two polygons of the same country is counted once. Length is measured on the sphere.
SELECT lvl.level,
       count(*) AS segments,
       round((sum(ST_Length(lvl.geom::geography)) / 1000)::numeric, 1) AS length_km
FROM (
    SELECT s.geom,
           CASE :hazard
               WHEN 'ecosystem_disruption' THEN s.ecosystem_disruption
               WHEN 'gradual_inundation' THEN s.gradual_inundation
               WHEN 'salt_water_intrusion' THEN s.salt_water_intrusion
               WHEN 'erosion' THEN s.erosion
               WHEN 'flooding' THEN s.flooding
           END AS level
    FROM sids_product_ai.cl500hazards_sids_5 AS s
    WHERE EXISTS (
        SELECT 1 FROM public.sids_dis AS d
        WHERE upper(d.iso3) = upper(:iso3) AND ST_Intersects(s.geom, d.geom)
    )
) AS lvl
GROUP BY lvl.level
ORDER BY lvl.level;
