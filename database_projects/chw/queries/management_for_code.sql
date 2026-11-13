-- Management measures suggested for one CHW code, per hazard.
-- Parameter (bound by the database driver, declared in project.yaml): code, for example 'TSR' or 'PL-1'.
SELECT h.hazard,
       m.managementoption AS measure
FROM management.managementoptions AS mo
JOIN management.measures AS m ON m.mid = mo.mid
JOIN management.hazards AS h ON h.hid = mo.hid
WHERE upper(mo.code) = upper(:code)
ORDER BY h.hid, m.managementoption;
