"""
CHW database tests: connection, read-only safety, configured schema and verified answers (T20). No LLM is involved.

Verified values were read from the live database on 2026-10-15 and are to be confirmed by the project owner (T13).
Add one test per question or tester finding.
"""
from dllmforge.database import run_sql

SIDS = "sids_product_ai.cl500hazards_sids_5"


def test_connection_and_postgis(query):
    result = query("SELECT postgis_lib_version() AS postgis")
    assert result.rows and result.rows[0][0]


def test_session_is_read_only(query):
    assert query("SELECT current_setting('transaction_read_only')").rows == [("on", )]


def test_write_attempt_is_refused(chw):
    text = run_sql(chw, "DELETE FROM public.some_table")
    assert text.startswith("ERROR: Only SELECT") and "Executed SQL" not in text


def test_configured_tables_exist(chw):
    available = chw.backend.list_tables()
    assert available, f"no tables visible in schemas {chw.backend.schemas}"
    missing = [table for table in chw.tables or [] if table not in available]
    assert not missing, f"tables in project.yaml not found: {missing}"


def test_fr10_hazard_levels(query):
    row = query("SELECT geological_layout, ecosystem_disruption, gradual_inundation, salt_water_intrusion, "
                "erosion, flooding FROM chw.decision_wheel WHERE code = 'FR-10'").rows[0]
    assert row == ("Flat hard rock", "1", "3", "2", "1", "2")


def test_very_high_erosion_codes(query):
    result = query("SELECT code FROM chw.decision_wheel WHERE erosion = 4 ORDER BY code")
    assert [r[0] for r in result.rows] == ["BA-1", "CI-1", "CI-5", "DE-1", "DE-2", "DE-5", "PL-1", "SR-1", "SR-5", "TSR"]


def test_wheel_has_131_codes_per_layout(query):
    result = query("SELECT geological_layout, count(*) FROM chw.decision_wheel GROUP BY 1 ORDER BY 2 DESC, 1")
    counts = {layout: int(n) for layout, n in result.rows}
    assert sum(counts.values()) == 131
    assert counts["Barrier"] == 24 and counts["Flat hard rock"] == 22 and counts["River mouth"] == 1


def test_all_hazard_levels_are_one_to_four(query):
    for column in ("ecosystem_disruption", "gradual_inundation", "salt_water_intrusion", "erosion", "flooding"):
        levels = [r[0] for r in query(f"SELECT DISTINCT {column} FROM chw.decision_wheel ORDER BY 1").rows]
        assert levels == ["1", "2", "3", "4"], column


def test_management_for_tsr_erosion_has_11_measures(saved_query):
    text = saved_query("management_for_code", code="TSR")
    erosion = [line for line in text.splitlines() if line.startswith("Erosion")]
    assert len(erosion) == 11
    assert any("Beach nourishment" in line for line in erosion) and any("Wetland restoration" in line for line in erosion)


def test_flooding_has_most_measure_links(query):
    result = query("SELECT h.hazard, count(*) FROM management.managementoptions mo "
                   "JOIN management.hazards h ON h.hid = mo.hid GROUP BY 1 ORDER BY 2 DESC")
    assert result.rows[0][0] == "Flooding"
    assert [r[0] for r in result.rows][-1] == "Ecosystem disruption"


def test_sids_codes_exist_in_the_wheel(query):
    result = query(f"SELECT count(*) FROM (SELECT DISTINCT coast_env FROM {SIDS}) s "
                   "LEFT JOIN chw.decision_wheel w ON w.code = s.coast_env WHERE w.code IS NULL")
    assert result.rows == [("0", )]


def test_sids_erosion_distribution(query):
    result = query(f"SELECT erosion, count(*) FROM {SIDS} GROUP BY 1 ORDER BY 1")
    counts = {level: int(n) for level, n in result.rows}
    assert set(counts) == {"1", "2", "3", "4"}
    assert sum(counts.values()) > 4_000_000
    assert counts["1"] > counts["3"] > counts["2"] > counts["4"]


def test_most_common_sids_coastal_type_is_r1(query):
    result = query(f"SELECT coast_env, count(*) FROM {SIDS} GROUP BY 1 ORDER BY 2 DESC LIMIT 3")
    assert [r[0] for r in result.rows] == ["R-1", "FR-18", "R-3"]


def test_point_in_suriname_is_nearest_pl6(query):
    result = query(f"""SELECT coast_env, erosion FROM {SIDS}
                       ORDER BY geom <-> ST_SetSRID(ST_MakePoint(-55.2, 5.9), 4326) LIMIT 1""")
    assert result.rows == [("PL-6", "3")]


def test_country_summary_fiji_erosion(saved_query):
    text = saved_query("country_hazard_summary", iso3="FJI", hazard="erosion")
    rows = {line.split("|")[0].strip(): line.split("|")[1].strip() for line in text.splitlines() if "|" in line}
    assert rows["4"] == "260"


def test_sids_dis_has_41_sids_and_iso3(query):
    result = query("SELECT count(*) FROM public.sids_dis WHERE id < 42")
    assert result.rows == [("41", )]
    assert query("SELECT iso3 FROM public.sids_dis WHERE name_0 = 'Fiji' AND id < 42").rows == [("FJI", )]
    assert query("SELECT count(DISTINCT iso3) FROM public.sids_dis WHERE id < 42").rows == [("41", )]


def test_unknown_code_returns_no_measures(saved_query):
    assert "0 rows" in saved_query("management_for_code", code="XX")


def test_role_has_no_write_privilege_on_sids_table(query):
    result = query(f"SELECT has_table_privilege(current_user, '{SIDS}', 'INSERT, UPDATE, DELETE')")
    assert result.rows == [("False", )] or result.rows == [("f", )] or result.rows == [("false", )]

