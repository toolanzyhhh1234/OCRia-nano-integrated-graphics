from ocria_igpu.power import summarise_power_rows


def rows(values):
    return [{"Timestamp": str(time), "CPU Power": str(watts)} for time, watts in values]


def test_power_mean_and_incremental_energy_consistent():
    result = summarise_power_rows(
        rows([(90, 10), (91, 10), (101, 20), (102, 20), (103, 20)]),
        start=100,
        end=110,
    )
    assert result["active_package_watts"] == 20
    assert result["idle_package_watts"] == 10
    assert result["incremental_package_watts"] == 10
    assert result["active_package_joules"] == 200
    assert result["incremental_package_joules"] == 100


def test_power_ignores_invalid_rows():
    result = summarise_power_rows(
        [
            {"Timestamp": "101", "CPU Power": "12"},
            {"Timestamp": "bad", "CPU Power": "20"},
        ],
        start=100,
        end=110,
    )
    assert result["samples"] == 1
    assert result["active_package_joules"] == 120


def test_power_reports_uncovered_window():
    result = summarise_power_rows(rows([(90, 10)]), start=100, end=110)
    assert not result["available"]
