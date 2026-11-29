from evsim2real.verify import metrics


def test_gain_is_zero_for_identical_models_and_clear_for_a_real_one(simulator, trips):
    params = simulator.params()

    def good(trip):
        return simulator.predict(trip.frame, params)["batt_power_w"]

    def score(predict):
        return metrics.evaluate(trips[:10], predict, lambda trip: params)[1]

    table = score(good)
    same = metrics.paired_gain(table, table)
    assert same["power_rmse_kw"] == {"gain": 0.0, "low": 0.0, "high": 0.0}
    assert same["energy_error_median_pct"] == {"gain": 0.0, "low": 0.0, "high": 0.0}

    clear = metrics.paired_gain(score(lambda trip: good(trip) + 3000.0), table)
    assert clear["power_rmse_kw"]["low"] > 0
    assert clear["energy_error_median_pct"]["low"] > 0
