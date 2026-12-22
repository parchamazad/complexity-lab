"""Tests for the scaling package: estimators and the Yule-Simon process.

Nothing here tests Zipf's law "against data": the lab bundles no
measurements, and fitting invented numbers would prove nothing. These
tests check the estimators on data with a known answer, and the
Yule-Simon process against its analytic tail law.
"""

import numpy as np
import pytest

from complexity_lab.scaling import (
    ccdf_exponent,
    load_csv,
    power_law_fit,
    yule_simon,
    yule_tail_exponent,
    zipf_exponent,
)


class TestEstimators:
    def test_power_law_fit_recovers_exponent(self):
        x = np.logspace(0, 3, 50)
        A, beta, r2 = power_law_fit(x, 2.5 * x**1.7)
        assert beta == pytest.approx(1.7, rel=0.01)
        assert A == pytest.approx(2.5, rel=0.01)
        assert r2 > 0.999

    def test_power_law_fit_rejects_nonpositive(self):
        with pytest.raises(ValueError):
            power_law_fit(np.array([1.0, -2.0]), np.array([1.0, 2.0]))

    def test_ccdf_exponent_recovers_pareto_tail(self):
        rng = np.random.default_rng(0)
        a, r2 = ccdf_exponent(rng.pareto(1.5, 200_000) + 1, 5, 50)
        assert a == pytest.approx(1.5, abs=0.03)
        assert r2 > 0.999

    def test_ccdf_exponent_needs_a_window_with_data(self):
        with pytest.raises(ValueError):
            ccdf_exponent(np.ones(100), 10, 20)
        with pytest.raises(ValueError):
            ccdf_exponent(np.ones(100), 20, 10)

    def test_zipf_exponent_is_reported_positive(self):
        sizes = 1000.0 / np.arange(1, 500)
        s, r2 = zipf_exponent(sizes)
        assert s == pytest.approx(1.0, abs=1e-6) and r2 > 0.999


class TestYuleSimon:
    def test_sizes_consistent(self):
        sizes = yule_simon(5000, p_new=0.1, seed=3)
        assert sizes.sum() == 5000
        assert (np.diff(sizes) <= 0).all()
        assert sizes[0] >= 1

    def test_bad_p_raises(self):
        with pytest.raises(ValueError):
            yule_simon(100, p_new=0.0)

    def test_more_innovation_means_more_and_smaller_groups(self):
        few = yule_simon(20000, p_new=0.02, seed=2)
        many = yule_simon(20000, p_new=0.3, seed=2)
        assert len(many) > len(few)
        assert many[0] < few[0]

    @pytest.mark.parametrize("p_new", [0.2, 0.5])
    def test_tail_matches_analytic_law(self, p_new):
        """P(size >= s) ~ s^(-1/(1-p)), checked on the survival function.

        The window 10..300 sits above the small-size corrections and below
        the finite-sample cut-off; the estimate still lands 5-10 % shallow
        of the asymptote (measured: 1.19 vs 1.25 and 1.80 vs 2.00), so the
        tolerance is 12 %. A naive rank-size regression overshoots by ~0.1
        instead, which is why the lab fits the survival function.
        """
        sizes = np.concatenate([yule_simon(20000, p_new=p_new, seed=s) for s in range(20)])
        a, r2 = ccdf_exponent(sizes, 10, 300)
        assert r2 > 0.99
        assert a == pytest.approx(yule_tail_exponent(p_new), rel=0.12)

    def test_theory_helpers(self):
        assert yule_tail_exponent(0.0) == 1.0          # Zipf's law, slope 1
        assert yule_tail_exponent(0.5) == 2.0
        with pytest.raises(ValueError):
            yule_tail_exponent(1.0)


class TestLoadCsv:
    def test_reads_numeric_rows_and_skips_the_rest(self, tmp_path):
        path = tmp_path / "cities.csv"
        path.write_text(
            "rank,city,population\n1,Tokyo,37.4\n2,Delhi,32.9\n"
            "3,,n/a\n4,X,-5\n5,Y,\n"
        )
        x, y = load_csv(path, x_col="rank", y_col="population")
        np.testing.assert_array_equal(x, [1.0, 2.0])
        np.testing.assert_allclose(y, [37.4, 32.9])

    def test_missing_column_raises(self, tmp_path):
        path = tmp_path / "a.csv"
        path.write_text("a,b\n1,2\n")
        with pytest.raises(ValueError):
            load_csv(path, x_col="a", y_col="nope")

    def test_no_usable_rows_raises(self, tmp_path):
        path = tmp_path / "a.csv"
        path.write_text("a,b\n0,0\n")
        with pytest.raises(ValueError):
            load_csv(path, x_col="a", y_col="b")
