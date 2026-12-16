import pandas as pd
import pytest

import pyperfanalytics as pa
from pyperfanalytics.tables import table_drawdowns


def test_table_drawdowns_ham1(managers_data):
    # Benchmark from R table.Drawdowns(managers[,1])
    r_results = [
        {"From": "2002-02-28", "Trough": "2003-02-28", "To": "2003-07-31", "Depth": -0.1518, "Length": 18},
        {"From": "1998-05-31", "Trough": "1998-08-31", "To": "1999-03-31", "Depth": -0.1239, "Length": 11},
        {"From": "2005-03-31", "Trough": "2005-04-30", "To": "2005-09-30", "Depth": -0.0412, "Length": 7},
    ]

    ham1 = managers_data["HAM1"]
    py_table = table_drawdowns(ham1)

    for i, r_row in enumerate(r_results):
        py_row = py_table.iloc[i]
        assert str(pd.to_datetime(py_row["From"]).date()) == r_row["From"]
        assert str(pd.to_datetime(py_row["To"]).date()) == r_row["To"]
        assert py_row["Depth"] == pytest.approx(r_row["Depth"], abs=1e-4)
        assert py_row["Length"] == r_row["Length"]


def test_cdd_methods(managers_data):
    ham1 = managers_data["HAM1"]
    c_disc = pa.cdd(ham1, p=0.95, method="discrete")
    c_quant = pa.cdd(ham1, p=0.95, method="quantile")
    c_avg = pa.cdd(ham1, p=0.95, method="average")
    assert c_disc > 0
    assert c_quant > 0
    assert c_avg > 0
    assert c_disc >= c_quant - 1e-12
    assert pa.cdd(ham1, p=0.95, method="average", invert=False) == pytest.approx(-c_avg)

    df_res = pa.cdd(managers_data[["HAM1", "HAM2"]], p=0.95, method="average")
    assert isinstance(df_res, pd.Series)
    assert df_res["HAM1"] == pytest.approx(c_avg)

    with pytest.raises(ValueError, match="Unknown CDD method"):
        pa.cdd(ham1, method="invalid")

