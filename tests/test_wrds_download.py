"""Exercise the licensed download boundary without using a WRDS account."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from backtest_overfitting.get_real_data import download_sp500


class WRDSDownloadTests(unittest.TestCase):
    def test_query_bounds_and_failed_refresh_preserve_local_csv(self):
        db = Mock()
        db.raw_sql.return_value = pd.DataFrame({"date": ["2000-01-03"], "price": [100.]})
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", {"wrds": SimpleNamespace(Connection=lambda: db)}):
            target = Path(tmp) / "raw" / "index.csv"
            download_sp500("2000-01-01", "2000-01-31", target)
            args, kwargs = db.raw_sql.call_args
            self.assertIn("crsp.dsp500_v2", args[0])
            self.assertEqual(kwargs["params"], {"start_date": "2000-01-01", "end_date": "2000-01-31"})
            before = target.read_bytes()
            db.raw_sql.side_effect = RuntimeError("interrupted")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                download_sp500("2000-01-01", "2000-01-31", target)
            self.assertEqual(target.read_bytes(), before)
            self.assertEqual(db.close.call_count, 2)
