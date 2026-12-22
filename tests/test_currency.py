import unittest

from app.core.currency import parse_inr_rates


class InrRateParsingTests(unittest.TestCase):
    def test_parses_foreign_units_per_inr_and_filters_invalid_entries(self):
        parsed = parse_inr_rates(
            {
                "result": "success",
                "base_code": "INR",
                "time_last_update_utc": "Mon, 21 Dec 2026 00:02:31 +0000",
                "rates": {
                    "INR": 1,
                    "USD": 0.0108,
                    "BDT": 1.35,
                    "INVALID": "not-a-rate",
                },
            }
        )

        self.assertEqual(parsed["base_code"], "INR")
        self.assertEqual(parsed["rates"]["INR"], 1.0)
        self.assertEqual(parsed["rates"]["USD"], 0.0108)
        self.assertNotIn("INVALID", parsed["rates"])

    def test_rejects_rate_table_with_a_different_base_currency(self):
        with self.assertRaises(ValueError):
            parse_inr_rates(
                {
                    "result": "success",
                    "base_code": "USD",
                    "time_last_update_utc": "Mon, 21 Dec 2026 00:02:31 +0000",
                    "rates": {"INR": 92.5},
                }
            )


if __name__ == "__main__":
    unittest.main()
