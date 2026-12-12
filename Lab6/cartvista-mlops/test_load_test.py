import io
import itertools
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import requests

import load_test


class BatchBenchmarkTests(unittest.TestCase):
    def test_compares_500_singles_with_five_batches_of_100(self):
        response = Mock()
        output = io.StringIO()
        with patch("load_test.requests.post", return_value=response) as post, \
                patch("load_test.time.perf_counter", side_effect=itertools.count(step=0.001)), \
                redirect_stdout(output):
            load_test.main()

        calls = post.call_args_list
        self.assertEqual(len(calls), 505)
        for call in calls[:500]:
            self.assertEqual(call.args, (load_test.URL,))
            self.assertEqual(call.kwargs, {"json": load_test.PAYLOAD, "timeout": 5})
        for call in calls[500:]:
            self.assertEqual(call.args, (load_test.BATCH_URL,))
            self.assertEqual(call.kwargs["timeout"], 5)
            customers = call.kwargs["json"]["customers"]
            self.assertEqual(len(customers), 100)
            self.assertTrue(all(customer == load_test.PAYLOAD for customer in customers))
        self.assertEqual(response.raise_for_status.call_count, 505)
        self.assertIn("Single: customers=500 requests=500", output.getvalue())
        self.assertIn("Batch: customers=500 requests=5 batch_size=100", output.getvalue())
        self.assertIn("Batch speedup:", output.getvalue())

    def test_batch_failure_aborts_without_printing_successful_comparison(self):
        single = Mock()
        batch = Mock()
        batch.raise_for_status.side_effect = requests.HTTPError("batch failed")
        output = io.StringIO()
        with patch("load_test.requests.post", side_effect=[single] * 500 + [batch]) as post, \
                redirect_stdout(output):
            with self.assertRaises(requests.HTTPError):
                load_test.main()

        self.assertEqual(post.call_count, 501)
        self.assertEqual(output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
