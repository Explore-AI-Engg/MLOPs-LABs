"""Compare 500 single predictions with five batches of 100 customers."""
import time, requests
 
URL = "http://127.0.0.1:8000/predict"
BATCH_URL = "http://127.0.0.1:8000/predict-batch"
TOTAL_CUSTOMERS = 500
BATCH_SIZE = 100
PAYLOAD = {"tenure_months": 24, "monthly_spend": 1500.0,
           "orders_per_month": 3, "support_tickets": 1,
           "uses_discounts": 1, "app_sessions": 10}
 

def measure_requests(url, payload, calls):
    latencies = []
    started = time.perf_counter()
    for _ in range(calls):
        t0 = time.perf_counter()
        response = requests.post(url, json=payload, timeout=5)
        response.raise_for_status()
        latencies.append((time.perf_counter() - t0) * 1000)
    return (time.perf_counter() - started) * 1000, latencies


def main():
    single_ms, lat = measure_requests(URL, PAYLOAD, TOTAL_CUSTOMERS)
    batch_calls = TOTAL_CUSTOMERS // BATCH_SIZE
    batch_ms, _ = measure_requests(
        BATCH_URL, {"customers": [PAYLOAD] * BATCH_SIZE}, batch_calls
    )

    lat.sort()
    q = lambda p: lat[int(p / 100 * len(lat)) - 1]
    print(f"Single: customers={TOTAL_CUSTOMERS} requests={TOTAL_CUSTOMERS} "
          f"total={single_ms:.2f}ms "
          f"per_customer={single_ms / TOTAL_CUSTOMERS:.3f}ms")
    print(f"Single latency: p50={q(50):.1f}ms p95={q(95):.1f}ms "
          f"p99={q(99):.1f}ms max={max(lat):.1f}ms")
    print(f"Batch: customers={TOTAL_CUSTOMERS} requests={batch_calls} "
          f"batch_size={BATCH_SIZE} total={batch_ms:.2f}ms "
          f"per_customer={batch_ms / TOTAL_CUSTOMERS:.3f}ms "
          f"per_request={batch_ms / batch_calls:.2f}ms")
    print(f"Batch speedup: {single_ms / batch_ms:.2f}x")
    print("Note: /predict also computes churn_probability; "
          "/predict-batch returns class labels only.")


if __name__ == "__main__":
    main()
