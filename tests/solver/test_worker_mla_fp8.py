from attention_sim import predict
from harness.validation.worker_mla import spec


def test_absorbed_fp8_needs_a_validated_worker():
    result=predict(dict(spec(4,500),kv_dtype="fp8_e4m3"))
    assert result["status"]=="unsupported"
    assert "latency_us" not in result
