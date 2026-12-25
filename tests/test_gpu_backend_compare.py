from benchmarks.gpu_backend_compare import compare


def test_gpu_backend_compare_aligns_world_counts():
    rua = {
        "success": True,
        "device": "cuda:0",
        "batches": [{"nworld": 1, "steps": 10, "gpu_steps_per_s": 100.0}],
    }
    isaac = {
        "success": True,
        "device": "cuda:0",
        "batches": [{"nworld": 1, "steps": 10, "world_steps_per_s": 50.0}],
    }
    result = compare(rua, isaac)
    assert result["worlds"][0]["isaac_over_rua"] == 0.5
