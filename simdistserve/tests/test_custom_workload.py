import json

from simdistserve.benchmarks.simulate_dist import parse_args, run_experiment


def test_custom_workload_attainment_uses_trace_length(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps([
        {"start_time": 0, "prompt_len": 8, "output_len": 4},
        {"start_time": 1, "prompt_len": 16, "output_len": 4},
    ]))
    args = parse_args([
        "--workload", str(trace), "--arrival", "custom",
        "--prefill-target", "10000", "--decode-target", "10000",
        "--slo-scales", "[1]", "--slas", "[]",
    ])
    _, _, results = run_experiment(args)
    assert results.set_index("pd")["attainment"].to_dict() == {
        "prefill": 100, "decode": 100, "both": 100,
    }
