import argparse
import json
from pathlib import Path

from attention_sim import Options
from attention_sim import predict as predict_resource
from attention_sim.diagnostics.services import diagnose
from attention_sim.hardware.loader import load
from attention_sim.paths.sm100.fixed import requires_paged_simt
from attention_sim.problem import Problem
from attention_sim.solvers.event_sim import predict as predict_specialized


def read(path):
    return json.loads(Path(path).read_text())


def put(value, path=None):
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path:
        Path(path).write_text(text)
    else:
        print(text, end="")


def fixed_prediction(spec, profile, trace=False, solver="event", service_scale=None):
    problem = Problem.parse(spec)
    if profile is not None or requires_paged_simt(problem):
        return predict_specialized(problem, load(profile), trace, solver=solver, service_scale=service_scale)
    mode = "exact_fast" if solver == "fast" else "reference"
    return predict_resource(spec, options=Options(trace=trace, solver=mode, service_scale=service_scale))


def main(argv=None):
    parser = argparse.ArgumentParser("attention-sim")
    sub = parser.add_subparsers(dest="command", required=True)
    predict_cmd = sub.add_parser("predict")
    predict_cmd.add_argument("--problem", required=True)
    predict_cmd.add_argument("--profile")
    predict_cmd.add_argument("--backend", choices=("fixed", "vllm", "resource"), default="fixed")
    predict_cmd.add_argument("--runtime-profile", help="vLLM service profile (B200)")
    predict_cmd.add_argument(
        "--launch-sm-budget",
        type=int,
        help="compare a TRT-LLM decode launch budget against the default",
    )
    predict_cmd.add_argument(
        "--decode-io-profile",
        help="BF16 cluster page-transfer profile override, or baseline for grouped merge only",
    )
    predict_cmd.add_argument("--solver", choices=["event", "fast"], default="event")
    predict_cmd.add_argument("--trace", metavar="TRACE_JSON")
    predict_cmd.add_argument("--out")
    diag = sub.add_parser("diagnose")
    diag.add_argument("--result", required=True)
    diag.add_argument("--compare")
    diag.add_argument(
        "--sensitivity",
        action="store_true",
        help="reduce each fixed-schedule service duration independently by 10 percent",
    )
    diag.add_argument("--profile")
    profile = sub.add_parser("profile").add_subparsers(dest="action", required=True)
    inspect = profile.add_parser("inspect")
    inspect.add_argument("--profile")
    build = profile.add_parser("build")
    build.add_argument("--raw", required=True)
    build.add_argument("--suite", required=True)
    build.add_argument("--out", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--raw", required=True)
    validate.add_argument("--suite", required=True)
    validate.add_argument("--native-file", default="fixed.json")
    validate.add_argument("--profile")
    validate.add_argument(
        "--frozen", help="verify original pre-measurement predictions and solver digest"
    )
    validate.add_argument("--out")
    probe = (
        sub.add_parser("microbench")
        .add_subparsers(dest="action", required=True)
        .add_parser("run")
    )
    for name in ("suite", "paged-suite", "raw", "build", "cutlass", "gemm"):
        probe.add_argument("--" + name, required=True)
    state = sub.add_parser("state-replay")
    state.add_argument("--problem", required=True)
    state.add_argument("--out")
    benchmark = sub.add_parser("benchmark")
    benchmark.add_argument(
        "--backend", choices=["cutlass", "flashinfer"], required=True
    )
    benchmark.add_argument("--suite", required=True)
    benchmark.add_argument("--raw", required=True)
    benchmark.add_argument("--build")
    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            spec = read(args.problem)
            if args.backend == "vllm":
                if args.solver == "fast":
                    raise ValueError("fast solver requires the fixed backend")
                from attention_sim.runtime import predict as runtime_predict

                if args.trace:
                    raise ValueError(
                        "vLLM backend exposes stage services and a grid; event trace requires --backend fixed"
                    )
                result = runtime_predict(
                    spec,
                    args.profile,
                    args.runtime_profile,
                    args.launch_sm_budget,
                    decode_io_profile=args.decode_io_profile,
                )
            else:
                if (
                    args.runtime_profile
                    or args.decode_io_profile
                    or args.launch_sm_budget is not None
                ):
                    raise ValueError(
                        "runtime profile and launch budget require --backend vllm"
                    )
                if args.backend == "resource":
                    solver = "exact_fast" if args.solver == "fast" else "reference"
                    result = predict_resource(spec, hardware=args.profile, options=Options(trace=bool(args.trace), solver=solver))
                else:
                    result = fixed_prediction(spec, args.profile, bool(args.trace), args.solver)
            result["problem"] = spec
            if spec.get("cache") == "cold" and result["status"] == "estimated" and not result.get("engine"):
                result["validation_scope"] = (
                    "experimental cold-cache estimate; large overprediction observed on B200"
                )
            if args.trace:
                trace = result.pop("trace", [])
                put({"time_unit": "us", "events": trace}, args.trace)
            else:
                result.pop("trace", None)
            put(result, args.out)
        elif args.command == "state-replay":
            from attention_sim.state.replay import replay

            put(replay(read(args.problem)), args.out)
        elif args.command == "diagnose":
            result = read(args.result)
            report = diagnose(result)
            if args.sensitivity:
                if not result.get("route", "").startswith("cutlass_"):
                    raise ValueError("sensitivity requires a fixed CUTLASS prediction")
                spec = result["problem"]
                reference = fixed_prediction(spec, args.profile)
                if reference.get("profile_id") != result.get("profile_id"):
                    raise ValueError("sensitivity requires the original fixed profile")
                baseline = reference["latency_us"]
                if baseline != result["latency_us"]:
                    raise ValueError("prediction differs from current solver")
                report["saved_us_if_service_10pct_shorter"] = {
                    service: baseline
                    - fixed_prediction(spec, args.profile, service_scale={service: 0.9})["latency_us"]
                    for service in (
                        "setup",
                        "copy_mma_handoff",
                        "online_softmax",
                        "memory_tier",
                    )
                }
            if args.compare:
                other = read(args.compare)
                if (
                    result.get("status") != "estimated"
                    or other.get("status") != "estimated"
                    or result.get("profile_id", result.get("profile_ids"))
                    != other.get("profile_id", other.get("profile_ids"))
                    or result.get("problem", {}).get("family")
                    != other.get("problem", {}).get("family")
                    or result.get("target_spec") != other.get("target_spec")
                    or result["boundary"] != other["boundary"]
                ):
                    raise ValueError("incompatible comparison")
                report["compared_delta_us"] = other["latency_us"] - result["latency_us"]
            put(report)
        elif args.command == "profile" and args.action == "inspect":
            p = load(args.profile)
            put({k: p[k] for k in ("id", "device", "schema", "sources")})
        elif args.command == "profile":
            from harness.profile_builder import build

            put({"profile_id": build(args.raw, args.suite, args.out)["id"]})
        elif args.command == "validate":
            from harness.scoring import validate

            put(
                validate(
                    load(args.profile),
                    args.raw,
                    args.suite,
                    args.native_file,
                    args.frozen,
                ),
                args.out,
            )
        elif args.command == "microbench":
            from harness.sweep import run

            run(args)
        elif args.backend == "cutlass":
            from harness.native import collect

            if not args.build:
                raise ValueError("--build is required for CUTLASS")
            collect(args.suite, args.build, args.raw, "fixed")
        else:
            from benchmarks.flashinfer.library import run

            run(args.suite, Path(args.raw) / "backend.json")
    except ModuleNotFoundError as exc:
        if exc.name not in ("harness", "benchmarks", "microbench"):
            raise
        parser.exit(2, "attention-sim: this development command requires the source checkout\n")
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"attention-sim: {exc}\n")


if __name__ == "__main__":
    main()
