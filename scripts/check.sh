#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage: check.sh --fast|--ci|--ready|--full|--nightly|--nightly-region <region>

  --fast    build, lint, tier 1, scoped to the branch's changes (see
            scripts/changed_scope.py). The pre-commit gate. Set
            CHECK_SCOPE=all to force the whole-tree checks below.
  --ci      --fast plus tier 2 and one seeded tier-3 run. The PR gate.
  --ready   --fast's scoped tiers 0-2, the seeded lap (SIM-3020) and the
            tier-3/4 tests that config/reference_stack.yaml selects for the
            branch's implementations (ADR 0007). Prints "ready scope:"
            first. The definition of done; whole tree when the map cannot
            place a changed path.
  --full    tiers 0-4. The nightly's gate, and deliberately not every
            test that exists (ADR 0005).
  --nightly --full plus tier 5: the cross-product of tracks,
            implementations and seeds. Minutes to hours; it runs on a
            schedule, never in the development loop.
  --nightly-region <region>
            what one nightly job runs: static (tiers 0-2, whole tree), or
            slam, path_planning, path_planning_mintime, control,
            shared (the build, then that
            region's tier-3/4 tests from tests/nightly_regions.yaml).
            NIGHTLY_TIER5=1 adds the region's tier-5 tests. A region the
            selector refuses exits 1; it never runs the whole tree.
EOF
}

if [[ $# -ge 1 && "$1" == "--nightly-region" ]]; then
    if [[ $# -ne 2 ]]; then
        usage
        exit 2
    fi
elif [[ $# -ne 1 ]] ||
    [[ "$1" != "--fast" && "$1" != "--ci" && "$1" != "--ready" && "$1" != "--full" &&
    "$1" != "--nightly" ]]; then
    usage
    exit 2
fi

# The one tier-3 case the PR gate runs: a full seeded lap through the real
# launch. It is the cheapest test that would notice the whole vertical slice
# coming apart, which is what a three-minute gate is for.
ci_system_test="tests/system/test_sim_3020_seeded_lap_completes.py"

mode="$1"
region="${2:-}"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# The reports the tier-3/4/5 tests write (ADR 0008) are printed when the run
# ends, red or green: pytest captures a passing test's output, and a red run
# is the one whose numbers matter. An EXIT trap, because `set -e` would skip
# a line after the test sections; it never changes the exit status.
case "$mode" in
--ready | --full | --nightly | --nightly-region)
    report_since="$(date +%s)"
    print_quality_reports() {
        local status=$?
        echo "==> reports"
        PYTHONPATH="tests/lib${PYTHONPATH:+:$PYTHONPATH}" python3 -m \
            roboracer_test_keywords.report --print log/reports \
            --since "$report_since" || true
        exit "$status"
    }
    trap print_quality_reports EXIT
    ;;
esac

# What --fast scopes to. Every array is initialised empty up front (set -u)
# so the whole-tree branches below never reference an unset scope_* array.
scope_whole_tree=1
scope_reason="mode ${mode}"
scope_packages=()
scope_cpp=()
scope_py=()
scope_colcon_select=()
# What --ready runs in tiers 3-4, from the reference-stack map. Initialised
# for set -u; whole tree unless changed_scope.py says otherwise.
ready_whole_tree=1
ready_line="mode ${mode}"
ready_system_tests=()
ready_robot_tags=()
if [[ "$mode" == "--ready" ]]; then
    if ready_sh="$(python3 scripts/changed_scope.py --ready)"; then
        eval "$ready_sh"
    else
        ready_whole_tree=1
        ready_line="whole tree (changed_scope.py --ready failed)"
    fi
    echo "==> ready scope: ${ready_line}"
fi
# What --nightly-region runs in tiers 3-5, from tests/nightly_regions.yaml. A
# selector failure is fatal: falling back to the whole tree or to nothing would
# make a region's job pass for the wrong reason.
region_system_tests=()
region_robot_tests=()
region_nightly_tests=()
run_static=1
if [[ "$mode" == "--nightly-region" ]]; then
    tier5_arg=()
    if [[ "${NIGHTLY_TIER5:-0}" == 1 ]]; then
        tier5_arg=(--tier5)
    fi
    if ! region_sh="$(python3 scripts/nightly_regions.py --region "$region" "${tier5_arg[@]}" --shell)"; then
        echo "==> nightly region: selector failed for '${region}'" >&2
        exit 1
    fi
    eval "$region_sh"
    # Only static runs tiers 0-2 past the build.
    if [[ "$region" != "static" ]]; then
        run_static=0
    fi
fi
if [[ "$mode" == "--fast" || "$mode" == "--ready" ]]; then
    if scope_sh="$(python3 scripts/changed_scope.py)"; then
        eval "$scope_sh"
    else
        scope_whole_tree=1
        scope_reason="changed_scope.py failed"
    fi
fi
if (( scope_whole_tree )); then
    echo "==> scope: whole tree (${scope_reason})"
else
    echo "==> scope: packages ${scope_packages[*]:-<none>} (${scope_reason})"
fi

# A process started with `docker exec` does not inherit environment changes
# made by the container entrypoint before it execs the long-running command.
# Make this documented entry point self-contained for both attached shells and
# direct execution in the persistent development container.
set +u
source /opt/ros/jazzy/setup.bash
if [[ -f /opt/racing_underlay/setup.bash ]]; then
    source /opt/racing_underlay/setup.bash
fi
set -u

echo "==> build"
colcon build \
    --base-paths ros_ws/src \
    --symlink-install \
    --cmake-args -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

# Source the overlay only after the build that produced it. Sourcing it before
# made every plain-python3 step below (sim/tests, the system tests) depend on an
# install/ left over from some earlier build: on a fresh checkout there is none,
# and roboracer_common's Python module was never importable.
set +u
source "$repo_root/install/setup.bash"
set -u

if (( run_static )); then
    echo "==> clang-format"
    if (( scope_whole_tree )); then
        mapfile -d '' cpp_files < <(
            find ros_ws/src -type f \
                \( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cxx' \
                -o -name '*.h' -o -name '*.hh' -o -name '*.hpp' -o -name '*.hxx' \) \
                -print0
        )
        if (( ${#cpp_files[@]} )); then
            clang-format --dry-run --Werror "${cpp_files[@]}"
        fi
    elif (( ${#scope_cpp[@]} )); then
        clang-format --dry-run --Werror "${scope_cpp[@]}"
    else
        echo "skipped (no C++ changed)"
    fi

    echo "==> clang-tidy"
    if (( scope_whole_tree )); then
        while IFS= read -r -d '' compilation_database; do
            run-clang-tidy \
                -p "$(dirname "$compilation_database")" \
                -config-file "$repo_root/.clang-tidy"
        done < <(find build -name compile_commands.json -type f -print0)
    elif (( ${#scope_cpp[@]} == 0 )); then
        echo "skipped (no C++ changed)"
    else
        for pkg in "${scope_packages[@]}"; do
            if [[ -f "build/$pkg/compile_commands.json" ]]; then
                run-clang-tidy \
                    -p "build/$pkg" \
                    -config-file "$repo_root/.clang-tidy"
            fi
        done
    fi

    echo "==> ruff"
    if (( scope_whole_tree )); then
        ruff check sim tools tests scripts raceline ros_ws/src
        ruff format --check sim tools tests scripts raceline ros_ws/src
    elif (( ${#scope_py[@]} )); then
        ruff check "${scope_py[@]}"
        ruff format --check "${scope_py[@]}"
    else
        echo "skipped (no Python changed)"
    fi

    if [[ "$mode" == "--fast" || "$mode" == "--ready" ]] && ! (( scope_whole_tree )) && (( ${#scope_packages[@]} == 0 )); then
        echo "==> ROS package tests"
        echo "skipped (no ROS package changed)"
    else
        echo "==> ROS package tests"
        if [[ "$mode" == "--ready" ]]; then
            # Every label: tiers 1 and 2, scoped to the changed packages.
            colcon test \
                --event-handlers console_cohesion+ \
                --return-code-on-test-failure \
                --ctest-args --output-on-failure \
                "${scope_colcon_select[@]}"
        elif [[ "$mode" == "--fast" ]]; then
            colcon test \
                --event-handlers console_cohesion+ \
                --return-code-on-test-failure \
                --ctest-args -L 'tier1|gtest|lint' --output-on-failure \
                "${scope_colcon_select[@]}"
        else
            # --ci and --full both run every package test: tier 2 costs ~5s, so
            # splitting it out would buy nothing and leave a hole in the PR gate.
            colcon test \
                --event-handlers console_cohesion+ \
                --return-code-on-test-failure \
                --ctest-args --output-on-failure
        fi
        colcon test-result --verbose
    fi

    if find sim/tests -type f -name 'test_*.py' -print -quit 2>/dev/null | grep -q .; then
        echo "==> simulator unit tests"
        python3 -m pytest sim/tests
    fi

    if find scripts/tests -type f -name 'test_*.py' -print -quit 2>/dev/null | grep -q .; then
        echo "==> scripts unit tests"
        python3 -m pytest scripts/tests
    fi

    if find raceline/tests -type f -name 'test_*.py' -print -quit 2>/dev/null | grep -q .; then
        echo "==> raceline unit tests"
        # Its own uv project (ADR 0003's seam). PYTHONPATH is unset because the
        # ROS environment sourced above would otherwise sit ahead of the venv and
        # let rclpy import silently (RACELINE-1020, gotcha 24).
        env -u PYTHONPATH uv run --project raceline --locked pytest raceline/tests
    fi
fi

if [[ "$mode" == "--ci" ]] && [[ -f "$ci_system_test" ]]; then
    echo "==> system smoke test"
    python3 -m pytest "$ci_system_test"
fi

if [[ "$mode" == "--ready" ]]; then
    echo "==> system tests"
    if (( ready_whole_tree )); then
        python3 -m pytest tests/system
    else
        python3 -m pytest "${ready_system_tests[@]}"
    fi

    echo "==> acceptance tests"
    if (( ready_whole_tree )); then
        robot --pythonpath tests/lib --outputdir log/robot tests/acceptance
    elif (( ${#ready_robot_tags[@]} )); then
        robot_include=()
        for tag in "${ready_robot_tags[@]}"; do
            robot_include+=(--include "$tag")
        done
        robot --pythonpath tests/lib --outputdir log/robot \
            "${robot_include[@]}" tests/acceptance
    else
        # A Robot run whose --include matches nothing exits 252.
        echo "skipped (no acceptance test selected)"
    fi
fi

if [[ "$mode" == "--nightly-region" ]] && (( ${#region_system_tests[@]} )); then
    echo "==> system tests"
    python3 -m pytest "${region_system_tests[@]}"
fi

if [[ "$mode" == "--nightly-region" ]] && (( ${#region_robot_tests[@]} )); then
    echo "==> acceptance tests"
    # An empty --test list would run everything, so this is skipped when empty.
    robot_select=()
    for name in "${region_robot_tests[@]}"; do
        robot_select+=(--test "$name")
    done
    robot --pythonpath tests/lib --outputdir log/robot \
        "${robot_select[@]}" tests/acceptance
fi

if [[ "$mode" == "--nightly-region" ]] && (( ${#region_nightly_tests[@]} )); then
    echo "==> nightly cross-product"
    python3 -m pytest "${region_nightly_tests[@]}"
fi

if [[ "$mode" == "--full" || "$mode" == "--nightly" ]]; then
    if find tests/system -type f -name 'test_*.py' -print -quit | grep -q .; then
        echo "==> system tests"
        python3 -m pytest tests/system
    fi

    if find tests/acceptance -type f -name '*.robot' -print -quit | grep -q .; then
        echo "==> acceptance tests"
        robot --pythonpath tests/lib --outputdir log/robot tests/acceptance
    fi
fi

# Tier 5: the cross-product ADR 0005 keeps out of the gate, so that --fast,
# --ci and --full do not grow as implementations accumulate. Nothing here is
# part of "done"; what it buys is that a regression only the combination of
# track, implementation and seed shows up in is visible the next morning.
if [[ "$mode" == "--nightly" ]]; then
    if find tests/nightly -type f -name 'test_*.py' -print -quit | grep -q .; then
        echo "==> nightly cross-product"
        python3 -m pytest tests/nightly
    fi
fi

echo "==> ${mode#--} checks passed"
