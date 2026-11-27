#!/usr/bin/env python3
"""One continuous platoon run, narrated -- the presentation view of the project."""

from __future__ import annotations

import argparse
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, List, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.agents.platoon import PlatoonPipeline                   # noqa: E402
from platoon.analysis.kpi import (                                   # noqa: E402
    MIN_SAFE_CLEARANCE_M,
    MIN_SAFE_TTC_S,
)
from platoon.comms.channel import V2VChannelModel                    # noqa: E402
from platoon.config.manager import ConfigManager                     # noqa: E402
from platoon.core.exceptions import PlatoonError                     # noqa: E402
from platoon.sensors.factory import attach_sensors                   # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402
from platoon.telemetry.telemetry import TelemetryRecord              # noqa: E402

GREEN, RED, YELLOW, CYAN, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[36m", "\033[1m", "\033[2m", "\033[0m"
)

#: The excitation frequency the string-stability act sweeps, Hz. 15 s per
#: period sits in the band where a heavy platoon is least stable and is the
#: frequency every ACC/CACC comparison result in this project is quoted at.
_SINE_HZ = 1.0 / 15.0

#: Console status refresh, seconds of simulation time. Fast enough to look
#: live, slow enough that the terminal is readable while the CARLA window is
#: the thing being watched.
_STATUS_EVERY_S = 0.25


# Acts
@dataclass
class Act:
    """One continuous segment of the run."""

    key: str
    title: str
    #: What the audience should watch for while this act plays.
    watch: str
    duration_s: float
    #: Applied once, at the instant the act begins.
    begin: Optional[Callable[["Demo", float], None]] = None
    #: Records captured during this act, follower rows only.
    records: List[TelemetryRecord] = field(default_factory=list)
    started_at: float = 0.0

    @property
    def ended_at(self) -> float:
        return self.started_at + self.duration_s


@dataclass
class ActReport:
    """Everything measured about one act, ready to print."""

    key: str
    title: str
    mean_abs_gap_error: float
    peak_abs_gap_error: float
    min_gap: float
    min_ttc: float
    p99_comfort_jerk: float
    interventions: int
    collisions: int
    note: str = ""


class Demo:
    """Owns the run: the world, the platoon, the timeline and the narration."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        policy_gap = 6.0 if args.compact_gap else 8.0
        # ``--quick`` shortens observation windows, but never the settling,
        # outage or braking time needed for the manoeuvre to finish.  The old
        # blanket 0.5 multiplier advanced to the next act with the platoon
        # still in the previous transient and produced collisions.
        def duration(normal: float, quick: float) -> float:
            return quick if args.quick else normal

        self.acts: List[Act] = [
            Act("formation", "Settle at the cooperative gap",
                f"the trucks stabilise at {policy_gap:.1f} m + 0.6 s x speed",
                duration(30.0, 30.0), self._begin_formation),
            Act("cruise", "Steady cruise",
                "how tightly the gap is actually held once settled -- the "
                "baseline every later act is compared against",
                duration(12.0, 10.0), self._begin_cruise),
            Act("disturbance", "Repeatable speed disturbance at 0.067 Hz",
                "the leader changes speed gently while CACC holds both gaps",
                duration(45.0, 30.0), self._begin_sine),
            Act("blackout", "V2V blackout",
                "the CACC feedforward losing its source -- the platoon should "
                "widen its headway rather than keep following closely on faith",
                duration(32.0, 25.0), self._begin_blackout),
        ]
        self.reports: List[ActReport] = []
        self.sim: Optional[SimulationManager] = None
        self.pipeline: Optional[PlatoonPipeline] = None
        self.channel: Optional[V2VChannelModel] = None
        self.config = None
        self._last_status = -1e9
        # Terminal capabilities are per process, not per CARLA run.  These
        # fields must exist before the first status update in Act 1.
        self._tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self._status_width = 0
        self._t0 = 0.0

    # act transitions
    # Each installs a new leader programme on the SAME leader; nothing is
    # respawned. Speeds are chosen so consecutive acts join continuously.
    def _leader(self, **over):
        return replace(self.config.leader, **over)

    def _begin_formation(self, demo: "Demo", now: float) -> None:
        self.pipeline.leader.set_profile(
            self._leader(profile="constant", cruise_speed_kmh=60.0), now
        )

    def _begin_cruise(self, demo: "Demo", now: float) -> None:
        self.pipeline.leader.set_profile(
            self._leader(profile="constant", cruise_speed_kmh=60.0), now
        )

    def _begin_step(self, demo: "Demo", now: float) -> None:
        # event_time_s is relative to the act, so the step lands a few seconds
        # in -- long enough for the audience to see the steady state it leaves.
        self.pipeline.leader.set_profile(
            self._leader(profile="step", cruise_speed_kmh=80.0,
                         step_speed_kmh=60.0, event_time_s=6.0), now
        )

    def _begin_sine(self, demo: "Demo", now: float) -> None:
        self.pipeline.leader.set_profile(
            self._leader(profile="sine", cruise_speed_kmh=60.0,
                         sine_amplitude_kmh=1.5, sine_period_s=1.0 / _SINE_HZ,
                         event_time_s=0.0), now
        )

    def _begin_blackout(self, demo: "Demo", now: float) -> None:
        self.pipeline.leader.set_profile(
            self._leader(profile="constant", cruise_speed_kmh=60.0), now
        )
        # A total outage, not a dropout rate: the point is the platoon's
        # response to losing the link entirely, then getting it back.
        self.channel.add_outage(now + 4.0, now + 4.0 + 16.0)

    def _begin_cutin(self, demo: "Demo", now: float) -> None:
        self.pipeline.leader.set_profile(
            self._leader(profile="constant", cruise_speed_kmh=60.0), now
        )

    def _begin_brake(self, demo: "Demo", now: float) -> None:
        self.pipeline.leader.set_profile(
            self._leader(profile="brake", cruise_speed_kmh=60.0,
                         brake_decel=4.0, brake_duration_s=5.0,
                         event_time_s=6.0), now
        )

    # narration
    def _banner(self, index: int, act: Act) -> None:
        print(f"\n{BOLD}{CYAN}Act {index}/{len(self.acts)}  {act.title}{RESET}")
        print(f"{DIM}  t = {act.started_at - self._t0:5.1f}s .. "
              f"{act.ended_at - self._t0:5.1f}s{RESET}")
        print(f"{DIM}  watch: {act.watch}{RESET}")

    def _status(self, now: float, act: Act, records: Sequence[TelemetryRecord]) -> None:
        """One updating line, in place, while the act plays."""
        interval = _STATUS_EVERY_S if self._tty else _STATUS_EVERY_S * 20
        if now - self._last_status < interval:
            return
        self._last_status = now
        leader = records[0]
        gaps = " ".join(
            f"{r.gap:5.1f}" if r.gap is not None and math.isfinite(r.gap) else "   -- "
            for r in records[1:]
        )
        modes = {r.mode for r in records[1:]}
        mode = next(iter(modes)) if len(modes) == 1 else "mixed"
        degraded = any(getattr(r, "degraded", False) for r in records[1:])
        flag = "  DEGRADED" if degraded else ""
        line = (f"  t{now - self._t0:6.1f}s   lead {leader.speed * 3.6:5.1f} km/h"
                f"   gaps {gaps} m   {mode}{flag}")
        if self._tty:
            sys.stdout.write("\r" + line.ljust(self._status_width))
            self._status_width = max(self._status_width, len(line))
            sys.stdout.flush()
        else:
            print(f"{DIM}{line}{RESET}")

    def _clear_status(self) -> None:
        if self._tty and self._status_width:
            sys.stdout.write("\r" + " " * self._status_width + "\r")
            sys.stdout.flush()

    # measurement
    @staticmethod
    def _percentile(values: Sequence[float], fraction: float) -> float:
        """Nearest-rank percentile, matching the experiment KPI summaries."""
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(
            len(ordered) - 1,
            max(0, int(math.ceil(fraction * len(ordered))) - 1),
        )
        return ordered[index]

    @staticmethod
    def _measure(act: Act) -> ActReport:
        rows = [r for r in act.records if r.platoon_index > 0]
        errors = [abs(r.gap_error) for r in rows
                  if r.gap_error is not None and math.isfinite(r.gap_error)]
        gaps = [r.gap for r in rows if r.gap is not None and math.isfinite(r.gap)]
        ttcs = [r.ttc for r in rows if r.ttc is not None and math.isfinite(r.ttc)]
        jerks = [abs(r.jerk_comfort) for r in rows if r.jerk_comfort is not None]
        return ActReport(
            key=act.key,
            title=act.title,
            mean_abs_gap_error=sum(errors) / len(errors) if errors else float("nan"),
            peak_abs_gap_error=max(errors) if errors else float("nan"),
            min_gap=min(gaps) if gaps else float("nan"),
            min_ttc=min(ttcs) if ttcs else float("inf"),
            p99_comfort_jerk=Demo._percentile(jerks, 0.99),
            interventions=sum(1 for r in rows if r.safety_override),
            collisions=len({r.platoon_index for r in rows if r.collision}),
        )

    # the run
    def run(self) -> int:
        total = sum(a.duration_s for a in self.acts)
        manager = self._load_config(total)
        self.config = manager.config

        print(f"\n{BOLD}Cooperative truck platooning -- continuous demonstration{RESET}")
        print(f"{DIM}{'=' * 78}{RESET}")
        print(f"  platoon    : {self.config.platoon.size} vehicles, "
              f"{self.config.control.longitudinal.controller.upper()} on "
              f"{self.config.estimation.estimator} state")
        print(f"  spacing    : constant time headway, "
              f"{self.config.spacing.standstill_gap_m:.1f} m + "
              f"{self.config.spacing.time_headway_s:.2f} s x speed")
        print(f"  planner    : {self.config.control.planner}   "
              f"governor: {self.config.control.safety_monitor}   "
              f"V2V: {'on' if self.config.v2v.enabled else 'off'}")
        print(f"  duration   : {total:.0f} s of simulation, one continuous run, "
              f"no respawns")
        print(f"{DIM}{'=' * 78}{RESET}")

        with SimulationManager(manager) as sim:
            self.sim = sim
            self.channel = V2VChannelModel(
                self.config.v2v, rng=sim.seeds.rng("v2v_channel")
            )
            suites = {
                v.id: attach_sensors(sim.world, sim._registry, v,
                                     self.config.sensors,
                                     noise_seed=sim.seeds.seed_for("radar_noise"))
                for v in sim.vehicles
            }
            sim.prime_sensors(suites)
            self._t0 = sim.clock.sim_time

            self.pipeline = PlatoonPipeline(
                sim.vehicles, self.config, sim.world.get_map(),
                profile_start_time=sim.clock.sim_time,
                traffic_manager=sim.traffic_manager,
                sensor_suites=suites, channel=self.channel,
            )

            clock = self._t0
            for number, act in enumerate(self.acts, start=1):
                act.started_at = clock
                clock = act.ended_at
                self._banner(number, act)
                if act.begin is not None:
                    act.begin(self, act.started_at)

                while sim.should_continue() and sim.clock.sim_time < act.ended_at:
                    snapshot = sim.tick()
                    records = self.pipeline.tick(snapshot)
                    for record in records:
                        sim.data_logger.write(record)
                    act.records.extend(records)
                    self._status(snapshot.sim_time, act, records)

                sys.stdout.write("\r" + " " * 100 + "\r")
                report = self._measure(act)
                self.reports.append(report)
                self._print_act_result(act, report)

            self.run_dir = sim.run.run_dir

        self._print_report()
        return 0 if self._passed() else 1

    def _print_act_result(self, act: Act, report: ActReport) -> None:
        bits = [
            f"gap error {report.mean_abs_gap_error:.2f} m mean, "
            f"{report.peak_abs_gap_error:.2f} m peak",
            f"min gap {report.min_gap:.2f} m",
        ]
        if math.isfinite(report.min_ttc):
            bits.append(f"min TTC {report.min_ttc:.2f} s")
        if report.interventions:
            bits.append(f"{YELLOW}{report.interventions} governor "
                        f"interventions{RESET}")
        if report.collisions:
            bits.append(f"{RED}{report.collisions} COLLISION{RESET}")
        print(f"  {GREEN}done{RESET}  " + "   ".join(bits))

    # report
    def _judged(self) -> List[ActReport]:
        """Acts the KPIs are judged on.

        Formation is excluded and said so: the platoon is deliberately closing
        a gap it was spawned with, so its spacing error describes the spawn,
        not the controller. Every other act is judged.
        """
        return [r for r in self.reports if r.key != "formation"]

    def _passed(self) -> bool:
        jerk_limit = self.config.control.longitudinal.max_jerk
        return all(
            r.collisions == 0
            and (math.isnan(r.min_gap) or r.min_gap > MIN_SAFE_CLEARANCE_M)
            and r.min_ttc > MIN_SAFE_TTC_S
            and r.p99_comfort_jerk <= jerk_limit
            for r in self._judged()
        )

    def _print_report(self) -> None:
        print(f"\n{DIM}{'=' * 78}{RESET}")
        print(f"{BOLD}Measured over the whole run{RESET}\n")
        header = (f"  {'act':<26s} {'gap err':>9s} {'peak':>7s} {'min gap':>8s} "
                  f"{'min TTC':>8s} {'jerk99':>7s} {'gov':>4s}")
        print(f"{DIM}{header}{RESET}")
        for report in self.reports:
            ttc = ("     inf" if math.isinf(report.min_ttc)
                   else f"{report.min_ttc:7.2f}s")
            flag = f" {RED}COLLISION{RESET}" if report.collisions else ""
            excluded = f" {DIM}(not judged){RESET}" if report.key == "formation" else ""
            print(f"  {report.title:<26s} {report.mean_abs_gap_error:8.2f}m "
                  f"{report.peak_abs_gap_error:6.2f}m {report.min_gap:7.2f}m "
                  f"{ttc} {report.p99_comfort_jerk:6.2f} {report.interventions:4d}"
                  f"{flag}{excluded}")

        judged = self._judged()
        worst_gap = min((r.min_gap for r in judged if not math.isnan(r.min_gap)),
                        default=float("nan"))
        worst_ttc = min((r.min_ttc for r in judged), default=float("inf"))
        worst_jerk = max((r.p99_comfort_jerk for r in judged), default=0.0)
        collisions = sum(r.collisions for r in judged)

        print(f"\n{BOLD}Against the project's criteria{RESET}\n")
        self._criterion("no collisions", collisions == 0,
                        f"{collisions} recorded")
        self._criterion(f"minimum clearance > {MIN_SAFE_CLEARANCE_M:.1f} m",
                        math.isnan(worst_gap) or worst_gap > MIN_SAFE_CLEARANCE_M,
                        f"worst {worst_gap:.2f} m")
        self._criterion(f"minimum TTC > {MIN_SAFE_TTC_S:.1f} s",
                        worst_ttc > MIN_SAFE_TTC_S,
                        "worst inf" if math.isinf(worst_ttc)
                        else f"worst {worst_ttc:.2f} s")
        jerk_limit = self.config.control.longitudinal.max_jerk
        self._criterion(f"comfort jerk p99 <= {jerk_limit:.1f} m/s^3",
                        worst_jerk <= jerk_limit,
                        f"worst {worst_jerk:.2f} m/s^3")

        print(f"\n{DIM}  telemetry: {self.run_dir}{RESET}")
        verdict = (f"{GREEN}{BOLD}run completed, safety criteria met{RESET}"
                   if self._passed() else
                   f"{YELLOW}{BOLD}run completed with criteria unmet -- see the "
                   f"table above{RESET}")
        print(f"\n{verdict}\n")

    @staticmethod
    def _criterion(name: str, ok: bool, detail: str) -> None:
        mark = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
        print(f"  [{mark}] {name:<40s} {DIM}{detail}{RESET}")

    # configuration
    def _load_config(self, total_s: float):
        """The live-validated cooperative configuration plus demo-only sizing."""
        dt = 0.05
        standstill_gap_m = 6.0 if self.args.compact_gap else 8.0
        initial_gap_m = 16.0 if self.args.compact_gap else 18.0
        experiment_name = (
            "demo_compact_gap_experimental"
            if self.args.compact_gap else "demo_showcase"
        )
        overrides = [
            f"simulation.max_ticks={int(total_s / dt) + 200}",
            "platoon.size=3",
            # Spawned AT cruise, as every scenario configuration in this project
            # does. Starting from rest looked more dramatic and was a bad
            # demonstration: the followers spend the first twenty seconds
            # unable to match a leader accelerating on an uncalibrated
            # actuator model, the gaps blow out past 60 m, and every act after
            # it inherits a platoon that never formed. The opening act is a
            # settle to the policy gap, not a standing start.
            "platoon.initial_speed_kmh=60.0",
            f"platoon.initial_gap_m={initial_gap_m}",
            "platoon.target_cruise_kmh=60.0",
            "leader.cruise_speed_kmh=60.0",
            # ``--compact-gap`` is deliberately an experimental comparison,
            # not a new default. It changes only the standstill term: the
            # 0.6 s nominal and 1.4 s degraded headways remain intact.
            f"spacing.standstill_gap_m={standstill_gap_m}",
            # The presentation instructions start CARLA directly on Town04.
            # Reloading the already-correct map adds unnecessary GPU and memory
            # overhead and reduced simulator stability during validation.
            "carla.reload_map=false",
            "cutin.enabled=false",
            "control.planner=comm_aware",
            "control.safety_monitor=ttc",
            "logging.console_level=WARNING",
            f"logging.output_root={self.args.output_root}",
            f"experiment.name={experiment_name}",
            # The whole run is the analysis window; each act is measured over
            # its own span, so a global settle window would only hide the
            # formation act this script already excludes by name.
            "experiment.kpi_settle_s=0.0",
        ]
        if self.args.render is False:
            overrides.append("simulation.no_rendering_mode=true")
        if self.args.set:
            overrides.extend(self.args.set)
        return ConfigManager.load(
            _ROOT / "configs" / "scenarios" / "acc_cacc_live_string_stability.yaml",
            set_args=overrides,
        )


def _offline_context():
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla

    from platoon.simulation.carla_api import using_carla_module

    return using_carla_module(fake_carla)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One continuous, narrated platoon run for presentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--offline", action="store_true",
                        help="run against the in-memory fake; no simulator needed")
    parser.add_argument("--quick", action="store_true",
                        help="shorten observation windows without truncating manoeuvres")
    parser.add_argument(
        "--compact-gap", action="store_true",
        help=("experimental 6 m + 0.6 s gap (16 m at 60 km/h); "
              "keeps CACC and V2V fallback settings unchanged"),
    )
    parser.add_argument("--no-render", dest="render", action="store_false",
                        help="disable rendering (faster; nothing to watch)")
    parser.add_argument("--output-root", default=str(_ROOT / "runs" / "demo"),
                        help="where the run's telemetry is written")
    parser.add_argument("--set", action="append", default=[],
                        help="extra config override, repeatable")
    parser.set_defaults(render=True)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    context = _offline_context() if args.offline else nullcontext()
    started = time.perf_counter()
    try:
        with context:
            code = Demo(args).run()
    except PlatoonError as exc:
        print(f"\n{RED}{type(exc).__name__}:{RESET} {exc}")
        return 2
    except KeyboardInterrupt:
        print(f"\n{YELLOW}interrupted{RESET}")
        return 130
    print(f"{DIM}  {time.perf_counter() - started:.1f} s wall clock{RESET}\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
