#!/usr/bin/env python3
"""Run the MemoryPool demo in its three modes and write a comparison report.

Modes:  member        -m m
        member_local  -m m -u
        pool          -m p

Measured per run: wall time, CPU time (user + system), peak resident memory,
page faults, resident memory over time and CPU time per thread name.

Output (in --out): report.html (self-contained), runs.csv, results.json, logs/.

Linux only (reads /proc). Needs Python 3.8 or newer and no extra packages.

Example:
  ./compare_modes.py --demo build/bin/Release/demo --loops 1000 --cv-threads default 1
"""

import argparse
import csv
import datetime
import html
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

MODES = [
    # key, label, arguments
    ("member", "Member", ["-m", "m"]),
    ("local", "Member, local Mats", ["-m", "m", "-u"]),
    ("pool", "Pool", ["-m", "p"]),
]
LABEL = {key: label for key, label, _ in MODES}
CLOCK_TICKS = os.sysconf("SC_CLK_TCK")
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
MB = 1e6

# Forces glibc to give large blocks back to the OS as soon as they are freed.
RETURN_MEMORY_ENV = {"MALLOC_MMAP_THRESHOLD_": "131072"}


# ---------------------------------------------------------------- measuring --

def read_rss(pid):
    """Resident memory of a process in bytes, or None if it has gone."""
    try:
        with open(f"/proc/{pid}/statm") as f:
            return int(f.read().split()[1]) * PAGE_SIZE
    except (OSError, IndexError, ValueError):
        return None


def read_threads(pid, seen):
    """Record (name, CPU seconds) for every live thread into seen[tid]."""
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return
    for tid in tids:
        try:
            with open(f"/proc/{pid}/task/{tid}/stat") as f:
                line = f.read()
        except OSError:
            continue
        # The name is in parentheses and may itself contain spaces.
        name = line[line.index("(") + 1:line.rindex(")")]
        fields = line[line.rindex(")") + 2:].split()
        ticks = int(fields[11]) + int(fields[12])  # utime + stime
        seen[tid] = (name, ticks / CLOCK_TICKS)


def run_once(command, env, log_path, interval):
    """Run the demo once and return its measurements."""
    rss, threads = [], {}
    with open(log_path, "wb") as log:
        start = time.monotonic()
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        while True:
            pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                break
            value = read_rss(proc.pid)
            if value:
                rss.append((time.monotonic() - start, value))
            read_threads(proc.pid, threads)
            time.sleep(interval)
        wall = time.monotonic() - start
    proc.returncode = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
    output = Path(log_path).read_text(errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"demo exited with {proc.returncode}: {' '.join(command)}\n{output[-2000:]}")

    by_name = {}
    for name, seconds in threads.values():
        total, count = by_name.get(name, (0.0, 0))
        by_name[name] = (total + seconds, count + 1)

    result = {
        "wall_s": wall,
        "user_s": usage.ru_utime,
        "sys_s": usage.ru_stime,
        "cpu_s": usage.ru_utime + usage.ru_stime,
        "peak_mb": usage.ru_maxrss * 1024 / MB,
        "minor_faults": usage.ru_minflt,
        "major_faults": usage.ru_majflt,
        "threads": by_name,
        "rss": [(t, v / MB) for t, v in rss],
    }
    result.update(parse_output(output))
    return result


def parse_output(text):
    """Pick the scratch-memory figures out of what the demo prints."""
    found = {}
    patterns = {
        "members_mib": r"class members\s*:\s*([\d.]+)",
        "pool_mib": r"memory pool\s*:\s*([\d.]+)",
        "violations": r"violations\s+(\d+)",
        "fallbacks": r"fallbacks\s+(\d+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            found[key] = float(match.group(1))
    return found


def steady_rss(samples):
    """Memory samples without start-up (first 10%) and shutdown (last 5%)."""
    n = len(samples)
    values = [v for _, v in samples[n // 10: n - n // 20]]
    return sorted(values or [v for _, v in samples])


def percentile(values, fraction):
    return values[int(fraction * (len(values) - 1))] if values else 0.0


def summarise(runs):
    """Median, minimum and maximum of each measure over repeated runs."""
    summary = {}
    for key in ("wall_s", "user_s", "sys_s", "cpu_s", "peak_mb", "minor_faults"):
        values = [r[key] for r in runs]
        summary[key] = (statistics.median(values), min(values), max(values))
    low, high = [], []
    for r in runs:
        values = steady_rss(r["rss"])
        low.append(percentile(values, 0.05))
        high.append(percentile(values, 0.95))
    summary["rss_low_mb"] = statistics.median(low) if low else 0.0
    summary["rss_high_mb"] = statistics.median(high) if high else 0.0

    names = sorted({name for r in runs for name in r["threads"]})
    summary["threads"] = {
        name: (
            statistics.median([r["threads"].get(name, (0.0, 0))[0] for r in runs]),
            max(r["threads"].get(name, (0.0, 0))[1] for r in runs),
        )
        for name in names
    }
    for key in ("members_mib", "pool_mib", "violations", "fallbacks"):
        values = [r[key] for r in runs if key in r]
        if values:
            summary[key] = max(values)
    return summary


# -------------------------------------------------------------- environment --

def build_type(demo):
    """CMAKE_BUILD_TYPE of the build that produced the demo, as far as known."""
    for folder in Path(demo).resolve().parents:
        cache = folder / "CMakeCache.txt"
        if cache.exists():
            match = re.search(r"^CMAKE_BUILD_TYPE:\w+=(\w*)", cache.read_text(errors="replace"), re.M)
            if match and match.group(1):
                return match.group(1)
    for part in Path(demo).resolve().parts:
        if part.lower() in ("debug", "release", "relwithdebinfo", "minsizerel"):
            return part
    return "unknown"


def describe_machine(demo):
    cpu = platform.processor() or platform.machine()
    try:
        match = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
        if match:
            cpu = match.group(1).strip()
    except OSError:
        pass
    memory = os.sysconf("SC_PHYS_PAGES") * PAGE_SIZE / 1024 ** 3
    return {
        "Date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Host": platform.node(),
        "System": f"{platform.system()} {platform.release()}",
        "C library": " ".join(platform.libc_ver()),
        "CPU": f"{cpu} ({len(os.sched_getaffinity(0))} usable)",
        "Memory": f"{memory:.1f} GiB",
        "Demo": str(Path(demo).resolve()),
        "Build type": build_type(demo),
    }


# ------------------------------------------------------------------- report --

def nice_ceiling(value):
    """A round axis maximum at or above value."""
    if value <= 0:
        return 1.0
    magnitude = 10 ** (len(str(int(value))) - 1) if value >= 1 else 0.1
    for step in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if value <= step * magnitude:
            return step * magnitude
    return 10 * magnitude


def short_number(value):
    if value >= 1e6:
        return f"{value / 1e6:.2f}M"
    if value >= 1e4:
        return f"{value / 1e3:.0f}k"
    if value >= 100:
        return f"{value:.0f}"
    return f"{value:.2f}"


def bar_chart(title, unit, rows, note=""):
    """Horizontal bars: rows are (mode, median, min, max)."""
    width, left, right, row_h = 640, 150, 90, 34
    top = max(high for _, _, _, high in rows)
    axis = nice_ceiling(top)
    scale = (width - left - right) / axis
    parts = []
    for i, (mode, median, low, high) in enumerate(rows):
        y = i * row_h + 6
        length = max(median * scale, 1)
        radius = min(4, length)
        tip = f"{LABEL[mode]}: median {median:,.2f} {unit} (min {low:,.2f}, max {high:,.2f})"
        parts.append(
            f'<g class="mark"><title>{html.escape(tip)}</title>'
            f'<rect x="0" y="{y - 4}" width="{width}" height="{row_h - 4}" fill="transparent"/>'
            f'<text x="{left - 8}" y="{y + 15}" text-anchor="end">{html.escape(LABEL[mode])}</text>'
            f'<path class="f-{mode}" d="M{left},{y} h{length - radius} q{radius},0 {radius},{radius} '
            f'v{20 - 2 * radius} q0,{radius} {-radius},{radius} h{-(length - radius)} z"/>')
        if high > low:
            x1, x2 = left + low * scale, left + high * scale
            parts.append(
                f'<path class="whisker" d="M{x1},{y + 10} H{x2} M{x1},{y + 5} v10 M{x2},{y + 5} v10"/>')
        parts.append(
            f'<text class="value" x="{left + max(length, high * scale) + 8}" y="{y + 15}">'
            f'{short_number(median)}</text></g>')
    height = len(rows) * row_h + 6
    return (
        f'<figure><figcaption><b>{html.escape(title)}</b> <span>{html.escape(unit)}'
        f'{" &middot; " + html.escape(note) if note else ""}</span></figcaption>'
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">'
        f'<path class="axis" d="M{left},0 V{height - 4}"/>{"".join(parts)}</svg></figure>')


def thin(samples, buckets=300):
    """Reduce samples for drawing, keeping each bucket's minimum and maximum."""
    if len(samples) <= buckets * 2:
        return samples
    size = len(samples) / buckets
    out = []
    for i in range(buckets):
        chunk = samples[int(i * size): int((i + 1) * size)]
        if chunk:
            low = min(chunk, key=lambda s: s[1])
            high = max(chunk, key=lambda s: s[1])
            out.extend(sorted({low, high}))
    return out


def line_charts(series):
    """One small chart of memory over time per mode, all on the same axes."""
    end = max((s[-1][0] for s in series.values() if s), default=1.0)
    top = nice_ceiling(max((v for s in series.values() for _, v in s), default=1.0))
    width, height, left, bottom, head = 640, 134, 50, 20, 14
    charts = []
    for mode, samples in series.items():
        points = " ".join(
            f"{left + t / end * (width - left - 8):.1f},{(height - bottom - head) * (1 - v / top) + head:.1f}"
            for t, v in thin(samples))
        grid = "".join(
            f'<path class="grid" d="M{left},{y} H{width - 8}"/>'
            f'<text x="{left - 6}" y="{y + 4}" text-anchor="end">{label:.0f}</text>'
            for y, label in (((height - bottom - head) * (1 - f) + head, top * f) for f in (0, 0.5, 1)))
        charts.append(
            f'<figure><figcaption><i class="key b-{mode}"></i><b>{html.escape(LABEL[mode])}</b>'
            f'</figcaption><svg viewBox="0 0 {width} {height}" role="img" data-end="{end}" '
            f'data-left="{left}" data-points="{html.escape(json.dumps([[round(t, 3), round(v, 1)] for t, v in thin(samples)]))}">'
            f'{grid}<polyline class="line s-{mode}" points="{points}"/>'
            f'<path class="cross" d=""/><text class="readout" x="{width - 8}" y="12" text-anchor="end"></text>'
            f'<text x="{left}" y="{height - 4}">0 s</text>'
            f'<text x="{width - 8}" y="{height - 4}" text-anchor="end">{end:.1f} s</text></svg></figure>')
    return "".join(charts)


def table(header, rows):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def change(value, base):
    return f"{(value - base) / base * 100:+.0f}%" if base else "-"


def findings(summary):
    """Plain statements that follow directly from the measured numbers."""
    out = []
    for key, what, unit in (("cpu_s", "CPU time", "s"), ("peak_mb", "peak memory", "MB")):
        ranked = sorted(summary, key=lambda m: summary[m][key][0])
        best, second = ranked[0], ranked[1] if len(ranked) > 1 else None
        text = f"Lowest {what}: {LABEL[best]} ({summary[best][key][0]:.1f} {unit})."
        if second:
            if summary[best][key][2] >= summary[second][key][1]:
                text += f" Its range overlaps {LABEL[second]}, so treat the two as level."
            else:
                gap = summary[second][key][0] - summary[best][key][0]
                text += f" Next is {LABEL[second]}, {gap:.1f} {unit} higher, with no overlap between runs."
        out.append(text)
    swings = {m: s["rss_high_mb"] - s["rss_low_mb"] for m, s in summary.items()}
    moving = [f"{LABEL[m]} ({v:.0f} MB)" for m, v in swings.items() if v >= 5]
    out.append("Memory moved by 5 MB or more during the run in: " + ", ".join(moving) + "."
               if moving else "Memory stayed within 5 MB during the run in every mode.")
    bad = {m: s for m, s in summary.items() if s.get("violations") or s.get("fallbacks")}
    for mode, s in bad.items():
        out.append(f"Warning: {LABEL[mode]} reported {s.get('violations', 0):.0f} violations "
                   f"and {s.get('fallbacks', 0):.0f} fallbacks.")
    return out


def scenario_section(name, summary, series):
    modes = list(summary)
    pool = summary.get("pool")

    def rows(key):
        return [(m, *summary[m][key]) for m in modes]

    main = []
    for m in modes:
        s = summary[m]
        main.append([
            LABEL[m],
            f"{s['cpu_s'][0]:.2f}",
            change(s["cpu_s"][0], pool["cpu_s"][0]) if pool and m != "pool" else "-",
            f"{s['user_s'][0]:.2f} / {s['sys_s'][0]:.2f}",
            f"{s['wall_s'][0]:.2f}",
            f"{s['peak_mb'][0]:.1f}",
            change(s["peak_mb"][0], pool["peak_mb"][0]) if pool and m != "pool" else "-",
            f"{s['rss_low_mb']:.0f} - {s['rss_high_mb']:.0f}",
            f"{s['minor_faults'][0]:,.0f}",
        ])

    names = sorted({n for s in summary.values() for n in s["threads"]},
                   key=lambda n: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", n)])
    thread_rows = []
    for n in names:
        row = [n]
        for m in modes:
            seconds, count = summary[m]["threads"].get(n, (0.0, 0))
            row.append(f"{seconds:.2f}" + (f" ({count} threads)" if count > 1 else ""))
        thread_rows.append(row)

    scratch = [[LABEL[m], summary[m].get("members_mib", "-"), summary[m].get("pool_mib", "-")]
               for m in modes]

    return "".join([
        f"<section><h2>{html.escape(name)}</h2>",
        "<ul>" + "".join(f"<li>{html.escape(t)}</li>" for t in findings(summary)) + "</ul>",
        table(["Mode", "CPU s", "vs pool", "user / sys s", "wall s", "Peak MB", "vs pool",
               "Memory during run, MB (5th-95th pct)", "Minor page faults"], main),
        bar_chart("CPU time", "seconds", rows("cpu_s"), "median, whiskers show min and max"),
        bar_chart("Peak resident memory", "MB", rows("peak_mb")),
        bar_chart("Minor page faults", "count", rows("minor_faults")),
        "<h3>Resident memory over time (MB, first run of each mode)</h3>",
        line_charts(series),
        "<h3>CPU seconds by thread name</h3>",
        table(["Thread"] + [LABEL[m] for m in modes], thread_rows),
        "<p class='muted'>Sampled from /proc, so the last few milliseconds of a thread can be missed. "
        "A thread created by a pipeline thread inherits its name unless it sets its own.</p>",
        "<h3>Scratch memory reported by the demo (MiB)</h3>",
        table(["Mode", "Class members", "Memory pool"], scratch),
        "</section>",
    ])


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MemoryPool demo: mode comparison</title>
<style>
:root{--bg:#fff;--ink:#161616;--muted:#666;--rule:#ddd;--member:#257de0;--local:#f47230;--pool:#00b894}
@media (prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--muted:#9c9c9c;--rule:#3a3a3a;
--member:#338ced;--local:#e76624;--pool:#00a888}}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:0 auto;padding:24px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin-top:40px;border-bottom:1px solid var(--rule)}
h3{font-size:16px;margin-top:28px}.muted{color:var(--muted);font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--rule);padding:6px 8px;text-align:right}
th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}
figure{margin:20px 0}figcaption span{color:var(--muted);font-size:13px}
svg{width:100%;height:auto;display:block}svg text{fill:var(--ink);font-size:12px}
.f-member{fill:var(--member)}.f-local{fill:var(--local)}.f-pool{fill:var(--pool)}
.b-member{background:var(--member)}.b-local{background:var(--local)}.b-pool{background:var(--pool)}
.s-member{stroke:var(--member)}.s-local{stroke:var(--local)}.s-pool{stroke:var(--pool)}
.key{display:inline-block;width:10px;height:10px;margin-right:6px;border-radius:2px}
.line{fill:none;stroke-width:2;stroke-linejoin:round}.axis,.grid{stroke:var(--rule);fill:none}
.cross{stroke:var(--muted);fill:none}.whisker{stroke:var(--ink);fill:none;stroke-width:1}
.mark:hover path[class^="f-"]{opacity:.8}
</style></head><body>
<h1>MemoryPool demo: mode comparison</h1>
<p class="muted">__SUBTITLE__</p>
__BODY__
<h2>How this was measured</h2>
<p>Each mode was run __REPEATS__ time(s), alternating between modes. Figures are medians. CPU time is
user plus system time of the whole process. Peak memory is the process's maximum resident set size.
The demo sleeps between loops, so wall time includes that pause and CPU time does not.</p>
__MACHINE__
<script>
// Crosshair and value readout on the memory-over-time charts.
document.querySelectorAll('svg[data-points]').forEach(function (svg) {
  var points = JSON.parse(svg.dataset.points), end = +svg.dataset.end, left = +svg.dataset.left;
  var cross = svg.querySelector('.cross'), out = svg.querySelector('.readout');
  svg.addEventListener('pointermove', function (e) {
    var box = svg.getBoundingClientRect();
    var x = (e.clientX - box.left) / box.width * 640;
    var t = Math.max(0, Math.min(end, (x - left) / (632 - left) * end));
    var best = points.reduce(function (a, b) { return Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a; });
    var px = left + best[0] / end * (632 - left);
    cross.setAttribute('d', 'M' + px + ',14 V114');
    out.textContent = best[0].toFixed(2) + ' s: ' + best[1].toFixed(1) + ' MB';
  });
  svg.addEventListener('pointerleave', function () { cross.setAttribute('d', ''); out.textContent = ''; });
});
</script>
</body></html>
"""


# --------------------------------------------------------------------- main --

def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", default="build/bin/Release/demo", help="path to the demo executable")
    parser.add_argument("--threads", type=int, default=3, help="pipeline threads, demo -t (default 3)")
    parser.add_argument("--loops", type=int, default=1000, help="loops, demo -l (default 1000)")
    parser.add_argument("--repeats", type=int, default=5, help="runs of each mode (default 5)")
    parser.add_argument("--cv-threads", nargs="+", default=["default", "1"], metavar="N",
                        help="values for the demo's --cv_threads; 'default' omits the option "
                             "(default: default 1)")
    parser.add_argument("--return-memory", action="store_true",
                        help="add scenarios where glibc returns large blocks to the OS on free")
    parser.add_argument("--input", help="input image, demo -i")
    parser.add_argument("--input-dir", help="input directory, demo -id (sets the loop count)")
    parser.add_argument("--interval", type=float, default=0.01, help="sampling period in seconds")
    parser.add_argument("--out", default="mode_report", help="output folder (default mode_report)")
    args = parser.parse_args()
    if args.repeats < 1 or args.loops < 1 or args.threads < 1:
        parser.error("--repeats, --loops and --threads must be at least 1")
    for value in args.cv_threads:
        if value != "default" and not value.isdigit():
            parser.error(f"--cv-threads takes numbers or 'default', not {value!r}")
    return args


def main():
    args = parse_args()
    if not sys.platform.startswith("linux"):
        sys.exit("This script needs Linux.")
    demo = Path(args.demo).resolve()
    if not (demo.is_file() and os.access(demo, os.X_OK)):
        sys.exit(f"Demo not found or not executable: {args.demo} (use --demo)")

    out = Path(args.out)
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    machine = describe_machine(demo)
    if machine["Build type"].lower() != "release":
        print(f"WARNING: build type is {machine['Build type']}; compare modes with a Release build.")

    # A variable left over in the shell would silently change the results.
    base_env = {k: v for k, v in os.environ.items()
                if not k.startswith("MALLOC_") and k != "GLIBC_TUNABLES"}

    common = ["-t", str(args.threads), "-l", str(args.loops)]
    if args.input:
        common += ["-i", str(Path(args.input).resolve())]
    if args.input_dir:
        common += ["-id", str(Path(args.input_dir).resolve())]

    scenarios = []
    allocators = [("", {})]
    if args.return_memory:
        allocators.append((", memory returned on free", RETURN_MEMORY_ENV))
    for suffix, extra_env in allocators:
        for value in args.cv_threads:
            extra_args = [] if value == "default" else ["--cv_threads", value]
            scenarios.append((f"OpenCV threads: {value}{suffix}", extra_args, extra_env))

    total = len(scenarios) * len(MODES) * args.repeats
    done = 0
    sections, csv_rows, everything = [], [], []
    for index, (name, extra_args, extra_env) in enumerate(scenarios):
        runs = {key: [] for key, _, _ in MODES}
        for repeat in range(args.repeats):
            # Rotate the order so that no mode always runs first.
            shift = repeat % len(MODES)
            for key, label, mode_args in MODES[shift:] + MODES[:shift]:
                done += 1
                command = [str(demo), *mode_args, *common, *extra_args]
                print(f"[{done}/{total}] {name} | {label} | run {repeat + 1}", flush=True)
                try:
                    result = run_once(command, {**base_env, **extra_env},
                                      logs / f"s{index}_{key}_{repeat}.log", args.interval)
                except (RuntimeError, OSError) as error:
                    sys.exit(str(error))
                runs[key].append(result)
                csv_rows.append({
                    "scenario": name, "mode": key, "run": repeat + 1,
                    **{k: result[k] for k in ("cpu_s", "user_s", "sys_s", "wall_s", "peak_mb",
                                              "minor_faults", "major_faults")},
                })
        summary = {key: summarise(runs[key]) for key in runs}
        series = {key: runs[key][0]["rss"] for key in runs}
        sections.append(scenario_section(name, summary, series))
        everything.append({"scenario": name, "summary": summary, "runs": runs})

        print(f"\n{name}\n{'mode':22}{'CPU s':>8}{'wall s':>8}{'peak MB':>9}{'faults':>12}")
        for key, s in summary.items():
            print(f"{LABEL[key]:22}{s['cpu_s'][0]:8.2f}{s['wall_s'][0]:8.2f}"
                  f"{s['peak_mb'][0]:9.1f}{s['minor_faults'][0]:12,.0f}")
        print()

    subtitle = (f"{args.threads} pipeline threads, {args.loops} loops, {machine['Build type']} build, "
                f"{machine['Date']}")
    if args.input_dir:
        subtitle = subtitle.replace(f"{args.loops} loops", "one loop per input image")
    page = (PAGE.replace("__SUBTITLE__", html.escape(subtitle))
            .replace("__REPEATS__", str(args.repeats))
            .replace("__MACHINE__", table(["Item", "Value"], list(machine.items())))
            .replace("__BODY__", "".join(sections)))
    (out / "report.html").write_text(page, encoding="utf-8")
    (out / "results.json").write_text(json.dumps({"machine": machine, "scenarios": everything}))
    with open(out / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Report: {(out / 'report.html').resolve()}")


if __name__ == "__main__":
    main()
