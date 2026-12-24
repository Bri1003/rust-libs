"""Changes one thing of haul at a time, and says which test sees it.

    run.py <mutants.json> <shard> <shards> <windows|others>
"""
import json, re, subprocess, sys, time
from pathlib import Path

listed, shard, shards, which = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
CRATE = Path("crates/haul")
LONG = """a_disk_that_is_slow_for_a_while_does_not_open_the_window
the_window_is_found_from_bursts_too a_thread_that_is_late_does_not_keep_the_window_small
the_measured_window_is_enough_for_every_disk whatever_happens_each_read_has_one_right_outcome
reads_that_never_end_do_not_stop_the_others the_urgent_leave_the_rest_to_the_others
an_urgent_read_is_quick_with_the_disk_at_full_speed a_thread_that_is_very_late_opens_the_window
reads_from_memory_leave_no_more_on_the_disk
a_disk_that_stops_has_a_window_of_reads others_go_on_without_a_call a_read_that_never_ends_keeps_nobody_awake the_urgent_go_on_without_a_call_too""".split()


def build(target):
    done = subprocess.run(
        ["cargo", "test", "-p", "haul", "--no-run", "--message-format=json", *target],
        capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        return None, " / ".join(re.findall(r"^error.*", done.stderr, re.M)[:2])
    for line in done.stdout.splitlines():
        made = json.loads(line)
        if made.get("executable") and made.get("target", {}).get("test"):
            name = made["executable"]
    return name, ""


def run(program, args, limit):
    log = Path("log.txt")
    with log.open("wb") as out:
        child = subprocess.Popen([program, *args], stdout=out, stderr=subprocess.STDOUT, cwd=CRATE)
        try:
            code = child.wait(limit)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            code = "hang"
    text = log.read_text("utf-8", "replace")
    red = sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED", text, re.M)))
    if code == 0:
        return None
    why = re.findall(r"panicked at ([^\n]*)\n([^\n]*)", text)
    slow = re.findall(r"^test (\S+) has been running", text, re.M)
    slow = [test for test in slow if f"test {test} ... ok" not in text]
    say = " ".join(why[-1])[:200] if why else text[-200:].replace("\n", " ")
    kind = "HANG" if code == "hang" else "red" if red else f"exit {code}"
    return f"{kind} {', '.join(red[:5])} [{', '.join(slow[:3])}] | {say}"


def lib(own):
    program, error = build(["--lib"])
    if not program:
        return "NO BUILD " + error
    skip = [word for test in LONG for word in ("--skip", test)]
    first = run(program, [own], 90) if own else None
    return first or run(program, skip, 200) or run(program, LONG, 500)


def other(name):
    program, error = build(["--test", name])
    return run(program, [], 300) if program else "NO BUILD " + error


mutants = json.loads(Path(listed).read_text("utf-8"))
mutants = [m for m in mutants if (m["file"].endswith("windows.rs") or "on" in m) == (which == "windows")]
for mutant in mutants[shard::shards]:
    path, start = CRATE / mutant["file"], time.time()
    text = path.read_text("utf-8")
    assert text.count(mutant["from"]) == 1, mutant["name"]
    path.write_text(text.replace(mutant["from"], mutant["to"]), "utf-8", newline="\n")
    seen = []
    if mutant["test"] in ("lib", "both"):
        stem = Path(mutant["file"]).stem
        own = {"gauge": "gauge::", "store": "store::", "heap": "heap::", "index": "index::",
               "plan": "plan::", "pool": "pool::", "unix": "os::", "windows": "os::"}.get(stem)
        seen.append(lib(own))
    if mutant["test"] in ("loom", "both"):
        seen.append(other("loom"))
    if mutant["test"] == "allocation":
        seen.append(other("allocation"))
    path.write_text(text, "utf-8", newline="\n")
    found = [one for one in seen if one]
    verdict = " ;; ".join(found) if found else "SURVIVES"
    print(f"MUTANT {mutant['name']} [{mutant['file']}] {time.time() - start:.0f} s: {verdict}", flush=True)
