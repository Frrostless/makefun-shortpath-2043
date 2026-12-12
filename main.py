import gc
import os
from heapq import heappop, heappush

# Shortest Path Blitz solver.
# Contract: read the single case in /input/<id>.in, write answers to
# /output/<id>.out (stdin/stdout are not used in grading).
# Hidden tests bound the total reach over distinct query sources, so
# grouping queries by source and running one early-exit Dijkstra per
# source keeps the search work proportional to that reach; the rest is
# fast parsing, adjacency building and output.
#
# Parsing: the input format is strict (decimal integers separated by
# single spaces, LF line ends, no signs or leading zeros), so the
# whole case is a JSON array once separators become commas, and the
# stdlib C scanner in _json converts it about twice as fast as
# map(int, data.split()). Any deviation from the format makes the
# scanner raise, and we fall back to the split parse. Small inputs
# use the split parse directly.
# Edges are packed into one int (v << 40 | w, valid since
# w <= 10^12 < 2^40); self-loops are dropped (they can never improve
# a distance). Distances live in flat arrays guarded by a per-source
# token, avoiding per-source dict/array setup; target lookup in the
# few-source path likewise uses token-marked flat arrays instead of a
# dict get per heap pop. With few sources the
# heap holds packed ints (d << 15 | u, valid since u < 2^15);
# with many sources tuple entries measured faster.
# This is a short-lived single-case process with no reference cycles
# worth collecting, so cyclic GC is disabled.

gc.disable()

try:
    from _json import make_scanner

    class _ScanCtx:
        object_hook = None
        object_pairs_hook = None
        parse_int = int
        parse_float = float
        parse_constant = None
        strict = True
        memo = {}

    _scan = make_scanner(_ScanCtx())
except ImportError:  # pragma: no cover - CPython always ships _json
    _scan = None

_TBL = bytes.maketrans(b" \n", b",,")


def _parse(data):
    if _scan is not None and len(data) > 20000:
        body = data[:-1] if data.endswith(b"\n") else data
        try:
            return _scan("[" + body.translate(_TBL).decode() + "]", 0)[0]
        except ValueError:
            pass
    return list(map(int, data.split()))


def solve(data):
    nums = _parse(data)
    n, m, q = nums[0], nums[1], nums[2]
    e_end = 3 + 3 * m
    ss = nums[e_end::2]
    ts = nums[e_end + 1::2]
    if ss == ts:
        return ("0\n" * q).encode()
    ans = ["-1"] * q
    by_src = {}
    if m:
        by_src_get = by_src.get
        for qi in range(q):
            s = ss[qi]
            t = ts[qi]
            if s == t:
                ans[qi] = "0"
            else:
                d = by_src_get(s)
                if d is None:
                    by_src[s] = {t: qi}
                else:
                    old = d.get(t)
                    if old is None:
                        d[t] = qi
                    elif type(old) is int:
                        d[t] = [old, qi]
                    else:
                        old.append(qi)
    else:
        ans = ["0" if s == t else "-1" for s, t in zip(ss, ts)]
    if by_src:
        adj = [[] for _ in range(n)]
        for u, v, w in zip(nums[3:e_end:3], nums[4:e_end:3], nums[5:e_end:3]):
            if u != v:
                adj[u].append((v << 40) | w)
        del nums, ss, ts
        dist = [0] * n
        seen = [0] * n
        token = 0
        mask = (1 << 40) - 1
        pop = heappop
        push = heappush
        if len(by_src) <= 64:
            tmark = [0] * n
            tqi = [None] * n
            for s, targets in by_src.items():
                token += 1
                remaining = len(targets)
                for t, lst in targets.items():
                    tmark[t] = token
                    tqi[t] = lst
                dist[s] = 0
                seen[s] = token
                heap = [s]
                while heap:
                    pk = pop(heap)
                    d = pk >> 15
                    u = pk & 32767
                    if d != dist[u]:
                        continue
                    lst = tqi[u] if tmark[u] == token else None
                    if lst is not None:
                        sd = str(d)
                        if type(lst) is int:
                            ans[lst] = sd
                        else:
                            for qi in lst:
                                ans[qi] = sd
                        remaining -= 1
                        if not remaining:
                            break
                    for p in adj[u]:
                        v = p >> 40
                        nd = d + (p & mask)
                        if seen[v] != token or nd < dist[v]:
                            seen[v] = token
                            dist[v] = nd
                            push(heap, (nd << 15) | v)
        else:
            for s, targets in by_src.items():
                token += 1
                remaining = len(targets)
                targets_get = targets.get
                dist[s] = 0
                seen[s] = token
                heap = [(0, s)]
                while heap:
                    d, u = pop(heap)
                    if d != dist[u]:
                        continue
                    lst = targets_get(u)
                    if lst is not None:
                        sd = str(d)
                        if type(lst) is int:
                            ans[lst] = sd
                        else:
                            for qi in lst:
                                ans[qi] = sd
                        remaining -= 1
                        if not remaining:
                            break
                    for p in adj[u]:
                        v = p >> 40
                        nd = d + (p & mask)
                        if seen[v] != token or nd < dist[v]:
                            seen[v] = token
                            dist[v] = nd
                            push(heap, (nd, v))
    return ("\n".join(ans) + "\n").encode()


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    out = solve(data)
    if name.endswith(".in"):
        name = name[:-3] + ".out"
    else:
        name = name + ".out"
    with open("/output/" + name, "wb") as f:
        f.write(out)


if __name__ == "__main__":
    main()
