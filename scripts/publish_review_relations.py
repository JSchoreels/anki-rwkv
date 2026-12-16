"""Build a public D3 research-results viewer without source review data."""
from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_patterns(data):
    """Validate the exact aggregate schema before putting any statistics on the public page."""
    def require(ok):
        if not ok:
            raise ValueError("Invalid or unsafe review pattern summary")

    def count(n, lo, hi=10**12):
        require(type(n) is int and lo <= n <= hi)

    require(set(data) == {"cutoff", "bins", "public", "campaign"})
    datetime.strptime(data["cutoff"], "%Y-%m-%dT%H:%MZ")
    for key in ("public", "campaign"):
        row = data[key]
        extra = {"intervals", "covered", "trainingRule"} if key == "public" else set()
        require(set(row) == {"histories", "reviews", "eligible", "rapid", "windows", "breaks"} | extra)
        n = row["histories"]
        count(n, 5)
        count(row["reviews"], n)
        count(row["eligible"], 5, n)
        if key == "public":
            require(row["trainingRule"] in ("dq08-v1", "dq08-v2"))
            count(row["intervals"], 0, row["reviews"])
            count(row["covered"], 0, row["reviews"])
        if row["rapid"] is not None:
            count(row["rapid"], 5 if key == "campaign" else 0, row["eligible"] - 5)
        for expected, (window, eligible, flagged) in zip((100000, 50000, 10000), row["windows"], strict=True):
            require(window == expected)
            count(eligible, 5, n)
            if flagged is not None:
                count(flagged, 5 if key == "campaign" else 0, eligible - 5)
        require(row["windows"][-1][1] == row["eligible"])
        require(set(row["breaks"]) == {"30", "10", "5"})
        for stats in row["breaks"].values():
            require(set(stats) == {"long", "sessions", "longSessions"})
            count(stats["long"], 5, n - 5)
            count(stats["sessions"], n, row["reviews"])
            count(stats["longSessions"], stats["long"], stats["sessions"])
    expected_bins = {"speed", "dominance"} | {m+p for m in ("longest", "frequency") for p in ("30", "10", "5")}
    require(set(data["bins"]) == expected_bins)
    for metric, series in data["bins"].items():
        require(set(series) == {"lower", "public", "campaign"})
        edges = series["lower"]
        require(edges[0] == 0 and edges == sorted(set(edges)))
        require(all(type(x) in (int, float) and 0 <= x <= 100 for x in edges))
        for key in ("public", "campaign"):
            total = data[key]["eligible" if metric in ("speed", "dominance") else "histories"]
            require(len(series[key]) == len(edges))
            for value in series[key]:
                count(value, 5, total)
            require(sum(series[key]) == total)
            for name, threshold in (("frequency", 1), ("longest", 4)):
                if metric.startswith(name):
                    gap = metric.removeprefix(name)
                    require(threshold in edges)
                    require(sum(series[key][edges.index(threshold):]) == data[key]["breaks"][gap]["long"])


def pattern_panel():
    data = json.loads((ROOT / "docs/data-quality/patterns.json").read_text(encoding="utf-8"))
    check_patterns(data)
    template = (ROOT / "scripts/review_patterns.html").read_text(encoding="utf-8")
    return template.replace("__PATTERN_DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/data-quality/index.html")
    parser.add_argument("--local-flags", type=Path, help="Preload public training markers into a private, offline copy")
    args = parser.parse_args()
    summary = json.loads((args.audit / "summary.json").read_text())
    if summary["status"] != "complete":
        raise ValueError("Only completed audits can be published")
    public_summary = {key: summary[key] for key in (
        "status", "users", "distinct_reviews", "distinct_groups", "equal_groups",
        "subset_edges", "common_segment_edges", "related_groups", "min_segment")}
    if args.benchmark:
        benchmark = json.loads(args.benchmark.read_text())
        result = next(item for item in benchmark["results"]
                      if item["relations_sha256"] == sha256((args.audit / "relations.jsonl").read_bytes()).hexdigest())
        if result["nodes_sha256"] != sha256((args.audit / "nodes.json").read_bytes()).hexdigest():
            raise ValueError("Benchmark does not describe these graph nodes")
        public_summary["benchmark_seconds"] = result["elapsed_seconds"]
        public_summary["benchmark_cache_hits"] = result["cache_hits"]
    nodes = [{key: node[key] for key in ("id", "users", "reviews", "rows")}
             for node in json.loads((args.audit / "nodes.json").read_text())]
    edges = []
    with (args.audit / "relations.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            relation = json.loads(line)
            edge = {key: relation[key] for key in (
                "a", "b", "kind", "subset_id", "superset_id", "shared_reviews",
                "coverage_a", "coverage_b", "longest_segment")}
            edge.update(segment_count=len(relation["segments"]), segments=[])
            edges.append(edge)
    edges.sort(key=lambda edge: (-edge["longest_segment"], -edge["shared_reviews"], edge["a"], edge["b"]))
    if len(edges) != summary["subset_edges"] + summary["common_segment_edges"]:
        raise ValueError("Graph relation count disagrees with the completed audit")
    graph = {"summary": public_summary, "nodes": nodes, "edges": edges,
             "edges_truncated": False, "aggregate_only": True}
    encoded = json.dumps(graph, separators=(",", ":")).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    vendor = ROOT / "scripts/vendor"
    d3 = ("/*\n" + (vendor / "D3-LICENSE.txt").read_text() + "\n*/\n" +
          (vendor / "d3-7.9.0.min.js").read_text()).replace("</script", "<\\/script")
    template = (ROOT / "scripts/review_relations_graph.html").read_text(encoding="utf-8")
    if (public_summary["users"], public_summary["distinct_reviews"]) == (10_000, 727_738_650):
        template = template.replace("<!-- pattern-panel -->", pattern_panel())
        template = template.replace("<title>Review history relations</title>", "<title>Data quality · Anki RWKV</title>")
        template = template.replace("<h1>Review history relations</h1>",
                                    '<h1>Data quality</h1><p class="lede">Review patterns, long sessions and shared histories</p>')
        template = template.replace('        <p id="scope" class="lede"></p>\n', '').replace(
            '<section id="summary"', '<div id="relations"><h2>Shared histories</h2><p id="scope" class="lede"></p></div>\n<section id="summary"')
    if args.local_flags:
        if not args.output.resolve().is_relative_to((ROOT / "artifacts/data").resolve()) or args.output.exists():
            raise ValueError("Preloaded flags require a fresh, private output under artifacts/data")
        flags = json.loads(args.local_flags.read_text(encoding="utf-8"))["publicFlags"]
        private = json.dumps(flags, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        template = template.replace("<!-- local-flags -->", f'<script type="application/json" id="local-flags">{private}</script>')
        template = template.replace('<link rel="stylesheet" href="../../style.css">',
                                    '<style>' + (ROOT / 'pages/style.css').read_text(encoding='utf-8') + '</style>')
        template = template.replace('<script src="../../common.js"></script>',
                                    '<script>' + (ROOT / 'pages/common.js').read_text(encoding='utf-8') + '</script>')
        template = template.replace('<script src="../../nav.js" defer></script>', '')
        template = template.replace('href="../../', 'href="https://jschoreels.github.io/anki-rwkv/')
        template = template.replace('<p class="eyebrow">', '<p class="eyebrow">Local review · ')
    template = template.replace('<p id="scope" class="lede"></p>',
                                '<p id="scope" class="lede"></p>\n'
                                '        <p class="lede"><a href="cluster-95.html">Why the large 95% cluster shares reviews</a></p>')
    if args.local_flags:
        template = template.replace('href="cluster-95.html"', 'href="https://jschoreels.github.io/anki-rwkv/docs/data-quality/cluster-95.html"')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("__REVIEW_RELATIONS_DATA__", encoded).replace("__D3_SOURCE__", d3), encoding="utf-8")
    print(f"Published {len(nodes):,} groups and {len(edges):,} relations: {args.output}")


if __name__ == "__main__":
    main()
