from pathlib import Path

"""Render a self-contained report from the locked grid, including all learning curves."""
import csv, json
from pathlib import Path

OUT = Path("internal-docs/reconstruction/grid")


def read(p):
    return json.loads(p.read_text())


def main():
    records = [read(p) for p in sorted(OUT.glob("[ABC]*x*_*.json"))]
    rows = []
    for r in records:
        name, depth, width = r["config"]
        row = dict(
            name=r["name"],
            features=name + "+",
            depth=depth,
            width=width,
            seed=r["seed"],
            parameters=r["parameters"],
            seconds=r["seconds"],
            best_epoch=r["epoch"],
            epochs=len(r["history"]),
            loss=r["loss"],
        )
        for metric in ("position", "velocity", "speed", "heading"):
            for stat in ("median", "p90", "rms"):
                row[metric + "_" + stat] = r[metric][stat]
        row.update({k + "_loss": v["loss"] for k, v in r["patterns"].items()})
        rows.append(row)
    with (OUT / "runs.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not (OUT / "test.json").exists():
        return
    data = dict(
        runs=records,
        selection=read(OUT / "selection.json"),
        test=read(OUT / "test.json"),
    )
    page = (
        (Path(__file__).with_name("report.in"))
        .read_text()
        .replace("__PAYLOAD__", json.dumps(data))
    )
    (OUT / "report.html").write_text(page)
    print("Total fit seconds", sum(r["seconds"] for r in records))


if __name__ == "__main__":
    main()
