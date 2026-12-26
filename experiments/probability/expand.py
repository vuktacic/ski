"""Run only the 186 missing Gaussian fits, with separate resumable output."""

from itertools import product
from . import train
from .train import OUT as ORIGINAL, CONFIGS as INITIAL, torch, json, save
from hashlib import sha256

ALL = list(product("ABC", (1, 2, 3), (16, 32, 64, 128)))
EXTRA = [c for c in ALL if c not in INITIAL]
DEST = ORIGINAL.parent / "expanded"


def jobs(configs):
    return {
        f"{a}{d}x{w}_{kind}_{seed}": ((a, d, w), seed, kind)
        for seed in (2026, 2027, 2028)
        for a, d, w in configs
        for kind in ("diag", "full")
    }


def original_state():
    assert set(json.loads((ORIGINAL / "progress.json").read_text())) == set(
        jobs(INITIAL)
    )
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(ORIGINAL.glob("*"))
        if p.is_file()
    }


def main():
    todo = jobs(EXTRA)
    assert len(todo) == 186 and not todo.keys() & jobs(INITIAL).keys()
    assert todo.keys() | jobs(INITIAL).keys() == jobs(ALL).keys()
    DEST.mkdir(exist_ok=True)
    path = DEST / "original_hashes.json"
    if not path.exists():
        save(path, original_state())
    before = json.loads(path.read_text())
    assert before == original_state()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(torch.cuda.get_device_name(), len(todo), "additional fits", flush=True)
    train.check()
    train.OUT = DEST
    grid = train.Grid()
    scores = {}
    for name, args in todo.items():
        rec = train.fit(grid, *args)
        assert rec["name"] == name
        scores[name] = rec["nll"]
        save(DEST / "progress.json", scores)
        print(len(scores), "/ 186 complete", flush=True)
    assert set(todo) == {p.stem for p in DEST.glob("*.pt")}
    assert original_state() == before
    print("186 additional checkpoints saved. Original files unchanged.", flush=True)


if __name__ == "__main__":
    main()
