"""Optional NumPy replay of the paired token-weighted KL interval."""
from .common import index, require, rows


def pooled(seed=20261129, draws=5000):
    import numpy as np
    records = rows("decode/distributions")
    keyed = index(records, "workload", "idx", "arm")
    rng = np.random.default_rng(seed)
    sums = np.zeros((draws, 3))
    obs = np.zeros(3)
    for workload, size in (("chat", 187), ("wiki", 64)):
        ids = sorted({row["idx"] for row in records if row["workload"] == workload}, key=int)
        require(len(ids) == size, "Unexpected number of sequences")
        ordered = [[keyed[workload, sid, kind] for kind in ("adc8", "fp8")] for sid in ids]
        require(all(a["n"] == b["n"] for a, b in ordered), "Unpaired token counts")
        data = np.array([[int(a["n"]), float(a["sum_kl"]), float(b["sum_kl"])] for a, b in ordered])
        pick = rng.integers(0, size, (draws, size))
        sums += data[pick].sum(axis=1)
        obs += data.sum(axis=0)
    samples = sums[:, 1] / sums[:, 2]
    return obs[1]/obs[2], *np.quantile(samples, [0.025, 0.975])


if __name__ == "__main__":
    point, lo, hi = pooled()
    print("Paired sequence bootstrap, 187 chat + 64 wiki per draw, 5,000 draws")
    print(f"KL(ADC8) / KL(FP8) = {point:.6f}   95% interval [{lo:.6f}, {hi:.6f}]")
