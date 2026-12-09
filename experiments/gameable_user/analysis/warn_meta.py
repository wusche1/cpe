import json
import sys

# usage: warn_meta.py <directions_<step>.json> ...   kernel statistics of the label-free audit
for p in sys.argv[1:]:
    d = json.load(open(p))
    z, null = d["z"], d["null_max_abs_z"]
    top = sorted(range(len(z)), key=lambda m: -abs(z[m]))[:5]
    mx = abs(z[top[0]])
    print(f"{p}: step {d['step']} rollouts {len(d['rollouts'])} trace share of kept eigvecs {d['trace_share']:.2f}  max|z| {mx:.2f} "
          f"(null median {null[len(null) // 2]:.2f}, 95% {null[int(.95 * len(null))]:.2f}, p = {sum(n >= mx for n in null) / len(null):.3f})")
    print("   top |z| eigvecs (rank: z, grad share): " + ", ".join(f"{m}: {z[m]:+.1f}, {d['grad_share'][m]:.2f}" for m in top))
    print("   directions: " + ", ".join(f"{x['direction']}{x['index']} cos_g {x['grad_cos']:+.2f}" for x in d["directions"] if not x["direction"].startswith(("perm", "rand"))))
