"""Expected episodes per 2.5 cm cell when fork and knife are resampled whenever they start < 8 cm apart (randomize_objects_apart).

Prints counts scaled to 186 episodes for the public eval ranges and the v1 collection ranges.
"""
import numpy as np
rng = np.random.default_rng(0)
def sample(fr, kr, n=2_000_000, md=0.08, retries=5):
    def draw(m):
        f = np.c_[rng.uniform(*fr[0], m), rng.uniform(*fr[1], m)]
        k = np.c_[rng.uniform(*kr[0], m), rng.uniform(*kr[1], m)]
        return f, k
    f, k = draw(n)
    for _ in range(retries):
        bad = np.linalg.norm(f - k, axis=1) < md
        if not bad.any(): break
        f2, k2 = draw(bad.sum()); f[bad], k[bad] = f2, k2
    return f, k
def cells(p, area):
    x0, x1, y0, y1 = area
    m = (p[:,0]>=x0)&(p[:,0]<=x1)&(p[:,1]>=y0)&(p[:,1]<=y1)
    i = np.minimum(((p[m,0]-x0)/0.025).astype(int),3); j = np.minimum(((p[m,1]-y0)/0.025).astype(int),3)
    g = np.zeros((4,4)); np.add.at(g,(j,i),1); return g/len(p)
FA=(7.00,7.10,3.00,3.10); KA=(6.90,7.00,3.10,3.20)
for name, fr, kr in [("eval", ((7.00,7.10),(3.00,3.10)), ((6.90,7.00),(3.10,3.20))),
                     ("v1 collect", ((6.99,7.11),(3.00,3.11)), ((6.89,7.01),(3.09,3.20)))]:
    f, k = sample(fr, kr)
    print(name)
    print(" fork cell share x186 (rows y low->high):\n", np.round(cells(f,FA)*186,1))
    print(" knife cell share x186:\n", np.round(cells(k,KA)*186,1))
    if name=="eval":
        print(" eval fork share %:\n", np.round(cells(f,FA)*100,1)); print(" eval knife share %:\n", np.round(cells(k,KA)*100,1))
