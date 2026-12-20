import pickle
import sys

import discrete_dists
from discrete_dists import Power, Window, WindowMixture

print(discrete_dists.__file__, file=sys.stderr)

m = WindowMixture(4, [Window(0, 10, p=0.75), Window(10, float("inf"), p=0.25)], share=Power(0.5))
m.insert([0, 1, 2], [0.0, -10.0, -10.0], [1.0, 1.0, 1.0])

with open(sys.argv[1], "wb") as f:
    pickle.dump(m, f)
