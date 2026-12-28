"""iep.py: one more elm across the Prinsengracht, only for the closing shot (and only seen in the water there): it takes the bright house top out of the corner where the caption stands -> sets/iep.mset"""

import sys
from crash import *
from kits import *
import mset

S = mset.Set()
p = E0 + O + N * 27.1 + T * 10.6
add(S, "iep-2", p[0], -0.03, p[2], 2.1, 0.80, 0xFFFFFF, 1, 2)
S.save(ROOT + "sets/iep.mset")
