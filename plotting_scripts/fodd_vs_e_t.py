import matplotlib.pyplot as plt
import numpy as np

microturbulences = [1.23, 1.4, 1.55, 1.7]

NLTE_abunds = [1.33, 1.101, 0.916, 0.743]
f_odd_4554_NLTE = [0.805, 0.99, 0.99, 0.99]
f_odd_4934_NLTE = [0.155, 0.210, 0.224, 0.238]

LTE_abunds = [1.76, 1.584, 1.420, 1.256]
f_odd_4554_LTE = [0.01, 0.054, 0.154, 0.255]
f_odd_4934_LTE = [0.037, 0.076, 0.107, 0.129]

plt.plot(microturbulences, f_odd_4554_NLTE, label="4554 NLTE", color="orange")
plt.plot(microturbulences, f_odd_4934_NLTE, label="4934 NLTE", color="green")

plt.plot(microturbulences, f_odd_4554_LTE, label="4554 LTE", ls="--", color="orange")
plt.plot(microturbulences, f_odd_4934_LTE, label="4934 LTE", ls="--", color="green")

plt.legend()
plt.grid()
plt.ylabel(r"$f_{\text{odd}}$")
plt.xlabel(r"Microturbulence $\xi_t$ [km/s]")

plt.savefig("plots/f_odd_vs_e_t.png")