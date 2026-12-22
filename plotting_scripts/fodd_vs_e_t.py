import matplotlib.pyplot as plt
import numpy as np

HD196944 = {
    "name": "HD 196944",
    "microturbulences": [1.23, 1.4, 1.55, 1.7],

    "NLTE_abunds": [1.33, 1.101, 0.916, 0.743],
    "f_odd_4554_NLTE": [0.805, 0.99, 0.99, 0.99],
    "f_odd_4934_NLTE": [0.155, 0.210, 0.224, 0.238],

    "LTE_abunds": [1.76, 1.584, 1.420, 1.256],
    "f_odd_4554_LTE": [0.01, 0.054, 0.154, 0.255],
    "f_odd_4934_LTE": [0.037, 0.076, 0.107, 0.129]
}


HD2454 = {
    "name": "HD 2454",
    "microturbulences": [1.78, 2.00, 2.15, 2.30],

    "NLTE_abunds": [2.246, 2.104, 2.020, 1.946],
    "f_odd_4554_NLTE": [0.99, 0.99, 0.99, 0.89],
    "f_odd_4934_NLTE": [0.158, 0.117, 0.0842, 0.0506],

    "LTE_abunds": [2.567, 2.405, 2.300, 2.203],
    "f_odd_4554_LTE": [],
    "f_odd_4934_LTE": [0.0811, 0.0932, 0.089, 0.075],
    "vmac_4934": [11.26, 11.35, 11.35, 11.39],
    "vmac_4554": [11.26, 11.35, 11.35, 11.39],
}

stars = [HD2454]

ax1 = plt.gca()
ax2 = ax1.twinx()

for star in stars:
    ax1.plot(star["microturbulences"], star["f_odd_4554_NLTE"], label=f"4554 NLTE {star["name"]}", color="orange")
    ax1.plot(star["microturbulences"], star["f_odd_4934_NLTE"], label=f"4934 NLTE {star["name"]}", color="green")

    ax2.plot(star["microturbulences"], star["vmac_4934"], label=r"$v_{\text{mac}}$ NLTE")

    # plt.plot(star["microturbulences"], star["f_odd_4554_LTE"], label=f"4554 LTE {star["name"]}", ls="--", color="orange")
    # plt.plot(star["microturbulences"], star["f_odd_4934_LTE"], label=f"4934 LTE {star["name"]}", ls="--", color="green")

plt.legend()
plt.grid()
plt.ylabel(r"$f_{\text{odd}}$")
plt.xlabel(r"Microturbulence $\xi_t$ [km/s]")

name = f"plots/f_odd_vs_e_t_{star["name"]}.png".replace(" ", "_")
plt.savefig(name)
print(f"plot saved to: " + name)