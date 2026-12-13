"""Look at one shot: python scripts/view_shot.py 20509 [--i 60]   (writes shot_<id>.png and opens it).
--i is the equilibrium time step (0..114) for the flux map; default is the middle of the shot."""
import argparse, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import zarr

ap = argparse.ArgumentParser()
ap.add_argument('shot', type=int)
ap.add_argument('--i', type=int, default=None)
a = ap.parse_args()
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
g = zarr.open_group(os.path.join(root, 'data', f'{a.shot}.zarr'), mode='r')
m, pf, eq = g['magnetics'], g['pf_active'], g['equilibrium']
i = a.i if a.i is not None else eq['psi'].shape[2] // 2

plt.rcParams.update({'figure.facecolor': 'k', 'axes.facecolor': 'k', 'axes.edgecolor': '#555', 'text.color': 'w',
                     'axes.labelcolor': 'w', 'xtick.color': '#aaa', 'ytick.color': '#aaa', 'font.size': 9})
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), layout='constrained')
t = m['time'][:]
ax[0, 0].plot(t, m['ip'][:] / 1e3, 'w'); ax[0, 0].set(title='Plasma current (kA)', xlabel='time (s)')
ax[0, 1].plot(t, m['flux_loop_flux'][:].T, lw=.7); ax[0, 1].set(title='Flux loops (15)', xlabel='time (s)')
ax[0, 2].plot(t, m['b_field_pol_probe_ccbv_field'][:].T, lw=.5); ax[0, 2].set(title='CCBV pickup coils (40)', xlabel='time (s)')
ax[1, 0].plot(pf['time'][:], pf['coil_current'][:].T, lw=.8)
ax[1, 0].plot(pf['time'][:], pf['solenoid_current'][:], 'w--', lw=1); ax[1, 0].set(title='PF coils (solenoid dashed)', xlabel='time (s)')
ax[1, 1].imshow(eq['psi'][:, :, i].T, origin='lower', cmap='magma', extent=[0.06, 1.98, -2, 2], aspect='equal')
ax[1, 1].plot(eq['lcfs_r'][:, i], eq['lcfs_z'][:, i], 'w', lw=1.2)
ax[1, 1].set(title=f'EFIT flux map, step {i} (white = boundary)', xlabel='R (m)', ylabel='Z (m)')
ax[1, 2].axis('off')
ax[1, 2].text(0, 1, f'shot {a.shot}\n\nin: 115 magnetic channels\n  flux loops 15, CCBV 40, OBR 18, OBV 18,\n  saddle 12, PF coils 10, solenoid, Ip\nout: 65x65 flux map + boundary\n  at 115 time steps\n\nother diagnostics in the file, not used:\n  ' + ',\n  '.join(k for k, _ in g.groups() if k not in ('magnetics', 'pf_active', 'equilibrium')), va='top', family='monospace')
out = f'shot_{a.shot}.png'
fig.savefig(out, dpi=110)
print(os.path.abspath(out))
if os.name == 'nt':
    os.startfile(out)
