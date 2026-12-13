"""Write one shot's time series as CSV files you can open in Notepad or Excel.
    python scripts/export_shot.py 20509      ->  shot_20509_csv/magnetics.csv, pf_active.csv (+ equilibrium_scalars.csv if the shot has EFIT)
Signals sampled at other rates (Mirnov coils, saddle loops, other diagnostics) are not exported."""
import argparse, os
import numpy as np
import zarr

ap = argparse.ArgumentParser()
ap.add_argument('shot', type=int)
a = ap.parse_args()
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
g = zarr.open_group(os.path.join(root, 'data', f'{a.shot}.zarr'), mode='r')
out = f'shot_{a.shot}_csv'
os.makedirs(out, exist_ok=True)


def write(name, t, cols):
    """cols: {header: 1-D array the same length as t}"""
    path = os.path.join(out, name)
    np.savetxt(path, np.column_stack([t, *cols.values()]), delimiter=',', header=','.join(['time_s', *cols]), comments='', fmt='%.6g')
    print(path, f'{len(t)} rows x {len(cols) + 1} columns')


def chans(grp, key, prefix, field):
    names = [str(c) for c in grp[key][:]]
    return {f'{prefix}_{n}': row for n, row in zip(names, grp[field][:])}


m, pf = g['magnetics'], g['pf_active']
write('magnetics.csv', m['time'][:], {'ip_A': m['ip'][:], **chans(m, 'flux_loop_channel', 'flux_loop', 'flux_loop_flux'),
      **chans(m, 'b_field_pol_probe_ccbv_channel', 'ccbv', 'b_field_pol_probe_ccbv_field'),
      **chans(m, 'b_field_pol_probe_obr_channel', 'obr', 'b_field_pol_probe_obr_field'),
      **chans(m, 'b_field_pol_probe_obv_channel', 'obv', 'b_field_pol_probe_obv_field')})
write('pf_active.csv', pf['time'][:], {'solenoid_A': pf['solenoid_current'][:], **chans(pf, 'current_channel', 'coil_A', 'coil_current')})
eq = dict(g.groups()).get('equilibrium')
if eq is not None and 'time' in eq:
    scal = {k: eq[k][:] for k, _ in eq.members() if getattr(eq[k], 'shape', None) == eq['time'].shape and k != 'time'}
    write('equilibrium_scalars.csv', eq['time'][:], scal)
if os.name == 'nt':
    os.startfile(os.path.join(out, 'magnetics.csv'))
