# Author: Kyle A. Damm
# Date: 2024-08-21
#
# Integration test for the LARC sphere simulation.
# Note that the tests are not independent and must be run in order of appearance.

import pytest
import subprocess
import re
import os
import sys
import shutil
import numpy as np
from math import *
import importlib

# This is used to change to local directory so that subprocess runs nicely.
@pytest.fixture(autouse=True)
def change_test_dir(request, monkeypatch):
    monkeypatch.chdir(request.fspath.dirname)

def test_partition_grid():
    cmds = [
	"ugrid_partition sphere.su2 mapped_cells 1 2",
	"mkdir su2_grid",
	"mv block_0_sphere.su2 su2_grid/",
	"mv mapped_cells su2_grid/"
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd.split(), capture_output=True, text=True)
        assert proc.returncode == 0, "Failed during: " + cmd

def test_prep_gas_and_kinetics():
    cmds = [
        "prep-gas gm-air-7sp-2T.inp air-7sp-2T.gas",
	"prep-chem air-7sp-2T.gas rm-park-7sp-2T.inp air-7sp-2T.chem",
	"prep-kinetics air-7sp-2T.gas air-7sp-2T.chem eem-park-7sp-2T.inp air-7sp-2T.exch"
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd.split(), capture_output=True, text=True)
        assert proc.returncode == 0, "Failed during: " + cmd

def test_prep_grid():
    cmd = "lmr prep-grid"
    proc = subprocess.run(cmd.split(), capture_output=True, text=True)
    assert proc.returncode == 0, "Failed during: " + cmd

def test_init():
    cmd = "lmr prep-sim"
    proc = subprocess.run(cmd.split(), capture_output=True, text=True)
    assert proc.returncode == 0, "Failed during: " + cmd

def test_run():
    cmd = "mpirun --use-hwthread-cpus -np 1 lmrZ-mpi-run"
    proc = subprocess.run(cmd.split(), capture_output=True, text=True)
    assert proc.returncode == 0, "Failed during: " + cmd
    tolerance_on_cfl_check = 0.01
    expected_reason_for_stop = "relative-global-residual-target"
    expected_number_steps = 351
    expected_final_cfl = 1.000e+06
    reason = ""
    steps = 0
    cfl = 0.0
    lines = proc.stdout.split("\n")
    for line in lines:
        if line.find("STOP-REASON") != -1:
            reason = line.split()[1]
        if line.find("FINAL-STEP") != -1:
            steps = int(line.split()[1])
        if line.find("FINAL-CFL") != -1:
            cfl = float(line.split()[1])
    assert reason == expected_reason_for_stop, "Failed to stop for the expected reason."
    assert abs(steps-expected_number_steps) < 8, "Failed to take correct number of steps."
    assert abs(cfl - expected_final_cfl)/expected_final_cfl < tolerance_on_cfl_check, \
        "Failed to arrive at expected CFL value on final step."

def check_jacobian_error():
    tolerance_on_norm_check = 1.0e-12
    data = np.loadtxt("norms.dat")
    c0 = data[:, 2]
    c1 = data[:, 3]
    delta = c0 - c1
    norm_c0 = np.linalg.norm(c0)
    relative_error = np.linalg.norm(delta) / norm_c0

    if not relative_error < tolerance_on_norm_check:
        # Normalise each cell's error by the global reference norm.
        cell_ids, inverse = np.unique(data[:, 1].astype(int),
                                      return_inverse=True)
        cell_error = np.sqrt(np.bincount(inverse, weights=delta**2)) / norm_c0
        failed = cell_error >= tolerance_on_norm_check
        n_failed = np.count_nonzero(failed)
        worst = np.argmax(cell_error)
        pytest.fail(
            "Failed to compute consistent (Jacobian) matrix-vector multiplication effect.\n"
            f"Relative L2 error: {relative_error:.6e}\n"
            f"Tolerance: {tolerance_on_norm_check:.6e}\n"
            f"Cells meeting or exceeding tolerance: {n_failed}/{len(cell_ids)}\n"
            f"Maximum cell error contribution: {cell_error[worst]:.6e} (cell {cell_ids[worst]})"
        )

def test_check_jacobian_with_frozen_limiter_and_shock_detector():
    cmd = "lmrZ-check-jacobian --read-frozen-limiter-values=true --read-frozen-shock-detector-values=true --output=norms.dat"
    proc = subprocess.run(cmd.split(), capture_output=True, text=True)
    assert proc.returncode == 0, "Failed during: " + cmd
    check_jacobian_error()

def test_check_jacobian_without_frozen_limiter_and_shock_detector():
    cmd = "lmrZ-check-jacobian --read-frozen-limiter-values=false --read-frozen-shock-detector-values=false --output=norms.dat"
    proc = subprocess.run(cmd.split(), capture_output=True, text=True)
    assert proc.returncode == 0, "Failed during: " + cmd
    check_jacobian_error()

def test_cleanup():
    cmd = "rm -rf ./lmrsim su2_grid air-7sp-2T.gas air-7sp-2T.chem air-7sp-2T.exch norms.dat __pycache__"
    proc = subprocess.run(cmd.split())
    assert proc.returncode == 0, "Failed during: " + cmd


if __name__=='__main__':
    test_check_jacobian()
