#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Full license can be found in License.md
# -----------------------------------------------------------------------------
"""Tests for functions in `eia.types`."""

import numpy as np
from scipy import signal
import unittest

from pyValEIA.eia import types

eia_states = ['flat_north', 'flat_south', 'flat', 'peak', 'peak_north',
              'peak_south', 'eia_symmetric', 'eia_north', 'eia_south', 'trough',
              'eia_ghost_symmetric', 'eia_ghost_north', 'eia_ghost_south',
              'eia_ghost_peak_north', 'eia_ghost_peak_south', 'eia_saddle_peak',
              'eia_saddle_peak_north', 'eia_saddle_peak_south']


class TestEIATypesSimple(unittest.TestCase):
    """Tests for functions that simplify EIA types."""

    def setUp(self):
        """Set up the test runs."""
        self.in_states = np.array(eia_states)
        return

    def tearDown(self):
        """Tear down the test environment."""
        del self.in_states
        return

    def test_clean_type_success(self):
        """Test the success of separating EIA state types and directions."""

        out_types, out_dirs = types.clean_type(self.in_states)

        # Evaluate the output length and type
        self.assertTupleEqual(out_types.shape, self.in_states.shape)
        self.assertTupleEqual(out_dirs.shape, self.in_states.shape)

        # Test that the input states without any direction are labeled 'neither'
        nodir = out_dirs == "neither"
        for state_val in np.array(self.in_states)[nodir]:
            self.assertTrue((state_val.find("_") < 0) or (
                state_val.find('symmetric') > 0))
        return

    def test_clean_type_bad_vals(self):
        """Test the success of separating EIA state types and directions."""

        for in_val in ['ghost_neither', 'trough_north']:
            self.in_states = [in_val]
            with self.subTest(in_states=self.in_states):
                with self.assertRaisesRegex(ValueError, 'unknown EIA type'):
                    types.clean_type(self.in_states)
        return


class TestEIATypesID(unittest.TestCase):
    """Tests for functions that identify EIA types."""

    def setUp(self):
        """Set up the test runs."""
        self.lats = np.arange(-20, 20.5, 1.0)
        self.dens = None
        self.z_lat = None
        self.in_state = ""
        self.out_lats = None
        self.out_extra = None
        return

    def tearDown(self):
        """Tear down the test environment."""
        del self.lats, self.dens, self.z_lats, self.in_state, self.out_lats
        del self.out_extra
        return

    def init_dens(self):
        """Initialize the `dens` and `z_lat` attributes using `in_state`."""
        asym = 0
        quart_len = int(len(self.lats) / 4)

        if self.in_state not in eia_states:
            # This is not a known state, set density to negative and no zlats
            self.dens = np.ones(shape=self.lats.shape) * -1
            self.z_lat = []
        else:
            # Define the general state
            if self.in_state.find("flat") >= 0:
                self.dens = np.full(shape=self.lats.shape, fill_value=1e6)
                self.z_lat = []
            elif self.in_state.find("peak") >= 0:
                self.dens = 1.0e6 / (abs(self.lats) + 1)
            elif self.in_state.find("trough") >= 0:
                self.dens = 1.0e5 * (abs(self.lats) + 1)
            else:
                self.dens = np.full(shape=self.lats.shape, fill_value=1e5)
                self.dens[:2 * quart_len + 1] = 1.0e6 / (
                    abs(self.lats[quart_len:-quart_len]) + 1)
                self.dens[2 * quart_len:] = 1.0e6 / (
                    abs(self.lats[quart_len:-quart_len]) + 1)

            if self.in_state.find("ghost") >= 0:
                # Add a peak around zero
                sind = int(1.5 * quart_len)
                eind = int(2.5 * quart_len)
                self.dens[sind:eind] = 1.0e6 / (abs(self.lats[sind:eind]) + 1)

            if self.in_state.find("saddle") >= 0:
                # Flatten one of the peaks
                if self.in_state.find("north") >= 0:
                    imax = dens[2 * quart_len + 1:].argmax() + 2 * quart_len + 1
                else:
                    imax = dens.argmax()

                dens[imax] = dens[imax - 1]
    
            # Determine the direction of any hemispheric asymmetry
            if self.in_state.find("north") >= 0:
                asym = 1
            elif self.in_state.find("south") >= 0:
                asym = -1

            if asym != 0:
                # Move the peak north or south or add a density assymetry
                if asym == -1 and self.in_state_find("peak"):
                    self.dens[:3 * quart_len + 1] = self.dens[quart_len:]
                elif self.in_state_find("peak"):
                    self.dens[quart_len:] = self.dens[:3 * quart_len + 1]
                else:
                    # Add the density asymmetry
                    slope = asym * 5.0e5 / (self.lats[-1] - self.lats[0])
                    self.dens += slope * self.lats

        if self.z_lat is None:
            # Get the locations of the maxima using scipy
            maxima, _ = signal.find_peaks(dens)
            self.z_lat = self.lats[maxima]

        return
