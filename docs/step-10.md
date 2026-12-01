# Step 10: Vivado simulation testbenches

The navigation GUI project now includes five independent behavioral simulation sets using the existing self-checking SystemVerilog benches. Each set lists its own RTL dependencies, has a fixed testbench top, and runs until `$finish`. The default is `sim_navigation`.

| Simulation set | Testbench | Coverage |
|---|---|---|
| `sim_navigation` | `tb_maze_navigation.sv` | Movement, blocked actions, loops, goal, cycle totals, restart and cancellation |
| `sim_buttons` | `tb_button_conditioner.sv` | Debouncing and one pulse per press |
| `sim_editor` | `tb_maze_editor.sv` | All 64 cells, boundaries and endpoint protection |
| `sim_board_controls` | `tb_navigation_top.sv` | Integrated controls with deterministic CNN stubs |
| `sim_vga` | `tb_navigation_vga.sv` | Three raster frames, status text and snapshots |

## Use the open project

These sets have been added to the local improved-model project. Expand **Simulation Sources** in the **Sources** panel. Double-click a testbench to read it. With `sim_navigation` active, choose **Run Simulation > Run Behavioral Simulation**. The Tcl Console should print `PASS_NAVIGATION checks=202 ...` and the waveform window remains available for inspection.

To choose another set, close the current simulation, right-click the desired simulation set and select **Make Active**. Alternatively, use the Tcl Console:

```tcl
current_fileset -simset [get_filesets sim_editor]
launch_simulation -simset sim_editor -mode behavioral
```

A passing bench prints its `PASS_...` marker before `$finish`; a failed assertion reports `$fatal`. The VGA test writes `navigation_running.ppm` and `navigation_result.ppm` in its simulation working directory. Simulation time shown in the waveform is modeled FPGA time, not the wall-clock time used by the PC to simulate it.

## Recreate from GitHub

New navigation GUI projects created by `scripts/create_navigation_project.tcl` attach the sets automatically. For an already open project, run:

```tcl
source X:/Desktop/EC_311/Project/scripts/add_vivado_testbenches.tcl
```

Use your checkout path on another computer. Sourcing the helper again does not duplicate files. It does not change design sources, constraints, model weights or the programmed bitstream. Generated `.xpr` and simulator products remain under ignored `runs/`; the setup scripts and original testbench sources are versioned.

Each set has an empty `SOURCE_SET` and explicit RTL dependencies. In particular, the board-control test defines its own stub CNN modules; inheriting the real CNNs from `sources_1` would cause duplicate definitions or the wrong test behavior.

## Real CNN verification

The five GUI sets test controls and rendering. They do not replace the numerical CNN checks. Run the full improved-model trajectory test with its validated weights and frozen reference vectors:

```powershell
python scripts/run_navigation.py --sim xsim --vivado-bin C:/Xilinx/Vivado/2024.1/bin --model-set structured --tests cnn
```

This uses `tb/tb_navigation_cnn.sv`. Its runner stages the correct model memories, reference files and seven-case simulator argument; it is intentionally separate from the quick GUI sets.

## Validation

Vivado 2024.1 launched all five sets through `launch_simulation`, not just standalone compiler commands. The setup was sourced twice before running to check repeated use. All five PASS markers were observed and no ERROR/FATAL was present. See [verification](../results/vivado-testbenches/verification.json).

For a fresh verification project, run this in a separate Vivado session with a new output directory:

```tcl
create_project simulation_check X:/Desktop/EC_311/Project/runs/vivado/my-testbench-check -part xc7a100tcsg324-1
source X:/Desktop/EC_311/Project/scripts/add_vivado_testbenches.tcl
source X:/Desktop/EC_311/Project/scripts/add_vivado_testbenches.tcl
foreach name {sim_navigation sim_buttons sim_editor sim_board_controls sim_vga} {
    launch_simulation -simset $name -mode behavioral
    close_sim
}
```
