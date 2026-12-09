# MazeBits FPGA

**Interactive maze navigation on an FPGA: comparing 8-bit and 4-bit neural policies.**

An EC311 project that combines machine learning, fixed-point Verilog inference, physical maze editing, and a side-by-side VGA demonstration.

## Team members

- **Yuzhe Sun:** Trained the CNN model using PyTorch.
- **Jack Xue:** Implemented the CNN in Verilog for inference on the FPGA.
- **Tyler Chen:** Tested the system to verify correct functionality.

## Project demo video

[Watch the MazeBits project demo on YouTube](https://www.youtube.com/watch?v=HEOCfUpyBnY).
https://www.youtube.com/watch?v=HEOCfUpyBnY

## Project presentation

- [PowerPoint slides](Mazebit_slides_EC311_3Qu.pptx)
- [PDF slides](Mazebit_slides_EC311_3Qu.pdf)

Architecture diagrams: [system](#system-architecture) and [inside each CNN](#inside-each-cnn). For the model explanation, see the [training-to-FPGA code walkthrough](#training-to-fpga-code-walkthrough).

## Project overview

MazeBits lets a user build an 8×8 maze using the FPGA board's switches and buttons. Two agents then navigate the same map independently: one uses an 8-bit CNN and the other uses a 4-bit version of the same trained network. A VGA monitor displays their paths, outcomes, attempted moves, and inference cycle counts.

The project explores a practical question for embedded robot navigation: **how much memory and hardware can lower-precision inference save, and what does that cost in navigation reliability?** This is a grid-navigation demonstration, rather than a physical robot controller.

A laptop trains the CNN on CPU using **imitation learning from breadth-first-search (BFS) examples**. Training is followed by post-training quantization, weight export, Python integer-reference checks, and Verilog simulation. Once the board is programmed, **both networks run entirely on the FPGA**; the laptop is not calculating the agents' moves. BFS is used to generate labels and evaluate routes, not to help the agents during FPGA inference.

The CNN takes three binary 8×8 planes—walls, current agent position, and goal—and produces scores for up, right, down, and left. It has eight 3×3 convolution/ReLU layers with 16 channels, followed by a 1×1 action head: **16,756 parameters**. W8A8 and W4A4 denote weight and hidden-activation widths. Biases, accumulators, and final scores remain 32-bit signed values.

![Earlier MazeBits board demonstration: 8-bit reaches the goal while 4-bit is blocked](results/navigation/hardware/detour.jpg)

*Physical VGA photograph of the original Step 6 model: 8-bit GOAL / 021 and 4-bit BLOCKED / 004. The improved model described below produces 8-bit GOAL / 021 and 4-bit LOOP / 008 on this detour. This photograph documents the earlier checkpoint.*

## Architecture

The diagrams below are the original images from slides 6 and 7 of the [project presentation](Mazebit_slides_EC311_3Qu.pdf). Open either image at full size to follow the signals while explaining the design.

### System architecture

![MazeBits system architecture: shared maze editor and inputs feed independent 8-bit and 4-bit CNN agents, with state and metrics sent to the VGA display](docs/images/system-architecture.png)

Follow the connections in [`mazebits_navigation_top.v`](rtl/mazebits_navigation_top.v). The two agents share the edited maze and the 100 MHz clock, while each has its own [`maze_navigation`](rtl/maze_navigation.v) controller and CNN instance. Each controller requests a decision, applies the returned action, and records its own path and outcome. Both agents can run at the same time and stop independently. [`maze_navigation_vga.v`](rtl/maze_navigation_vga.v) turns their states and metrics into the two display panels; the top-level module drives the status LEDs.

### Inside each CNN

![CNN architecture: eight convolution and ReLU layers followed by an action head and argmax; a reused serial MAC, requantizer, activation RAM banks A and B, and control FSM implement the network](docs/images/cnn-architecture.png)

The upper row describes the network in [`PolicyCNN`](python/mazebits/model.py). The lower row describes its reusable hardware in [`mazebits_cnn.v`](rtl/mazebits_cnn.v): the serial multiply-accumulate (MAC) datapath builds a 32-bit sum, requantization scales and clamps hidden outputs, and activation RAM banks A and B alternate between reading one layer's inputs and storing its outputs. The control FSM sequences these operations. W8A8 and W4A4 use separate instances of this architecture with different weight and activation widths.

### Training-to-FPGA code walkthrough

**Generated mazes and BFS labels → FP32 training on CPU → W8A8 / W4A4 post-training quantization → exported parameter memories → FPGA inference.**

| Part to explain | Code to point to | What it does |
|---|---|---|
| Training examples | [`structured_dataset.py`](python/mazebits/structured_dataset.py) and [dataset audit](results/dataset-v2/README.md) | Generates random obstacles, barriers, and winding corridors; keeps layouts in separate training, validation, and reserved-test splits. |
| BFS teacher | [`reference.py`](python/mazebits/reference.py), `bfs_distances` and `optimal_actions` | Computes shortest distances and labels every equally optimal next move. |
| CNN and training objective | [`model.py`](python/mazebits/model.py), `PolicyCNN` and `optimal_set_loss` | Maps three binary input planes to four action scores; the loss favors the set of BFS-approved actions. |
| Weight updates and model selection | [`training.py`](python/mazebits/training.py), `train` | Calls `loss.backward()` and `optimizer.step()` for backpropagation and Adam updates; selects the checkpoint by validation route success, then validation loss. |
| Quantization and memory export | [`quantize.py`](python/quantize.py) and [`quantized_io.py`](python/mazebits/quantized_io.py), `save_quantized` | Calibrates using training data, converts the same FP32 checkpoint to both precisions, and exports integer weights and biases. |
| Hardware inference | [`mazebits_cnn.v`](rtl/mazebits_cnn.v), `$readmemh` and the control FSM | Loads the exported parameter memories and computes actions using fixed weights on the FPGA. |

Training happens on the laptop. BFS supplies teacher labels and evaluation references; it does not guide or repair the agents' moves during FPGA inference. See [the training improvement results](results/policy-improvement/README.md) for the original-versus-improved comparison on the same validation routes.

## How to run the project

### Hardware and software

- Nexys 4 DDR / Nexys A7-100T board targeting **`xc7a100tcsg324-1`**, using the supplied Nexys 4 DDR pin reference. See [board constraints](docs/board-constraints.md).
- Programming USB cable, VGA cable, and a monitor with a VGA input.
- **Vivado 2024.1**, including Artix-7 device support and XSim.
- **Python 3.12**. The HDL/build runners use only Python's standard library. Training and Python model evaluation additionally use [requirements.txt](requirements.txt).

The commands below assume a Windows checkout at `X:/Desktop/EC_311/Project`. Substitute your own repository and Vivado installation paths if needed. Use a local or mapped-drive working directory rather than a UNC path for the Windows Xilinx batch launchers.

### 1. Obtain the source

```powershell
git clone https://github.com/t1sun1012/mazebits-fpga.git X:/Desktop/EC_311/Project
cd X:/Desktop/EC_311/Project
git switch main
```

For an existing checkout, fetch and switch to `main` instead of cloning into the existing directory. The `main` branch includes the improved models and the GUI testbench setup. The exported model memories are committed; running the FPGA demo does not require regenerating the dataset or retraining.

### 2. Build the improved FPGA bitstream

Run from the repository root:

```powershell
python scripts/run_navigation_vivado.py --model-set structured --stage bitstream --vivado C:/Xilinx/Vivado/2024.1/bin/vivado.bat
```

The resulting programming file is:

```text
runs/vivado/navigation-structured/mazebits_navigation_structured.bit
```

**Keep `--model-set structured` in the command.** Omitting it selects the original checkpoint. Generated bitstreams, checkpoints, and Vivado projects are local build products under `runs/` and are not included in GitHub.

### 3. Open the Vivado project

After the build has staged the model files, enter these commands in Vivado's **Tcl Console**:

```tcl
cd {X:/Desktop/EC_311/Project}
set mazebits_model_set structured
source scripts/create_navigation_project.tcl
```

This creates or opens:

```text
runs/vivado/navigation_structured_gui/mazebits_navigation_structured.xpr
```

The **Design Sources** hierarchy contains `mazebits_navigation_top` and its modules. The **Simulation Sources** hierarchy contains five ready-to-run test sets. The project is separate from the batch implementation output; to inspect the already routed design and its resources, open `runs/vivado/navigation-structured/routed.dcp` in a separate Vivado session.

### 4. Program and run the board

1. Connect the board's programming USB port and VGA output. Power the board and select the monitor's VGA input.
2. In Vivado, choose **Open Hardware Manager → Open Target → Auto Connect**.
3. Select the XC7A100T device, choose **Program Device**, and select `mazebits_navigation_structured.bit` from the build directory above. Leave the debug probes field empty.
4. Set **SW1:SW0 = 00** and press **CPU RESET** to clear the map.
5. Set **SW1:SW0 = 11** and press the **Center** button to run both policies.
6. On the default open maze, both panels should finish with **GOAL / TRIES 014 / CYC HEX 02AF420E**.

### Board controls and display

| SW1:SW0 | Mode | Arrow buttons | Center button |
|---|---|---|---|
| `00` | WALL | Move the editor cursor | Toggle a wall; endpoints stay free |
| `01` | START | Move the editor cursor | Place the start and clear any wall there |
| `10` | GOAL | Move the editor cursor | Place the goal and clear any wall there |
| `11` | VIEW | Editing disabled | Start or restart both agents |

The direction buttons are the physical Up, Right, Down, and Left buttons around Center. **CPU RESET** clears the map. Leaving VIEW cancels navigation while keeping the map editable.

- **S / G / A:** start, goal, and current agent; colored cells show the trail.
- **GOAL:** the agent reached the goal.
- **BLOCKED:** the chosen action hit a wall or boundary.
- **LOOP:** the agent revisited a cell; the controller stops the run.
- **TRIES:** decimal attempted-move count. Failed attempts count too.
- **CYC HEX:** accumulated CNN inference cycles, displayed in hexadecimal. Divide its decimal value by 100,000,000 for nominal inference time in seconds.

Both networks take **3,217,153 cycles per decision**, or **32.17153 ms at 100 MHz**. Their serial datapaths have the same schedule despite different arithmetic widths. A deliberate 200 ms animation pause makes the movement visible and is excluded from CYC HEX.

See [Step 8](docs/step-08.md) for the detour and long-detour button sequences, expected results, and restart/cancellation checks.

### Run simulations

In Vivado, expand **Simulation Sources**, make a test set active, and choose **Run Simulation → Run Behavioral Simulation**. `sim_navigation` is the default; a successful run prints `PASS_NAVIGATION checks=202 ...`.

| Simulation set | Purpose |
|---|---|
| `sim_navigation` | Movement, failures, completion, restart, and cycle totals |
| `sim_buttons` | Debouncing and press pulses |
| `sim_editor` | Maze editing, boundaries, and endpoint protection |
| `sim_board_controls` | Integrated controls using deterministic CNN stubs |
| `sim_vga` | Complete raster frames, displayed state, and snapshots |

For an existing project without these sets, source `scripts/add_vivado_testbenches.tcl` in its Tcl Console. [Step 10](docs/step-10.md) explains test selection and waveform inspection.

For numerical verification of **both real improved CNNs**, run:

```powershell
python scripts/run_rtl.py --model-set structured --sim xsim --vivado-bin C:/Xilinx/Vivado/2024.1/bin --bits 8 4
python scripts/run_navigation.py --model-set structured --sim xsim --vivado-bin C:/Xilinx/Vivado/2024.1/bin
```

The second command includes the real dual-CNN maze trajectories as well as navigation, board-control, and VGA tests. These checks use frozen reference vectors; retraining is unnecessary.

### Optional: run the model on the laptop

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe python/predict_fixed.py --bits 8 --model-dir model/cnn-structured-w8a8 --maze detour --trace
.venv/Scripts/python.exe python/predict_fixed.py --bits 4 --model-dir model/cnn-structured-w4a4 --maze detour --trace
```

These are CPU integer-reference runs, not FPGA timing measurements. See [Step 7](docs/step-07.md) for dataset generation, CPU training, calibration, and model reproduction.

## Code structure: what does what

| File or directory | Responsibility |
|---|---|
| [`rtl/mazebits_navigation_top.v`](rtl/mazebits_navigation_top.v) | Connects physical inputs, editor, both CNNs, navigation controllers, and VGA output |
| [`rtl/mazebits_cnn.v`](rtl/mazebits_cnn.v) | Shared parameterized fixed-point CNN engine: memory reads, multiplication, accumulation, requantization, and action selection |
| [`rtl/maze_navigation.v`](rtl/maze_navigation.v) | Requests inference, applies actions, tracks trails/attempts/cycles, and stops on goal, blocked move, loop, or limit |
| [`rtl/maze_editor.v`](rtl/maze_editor.v) | Maintains walls, endpoints, and cursor from button actions |
| [`rtl/button_conditioner.v`](rtl/button_conditioner.v) | Synchronizes and debounces button inputs |
| [`rtl/maze_navigation_vga.v`](rtl/maze_navigation_vga.v) | Generates VGA timing, two maze panels, text, paths, and metrics |
| [`constraints/mazebits_navigation.xdc`](constraints/mazebits_navigation.xdc) | Active pin assignments, I/O standards, and clock constraints |
| [`tb/`](tb/) | Self-checking SystemVerilog testbenches; [coverage guide](tb/README.md) |
| [`python/mazebits/`](python/mazebits/) | Maze rules, BFS labels, input encoding, network definitions, and integer arithmetic |
| [`python/`](python/) | Entry points for dataset generation, training, quantization, prediction, and evaluation |
| [`model/`](model/) | Exported FP32 and integer bundles; `cnn-structured-*` are the improved models and `cnn-*` without `structured` are the original models |
| [`test_vectors/`](test_vectors/) | Frozen inputs, expected intermediate values, scores, and maze trajectories |
| [`scripts/`](scripts/) | Model staging, Verilog simulation, Vivado builds, GUI setup, and report generation |
| [`results/`](results/) | Recorded evaluation, verification, implementation, and physical-board evidence |
| [`docs/`](docs/) | Proposal, milestone guides, controls, and evaluation methodology |
| [`output/pdf/`](output/pdf/) | Shareable evaluation report |
| `runs/` | Ignored local build, simulator, and experiment outputs |

The staging script generates separate `mazebits_cnn_w8a8.v` and `mazebits_cnn_w4a4.v` modules from the shared authored CNN engine and the selected model headers. This gives each instance its own arithmetic width and weight memories.

## Results and limitations

Results below refer to the **improved structured-maze checkpoint** and its combined VGA/navigation implementation.

| Metric | W8A8 | W4A4 |
|---|---:|---:|
| Optimal-action accuracy | 99.75% | 97.54% |
| Successful routes | 4,766 / 4,800 | 4,050 / 4,800 |
| Route success rate | 99.29% | 84.38% |
| Cycles per decision | 3,217,153 | 3,217,153 |
| Nominal inference time at 100 MHz | 32.17 ms | 32.17 ms |
| Packed parameters, including biases | 17,152 bytes | 8,840 bytes |
| Logical activation banks | 2,048 bytes | 1,024 bytes |
| Routed CNN LUTs | 632 | 524 |
| Routed CNN BRAM36 equivalents | 9 | 5 |

W4A4 saves **48.46% parameter storage** and **44.44% CNN BRAM equivalents**, with a **14.92 percentage-point reduction in route success** on this validation set. It does not reduce per-decision latency in the current serial architecture. Higher precision does not win on every maze: 10 validation episodes succeed only at 4 bits, while 726 succeed only at 8 bits.

Quality measurements cover **200 validation layouts, 27,084 states, and 4,800 software-evaluated episodes**. Validation performance was used to select the checkpoint; reserved test partitions remain unevaluated. These numbers are not 4,800 physical FPGA trials. Hardware observations are recorded separately: three maze demonstrations and three control checks passed on the improved bitstream.

The complete implemented system uses **2,176 LUTs, 1,695 registers, 14.5 BRAM36 equivalents, and zero DSP blocks**. It meets the 100 MHz timing constraint with +0.603 ns setup slack and +0.042 ns hold slack. The per-CNN table excludes shared display and control logic. Nominal runtime is derived from verified cycle counts and the clock constraint; animation time is excluded. A shorter failed run is not faster successful navigation.

The learned policy can still choose blocked actions or loop on unfamiliar mazes. The controller detects these failures; it does not repair actions or guarantee a route.

## Reports and documentation

- [Evaluation report (PDF)](output/pdf/MazeBits_Quantization_Evaluation.pdf) and [Markdown version](docs/quantization-evaluation.md)
- [Evaluation data and charts](results/evaluation/README.md)
- [Improved FPGA verification and physical checks](results/navigation-structured/README.md)
- [GUI simulation verification](results/vivado-testbenches/verification.json)
- [Project proposal](docs/proposal.md)
- [Step 1: maze rules and input encoding](docs/step-01.md)
- [Step 2: initial dataset and CNN training](docs/step-02.md)
- [Step 3: fixed-point quantization](docs/step-03.md)
- [Step 4: Verilog inference and cycle-count derivation](docs/step-04.md)
- [Step 5: maze editor and VGA](docs/step-05.md)
- [Step 6: original dual-policy navigation](docs/step-06.md)
- [Step 7: improved structured-maze training](docs/step-07.md)
- [Step 8: improved FPGA build and board checks](docs/step-08.md)
- [Step 10: Vivado GUI testbenches](docs/step-10.md)
- [Benchmarking guide](docs/benchmarking.md)

Earlier milestone documents retain their original model results. Use the improved-model evaluation report and Step 8 for the current hardware comparison.
