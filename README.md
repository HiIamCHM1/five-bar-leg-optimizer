# Five-Bar Robotic Leg Optimizer and Lab

A Python desktop application for designing, evaluating, and optimizing planar five-bar robotic legs. It includes path optimization, packaging checks, asymmetric links and toes, walking-cycle analysis, actuator checks, physical-clearance checks, and the Robotic Leg Lab.

## Requirements

- Python 3.11 or newer
- A desktop environment with Qt support
- Windows, macOS, or Linux

The Python package dependencies are installed automatically with the application: NumPy, SciPy, Matplotlib, and PySide6.

## Download and run from GitHub

1. Open the repository on GitHub.
2. Select **Code**, then **Download ZIP**.
3. Unzip the downloaded file.
4. Open a terminal in the unzipped folder that contains `pyproject.toml`.
5. Create a virtual environment and install the application using the commands for your operating system.

The installation step is required. Running only `python -m five_bar` immediately after unzipping usually fails because Python has not yet installed the package or its dependencies.

### Windows PowerShell

From the folder containing `pyproject.toml`:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m five_bar
```

If `py` is unavailable, use `python -m venv .venv` instead, then run the remaining commands.

### macOS or Linux

From the folder containing `pyproject.toml`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install .
.venv/bin/python -m five_bar
```

## Start the application again later

The installation is needed only once for the virtual environment. To open the application again, use:

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m five_bar
```

macOS or Linux:

```bash
.venv/bin/python -m five_bar
```

You can also activate the virtual environment and use either command:

```text
python -m five_bar
five-bar
```

To activate it:

- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- Windows Command Prompt: `.\.venv\Scripts\activate.bat`
- macOS or Linux: `source .venv/bin/activate`

## Open a path at startup

The application can load a two-column XY path from a CSV file:

```text
five-bar --path path.csv
```

For a closed path:

```text
five-bar --path path.csv --closed
```

Use `python -m five_bar` in place of `five-bar` if you have not activated the virtual environment or registered the console command.

## Documentation

- [How It Works v4.1](<HOW_IT_WORKS.md_—_Five-Bar_Robotic_Leg_Optimizer_&_Lab_(v4.1).docx>) explains the concepts, equations, algorithms, and Leg Lab workflow.
- [Production software MOC](MOC.md) maps common questions to the relevant source modules and functions.
- [Mathematical specification](spec.md) documents the core geometry, evaluation, and optimization model.
- [Robotic Leg Engineering Suite specification](leg_suite_spec.md) documents gait, actuator, clearance, and candidate-comparison behavior.

## Development setup

To edit the source and see changes without reinstalling, install in editable mode with the test dependencies:

```text
python -m pip install -e ".[dev]"
```

Run the test suite from the repository root:

```text
python -m pytest
```

On a machine without a display, use `QT_QPA_PLATFORM=offscreen python -m pytest` on macOS or Linux. In Windows PowerShell, use `$env:QT_QPA_PLATFORM = "offscreen"; python -m pytest`.

## Troubleshooting

### `No module named five_bar`

Make sure the terminal is in the folder containing `pyproject.toml`, then run the installation command again. Do not install from inside `src/five_bar`.

### `python` or `py` is not recognized

Install Python 3.11 or newer from [python.org](https://www.python.org/downloads/). On macOS or Linux, the command is commonly `python3` rather than `python`.

### The application does not open a window

Run it in a normal desktop session rather than a headless terminal. Confirm that PySide6 was installed successfully in the same virtual environment used to start the application.
