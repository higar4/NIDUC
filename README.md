# Fault-Tolerant Voter Simulator (NIDUC)

Interactive desktop simulator built in Python for comparing fault-tolerant voting algorithms in redundant sensor systems (Triple Modular Redundancy — 3 simulated pressure sensors with configurable noise, drift/offset, and complete sensor failure).

## Implemented Algorithms

| Algorithm | Class | How It Works |
| :--- | :--- | :--- |
| **Smoothing Voter** | `SmoothingVoter` | Computes the median of active sensors, averages readings within a tolerance window, and applies exponential smoothing ($\alpha$) against the previous output to suppress sudden spikes. |
| **M-out-of-N Voter** | `MOutOfNVoter` | Searches for a consensus group of at least $M$ sensors agreeing within a configurable tolerance and validates deviation before averaging. |
| **Majority Voter** | `MajorityVoter` | Groups active readings within a tolerance threshold and outputs the average of the largest group when it forms a strict majority ($\lfloor N/2 \rfloor + 1$). |

## Features

- **Real-time visualization** of all three voting algorithms side by side against the true pressure and individual sensor readings (`Matplotlib` embedded in `Tkinter`).
- **Interactive fault injection**:
  - Adjust true pressure (`0–100 Bar`) in real time.
  - Inject per-sensor offset errors (`-50` to `+50 Bar`) alongside Gaussian measurement noise.
  - Simulate complete sensor failure (`None` / missing signal) for each of the 3 sensors independently.
  - Dynamically change the $M$ parameter (`1–3`) for the M-out-of-N voter.
- **Simulation controls**: Pause/Resume, Reset Errors, and live consensus status indicators (accepted vs. excluded sensors).

## Tech Stack

- **Python 3.10+**
- **NumPy** — signal noise generation and statistical operations
- **Matplotlib** — live multi-panel plotting
- **Tkinter** (`ttk`) — desktop GUI (included in the Python standard library)

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/higar4/NIDUC.git
   cd NIDUC
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the simulator:
   ```bash
   python NIDUC.py
   ```

> **Note (Linux):** If `tkinter` is not bundled with your Python installation, install it via your system package manager (e.g. `sudo apt install python3-tk`).

## License

This project is licensed under the [MIT License](LICENSE).
