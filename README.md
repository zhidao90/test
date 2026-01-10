# DFL_P - Quick Viscoelastic Pure P-Wave Forward Modeling Test

## Project Overview

DFL_P is a fast testing file for viscoelastic pure P-wave forward modeling, included in the test repository. This tool can be directly executed to obtain viscoelastic pure P-wave forward modeling results, suitable for seismic wave propagation simulation and geophysical research.

## Quick Start

### Requirements

- **Python Version**: 3.9
- **Main Dependency**: PyTorch
- **Repository**: test
- **File Size**: 12.6 KB

### Installation Steps

1. Clone the test repository:
```bash
git clone <test-repository-url>
cd test
```

2. Create and activate a Python 3.9 virtual environment:
```bash
# Using conda
conda create -n dfl_p python=3.9
conda activate dfl_p

# Or using venv
python3.9 -m venv dfl_p_env
source dfl_p_env/bin/activate  # Linux/Mac
# or .\dfl_p_env\Scripts\activate  # Windows
```

3. Install PyTorch:
```bash
# Choose appropriate PyTorch installation command based on your CUDA version
# CPU version
pip install torch

# CUDA 11.3 version
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113
```

4. Run the test:
```bash
python DFL_P.py
```

## Features

- 🚀 **Fast Forward Modeling**: Efficient viscoelastic pure P-wave forward computation
- 🎯 **Pure P-Wave Simulation**: Focused on P-wave propagation characteristics
- 📊 **Result Visualization**: Direct generation of simulation result images
- 🔧 **Easy to Use**: Simple interface, quick to get started

## File Structure

```
test/
├── DFL_P.py          # Main test file
├── README.md         # Documentation
└── requirements.txt  # Dependency list (if available)
```

## Usage Examples

Basic execution:

```python
# Direct execution
python DFL_P.py

# Or import from other Python scripts
from DFL_P import run_simulation
results = run_simulation()
```

## Output Results

After running the program, it will generate:
1. Forward modeling data files
2. Visualization charts (waveforms, propagation snapshots, etc.)
3. Performance statistics

## Notes

1. Ensure Python 3.9 environment is used
2. PyTorch version should be compatible with your hardware (CPU/GPU)
3. Check available memory before running
4. Simulation parameters can be adjusted in the script for different scenarios

## Troubleshooting

Common issues:

1. **PyTorch Installation Failure**:
   - Verify Python version is 3.9
   - Use appropriate PyTorch installation command
   - Check CUDA compatibility (if using GPU)

2. **Insufficient Memory**:
   - Reduce simulation grid size
   - Run with CPU version

3. **Import Errors**:
   - Ensure correct virtual environment is activated
   - Reinstall dependencies

## License

This project is licensed under the [MIT License](LICENSE).

## Contributing

Issues and pull requests are welcome to improve this testing tool.

## Contact

For questions or suggestions, please contact us via GitHub Issues.

---

*Note: This is a test file primarily for quickly verifying basic functionality of viscoelastic pure P-wave forward modeling.*
