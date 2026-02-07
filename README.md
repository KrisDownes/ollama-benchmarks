# Ollama Benchmarks

A comprehensive benchmarking tool for Ollama models that measures performance metrics including tokens per second, response times, and GPU memory usage.

## Features

- **Accurate Token Counting**: Uses Ollama's API for precise token measurements
- **GPU Memory Tracking**: Monitors GPU memory usage during benchmarks (if nvidia-smi available)
- **Multiple Prompt Types**: Tests code quality, reasoning, and edge cases
- **Quantization Comparisons**: Compare different quantizations of the same base model
- **Visualization**: Generate performance charts and plots
- **CSV Export**: Export results for further analysis

## Installation

1. Clone this repository:
```bash
git clone https://github.com/YOUR_USERNAME/ollama-benchmarks.git
cd ollama-benchmarks
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure Ollama is running and accessible:
```bash
ollama list
```

## Usage

### Basic Usage

```bash
# Test specific models
python ollama-benchmark.py --models qwen2.5-coder:7b-instruct-q4_K_M llama3.2:3b-instruct-q4_K_M --output results.csv --plot comparison.png

# Compare quantizations of a base model
python ollama-benchmark.py --base-model qwen2.5-coder:7b-instruct --quants q2_K q3_K_M q4_0 q4_K_M q5_K_M --pull --output qwen_quant_results.csv --plot qwen_quant_comparison.png

# Test all available models
python ollama-benchmark.py --all --output all_models_test.csv --plot all_models.png
```

### Command Line Options

- `--models MODELS [MODELS ...]`: Specific models to benchmark
- `--base-model BASE_MODEL`: Base model for quantization comparison
- `--quants QUANTS [QUANTS ...]`: Quantizations to test (default: q4_0 q4_K_M q8_0)
- `--pull`: Pull models before benchmarking
- `--output OUTPUT`: Output CSV file
- `--plot PLOT`: Save plot to file
- `--all`: Test all available models

## Output

The tool generates:

1. **CSV File**: Detailed results with all metrics
2. **PNG Plot**: Performance visualizations
3. **Console Summary**: Key performance statistics

### Metrics Measured

- **Tokens per Second**: Generation speed
- **Response Time**: Total time for each prompt
- **Token Count**: Accurate token counts from Ollama API
- **GPU Memory**: Memory usage during benchmarking (if available)
- **Prompt Tokens**: Input token counts

## Test Prompts

The benchmark uses three types of test prompts:

1. **Code Quality**: Implementation tasks
2. **Reasoning**: Conceptual explanations  
3. **Edge Cases**: Error handling scenarios

## Requirements

- Python 3.7+
- Ollama running locally
- NVIDIA GPU (optional, for memory tracking)
- Dependencies listed in `requirements.txt`

## Example Output

```
Benchmarking qwen2.5-coder:latest...
  Warming up qwen2.5-coder:latest...
  Testing code_quality...
    ✓ 17.12s, 29.9 tok/s
  Testing reasoning...
    ✓ 12.87s, 29.6 tok/s
  Testing edge_cases...
    ✓ 5.58s, 27.6 tok/s

============================================================
BENCHMARK SUMMARY
============================================================
                     tokens_per_second       response_time       gpu_memory_mb
                                  mean   std          mean   std          mean
model_name                                                                    
qwen2.5-coder:latest             29.04  1.24         11.86  5.84        5297.0

Best tokens/sec: qwen2.5-coder:latest (29.9 tok/s)
Lowest memory: qwen2.5-coder:latest (5297 MB)
```

## License

This project is open source and available under the MIT License.