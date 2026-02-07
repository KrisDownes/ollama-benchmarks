import pandas as pd
from dataclasses import dataclass, asdict
from typing import List, Optional
import time
import subprocess
import json
import argparse
import matplotlib.pyplot as plt
import seaborn as sns

@dataclass
class BenchmarkResult:
    model_name: str
    prompt_type: str
    response_time: float
    token_count: int
    tokens_per_second: float
    prompt_tokens: int
    gpu_memory_mb: Optional[float] = None
    loading_time: Optional[float] = None

class OllamaBenchmark:
    def __init__(self):
        self.quantization_test_prompts = {
            "code_quality": "Implement a function to find the longest palindromic substring in O(n^2) time",
            "reasoning": "Explain the difference between heap and stack memory allocation",
            "edge_cases": "What happens if I pass None to this function? def multiply(a, b): return a * b"
        }
    
    def get_gpu_memory(self) -> Optional[float]:
        """Get current GPU memory usage in MB"""
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                capture_output=True, text=True
            )
            return float(result.stdout.strip())
        except:
            return None
    
    def run_inference(self, model_name: str, prompt: str, options: Optional[dict] = None) -> dict:
        """Run a single inference with ollama API"""
        import requests
        
        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": options or {
                "temperature": 0.7,
                "num_predict": 512,
                "num_ctx": 2048
            }
        }
        
        response = requests.post(
            "http://localhost:11434/api/generate",
            json=payload,
            timeout=120
        )
        
        if response.status_code == 200:
            data = response.json()
            return {
                'response': data.get('response', ''),
                'tokens': data.get('eval_count', 0),  # Actual token count
                'prompt_tokens': data.get('prompt_eval_count', 0)
            }
        else:
            raise Exception(f"API error: {response.status_code}")
    
    def benchmark_model(self, model_name: str, warmup: bool = True) -> List[BenchmarkResult]:
        """Benchmark a single model with all test prompts"""
        results = []
        
        # Warmup run
        if warmup:
            print(f"  Warming up {model_name}...")
            self.run_inference(model_name, "Hello")
        
        for prompt_type, prompt in self.quantization_test_prompts.items():
            print(f"  Testing {prompt_type}...")
            start_time = time.time()
            gpu_memory_before = self.get_gpu_memory()
            
            try:
                response_data = self.run_inference(model_name, prompt)
                
                end_time = time.time()
                response_time = end_time - start_time
                gpu_memory_after = self.get_gpu_memory()
                
                token_count = response_data['tokens']
                tokens_per_second = token_count / response_time if response_time > 0 else 0
                
                results.append(BenchmarkResult(
                    model_name=model_name,
                    prompt_type=prompt_type,
                    response_time=response_time,
                    token_count=token_count,
                    tokens_per_second=tokens_per_second,
                    prompt_tokens=response_data['prompt_tokens'],
                    gpu_memory_mb=gpu_memory_after,
                    loading_time=response_time  # First run includes loading
                ))
                
                print(f"    ✓ {response_time:.2f}s, {tokens_per_second:.1f} tok/s")
                
            except Exception as e:
                print(f"    ✗ Error: {e}")
        
        return results
    
    def compare_quantizations(self, base_model: str, quants: List[str]) -> pd.DataFrame:
        """Compare different quantizations of the same base model"""
        results = []
        for quant in quants:
            model_name = f"{base_model}:{quant}"
            results.extend(self.benchmark_model(model_name))
        
        # Create comparison dataframe
        df = pd.DataFrame([asdict(r) for r in results])
        df['quantization'] = df['model_name'].str.split(':').str[-1]
        return df
    
    def pull_model(self, model_name: str) -> bool:
        """Pull a model if it doesn't exist"""
        try:
            subprocess.run(["ollama", "pull", model_name], check=True, timeout=300)
            return True
        except subprocess.CalledProcessError:
            print(f"Failed to pull model {model_name}")
            return False
    
    def plot_results(self, df: pd.DataFrame, output_file: Optional[str] = None):
        """Create visualization plots of benchmark results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Average across prompt types for cleaner visualization
        if 'quantization' not in df.columns:
            df['quantization'] = df['model_name'].str.split(':').str[-1]
        df_avg = df.groupby(['model_name', 'quantization']).agg({
            'tokens_per_second': 'mean',
            'response_time': 'mean',
            'gpu_memory_mb': 'mean',
            'loading_time': 'first'
        }).reset_index()
        
        # Tokens per second comparison
        sns.barplot(data=df_avg, x='quantization', y='tokens_per_second', ax=axes[0,0])
        axes[0,0].set_title('Avg Tokens per Second by Quantization')
        axes[0,0].set_ylabel('Tokens/sec')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # Response time comparison
        sns.barplot(data=df_avg, x='quantization', y='response_time', ax=axes[0,1])
        axes[0,1].set_title('Avg Response Time by Quantization')
        axes[0,1].set_ylabel('Seconds')
        axes[0,1].tick_params(axis='x', rotation=45)
        
        # GPU memory usage
        if df_avg['gpu_memory_mb'].notna().any():
            sns.barplot(data=df_avg, x='quantization', y='gpu_memory_mb', ax=axes[1,0])
            axes[1,0].set_title('GPU Memory Usage by Quantization')
            axes[1,0].set_ylabel('MB')
            axes[1,0].tick_params(axis='x', rotation=45)
        
        # Efficiency scatter (tokens/sec vs memory)
        if df_avg['gpu_memory_mb'].notna().any():
            axes[1,1].scatter(df_avg['gpu_memory_mb'], df_avg['tokens_per_second'])
            for i, row in df_avg.iterrows():
                axes[1,1].annotate(row['quantization'],
                                  (row['gpu_memory_mb'], row['tokens_per_second']),
                                  fontsize=8)
            axes[1,1].set_xlabel('GPU Memory (MB)')
            axes[1,1].set_ylabel('Tokens/sec')
            axes[1,1].set_title('Efficiency: Speed vs Memory')
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {output_file}")
        else:
            plt.show()
    
    

def main():
    parser = argparse.ArgumentParser(description='Benchmark Ollama models')
    parser.add_argument('--models', nargs='+', help='Models to benchmark')
    parser.add_argument('--base-model', help='Base model for quantization comparison')
    parser.add_argument('--quants', nargs='+', default=['q4_0', 'q4_K_M', 'q8_0'], 
                       help='Quantizations to test')
    parser.add_argument('--pull', action='store_true', help='Pull models before benchmarking')
    parser.add_argument('--output', help='Output CSV file')
    parser.add_argument('--plot', help='Save plot to file')
    
    parser.add_argument('--all', action='store_true', help='Test all available models')
    
    args = parser.parse_args()
    
    benchmark = OllamaBenchmark()
    
    if args.all:
        # Get all available models
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        models = [line.split()[0] for line in result.stdout.strip().split('\n')[1:] if line.strip()]
        args.models = models
    
    elif args.base_model:
        args.models = [f"{args.base_model}:{q}" for q in args.quants]
    
    if not args.models:
        print("No models specified. Use --models, --base-model, or --all")
        return
    
    # Pull models if requested
    if args.pull:
        for model in args.models:
            print(f"Pulling {model}...")
            benchmark.pull_model(model)
    
    # Run benchmarks
    all_results = []
    for model in args.models:
        print(f"Benchmarking {model}...")
        results = benchmark.benchmark_model(model)
        all_results.extend(results)
    
    # Create DataFrame
    df = pd.DataFrame([asdict(r) for r in all_results])
    if args.base_model:
        df['quantization'] = df['model_name'].str.split(':').str[-1]
    
    # Save results
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"Results saved to {args.output}")
    
    # Create plots
    if args.plot:
        benchmark.plot_results(df, args.plot)
    
    
    
    # Print summary
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60)
    summary = df.groupby('model_name').agg({
        'tokens_per_second': ['mean', 'std'],
        'response_time': ['mean', 'std'],
        'gpu_memory_mb': 'mean'
    }).round(2)
    print(summary)
    
    if not df['tokens_per_second'].empty:
        best_speed_idx = df['tokens_per_second'].idxmax()
        print(f"\nBest tokens/sec: {df.loc[best_speed_idx, 'model_name']} ({df.loc[best_speed_idx, 'tokens_per_second']:.1f} tok/s)")
    
    if df['gpu_memory_mb'].notna().any():
        lowest_mem_idx = df['gpu_memory_mb'].idxmin()
        print(f"Lowest memory: {df.loc[lowest_mem_idx, 'model_name']} ({df.loc[lowest_mem_idx, 'gpu_memory_mb']:.0f} MB)")

if __name__ == "__main__":
    main()