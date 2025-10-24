import subprocess
import sys


def run_command(cmd: str, description: str) -> None:
    print(f"\n{'='*70}")
    print(f"TEST: {description}")
    print(f"COMMAND: {cmd}")
    print('='*70)
    
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    print("STDOUT:")
    print(result.stdout)
    
    if result.stderr:
        print("STDERR:")
        print(result.stderr)
    
    print(f"Exit Code: {result.returncode}")


def main():
    print("CLI DEMONSTRATION")
    print("="*70)
    print("Note: These tests assume vector_store.pkl exists")
    print("Run 'python seed_data.py' first to create sample data")
    print("="*70)
    
    run_command("python cli.py --help", "Main help")
    
    run_command("python cli.py chat --help", "Chat command help")
    
    run_command("python cli.py search --help", "Search command help")
    
    run_command("python cli.py add --help", "Add command help")
    
    run_command("python cli.py add-bulk --help", "Add bulk command help")
    
    run_command("python cli.py list --help", "List command help")
    
    run_command("python cli.py info --help", "Info command help")
    
    run_command("python cli.py clear --help", "Clear command help")
    
    print("\n" + "="*70)
    print("CLI DEMONSTRATION COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
