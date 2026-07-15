from experiments.exp1_batch_size import run as run_exp1_batch_size
from experiments.exp2_batch_size_complex import run as run_exp2_batch_size_complex

def main():
    print("=========================================")
    print("Running Experiment 1: Batch Size")
    print("=========================================")
    # run_exp1_batch_size()

    print("\n=========================================")
    print("Running Experiment 2: Batch Size (Complex Dataset)")
    print("=========================================")
    run_exp2_batch_size_complex()

if __name__ == "__main__":
    main()
