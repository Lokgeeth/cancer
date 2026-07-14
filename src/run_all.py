"""Master entry point: runs Parts 1-4 end-to-end and regenerates all outputs.

Usage: python3 run_all.py
"""
import part1_architecture
import part2_regularization
import part3_comparison
import part4_evaluation
import dashboard


def main():
    print("\n" + "=" * 70)
    print(part1_architecture.report())

    print("\n" + "=" * 70 + "\nPART 2: Regularization comparison\n" + "=" * 70)
    part2_regularization.run()

    print("\n" + "=" * 70 + "\nPART 3: Optimizer x Loss comparison matrix\n" + "=" * 70)
    results = part3_comparison.run()
    print()
    print(part3_comparison.format_table(results))

    print("\n" + "=" * 70 + "\nPART 4: Advanced evaluation of best model (Adam + BCELoss)\n" + "=" * 70)
    part4_evaluation.run()

    print("\n" + "=" * 70 + "\nAssembling composite dashboard\n" + "=" * 70)
    dashboard.build_dashboard()

    print("\nAll outputs written to /Users/mohith/cancer/outputs/")


if __name__ == "__main__":
    main()
